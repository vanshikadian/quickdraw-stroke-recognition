import hashlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

from get_data import DATA, LABELS, ROOT, download_sample

SEED = 42
N = 1500  
PCA_SIZES = (10, 25, 50, 100)   # tried 200 once, too slow + no better
RESULTS = ROOT / "results"

STAGES = {"1 stroke": 1}
for n in range(2, 9):
    STAGES[f"{n} strokes"] = n
STAGES["Finished"] = None
STROKE_STAGES = {n: stage for stage, n in STAGES.items() if n}

# pca size gets picked on the 3 stages I had in hw08 only
VALIDATION_STAGES = ("1 stroke", "2 strokes", "Finished")


def load_sample():
    if not DATA.exists():
        download_sample()
    raw = pd.read_json(DATA, lines=True, dtype={"key_id": str})
    raw["stroke_count"] = raw["drawing"].str.len()
    # print(raw.isna().sum())  # nothing missing

    df = raw.drop_duplicates("key_id")
    df = df[df["stroke_count"] >= 2].copy()
    # same x/y path = same drawing even if the timestamps are different
    # keep=False drops every copy
    df["path"] = [hashlib.sha256(repr([s[:2] for s in d]).encode()).hexdigest() for d in df["drawing"]]
    df = df.drop_duplicates("path", keep=False)

    check = raw.groupby("word").size().to_frame("downloaded")
    check["fewer_than_two_strokes"] = raw[raw["stroke_count"] < 2].groupby("word").size()
    check["eligible_after_deduplication"] = df.groupby("word").size()
    check = check.fillna(0).astype(int)

    sample = pd.concat(
        [df[df["word"] == w].sample(N, random_state=SEED) for w in LABELS],
        ignore_index=True,
    )
    return sample, check


def render(strokes):
    x = np.concatenate([s[0] for s in strokes])
    y = np.concatenate([s[1] for s in strokes])
    scale = 23 / max(float(np.ptp(x)), float(np.ptp(y)), 1)  # 23 leaves a small border
    cx = (x.min() + x.max()) / 2
    cy = (y.min() + y.max()) / 2

    img = Image.new("L", (28, 28))
    draw = ImageDraw.Draw(img)
    for s in strokes:
        pts = [(round(13.5 + (px - cx) * scale), round(13.5 + (py - cy) * scale)) for px, py in zip(s[0], s[1])]
        if len(pts) == 1:
            draw.point(pts[0], fill=255)
        elif pts:
            draw.line(pts, fill=255, width=2)
    return np.asarray(img, dtype=np.float32).ravel() / 255


def knn(X, y):
    return KNeighborsClassifier(n_neighbors=5, algorithm="brute", n_jobs=1).fit(X, y)


def accuracy_table(preds):
    rng = np.random.default_rng(SEED)
    rows = []
    for stage, g in preds.groupby("stage", sort=False):
        for cat in ("All", *LABELS):
            sub = g if cat == "All" else g[g["word"] == cat]
            words = sub["word"].to_numpy()
            raw_ok = (sub["raw_prediction"] == sub["word"]).to_numpy()
            pca_ok = (sub["pca_prediction"] == sub["word"]).to_numpy()
            diff = pca_ok.astype(float) - raw_ok

            idx = []
            for w in sub["word"].unique():
                pos = np.flatnonzero(words == w)
                idx.append(rng.choice(pos, size=(2000, len(pos))))
            boot = diff[np.concatenate(idx, axis=1)].mean(axis=1)
            lo, hi = np.quantile(boot, [0.025, 0.975])

            rows.append({
                "stage": stage,
                "category": cat,
                "n": len(sub),
                "raw_accuracy": raw_ok.mean(),
                "pca_accuracy": pca_ok.mean(),
                "pca_minus_raw_pp": 100 * diff.mean(),
                "ci_low_pp": 100 * lo,
                "ci_high_pp": 100 * hi,
                "raw_only_correct": np.count_nonzero(raw_ok & ~pca_ok),
                "pca_only_correct": np.count_nonzero(pca_ok & ~raw_ok),
            })
    return pd.DataFrame(rows)


def accuracy_plot(metrics, category="All"):
    m = metrics[metrics["category"] == category]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(m["stage"], 100 * m["raw_accuracy"], marker="o", label="Raw pixels")
    ax.plot(m["stage"], 100 * m["pca_accuracy"], marker="o", label="PCA")
    ax.axhline(100 / len(LABELS), color="gray", ls="--", label="Always guess one category")
    ax.set(ylabel="Test accuracy (%)", xlabel="Stroke budget", ylim=(0, 100))
    if category != "All":
        ax.set_title(category.title())
    ax.tick_params(axis="x", labelrotation=25)
    ax.legend()
    fig.tight_layout()
    return fig


def main():
    RESULTS.mkdir(exist_ok=True)
    sample, check = load_sample()
    words = sample["word"].to_numpy()

    # split row numbers = split by drawing, and every stage uses the same rows
    # so all views of one drawing end up in the same split
    rows = np.arange(len(sample))
    train_val, test = train_test_split(rows, test_size=0.2, random_state=SEED, stratify=words)
    train, val = train_test_split(train_val, test_size=0.25, random_state=SEED, stratify=words[train_val])

    splits = sample[["key_id", "word", "stroke_count"]].copy()
    splits.loc[train, "split"] = "train"
    splits.loc[val, "split"] = "validation"
    splits.loc[test, "split"] = "test"
    splits.to_csv(RESULTS / "drawing_split.csv", index=False)
    check.to_csv(RESULTS / "data_check.csv")

    # PCA is fit on train only. score each size on validation
    val_acc = pd.DataFrame(index=STAGES, columns=PCA_SIZES, dtype=float)
    var_kept = {}
    fitted = {}
    for stage, n in STAGES.items():
        X = np.stack([render(d[:n]) for d in sample["drawing"]])
        pca = PCA(n_components=max(PCA_SIZES), svd_solver="randomized", random_state=SEED)
        pca.fit(X[train])
        Z_train = pca.transform(X[train])
        Z_val = pca.transform(X[val])
        for k in PCA_SIZES:
            val_acc.loc[stage, k] = knn(Z_train[:, :k], words[train]).score(Z_val[:, :k], words[val])
        var_kept[stage] = pca.explained_variance_ratio_.cumsum()
        fitted[stage] = (X, pca)
        # print(stage, val_acc.loc[stage].round(3).tolist())

    best = int(val_acc.loc[list(VALIDATION_STAGES)].mean().idxmax())
    val_acc.to_csv(RESULTS / "validation_accuracy.csv", index_label="stage")
    var_kept = pd.DataFrame(var_kept, index=range(1, max(PCA_SIZES) + 1))
    var_kept.to_csv(RESULTS / "pca_variance.csv", index_label="components")

    out=[]
    for stage, (X, pca) in fitted.items():
        raw_model = knn(X[train], words[train])
        pca_model = knn(pca.transform(X[train])[:, :best], words[train])

        p = splits.iloc[test][["key_id", "word", "stroke_count"]].copy()
        p["stage"] = stage
        p["raw_prediction"] = raw_model.predict(X[test])
        p["pca_prediction"] = pca_model.predict(pca.transform(X[test])[:, :best])
        out.append(p)
    preds = pd.concat(out, ignore_index=True)
    preds.to_csv(RESULTS / "test_predictions.csv", index=False)


    pilot = preds["stage"].isin(VALIDATION_STAGES)
    metrics = pd.concat([accuracy_table(preds[pilot]), accuracy_table(preds[~pilot])], ignore_index=True)
    order = {s: i for i, s in enumerate(STAGES)}
    metrics = metrics.sort_values("stage", key=lambda s: s.map(order), kind="stable")
    metrics.to_csv(RESULTS / "test_accuracy.csv", index=False)

    fig = accuracy_plot(metrics)
    fig.savefig(RESULTS / "accuracy.png", dpi=150)
    plt.close(fig)

    print(check)
    print(f"{len(train)} train, {len(val)} validation, {len(test)} test")
    print('pca size:', best)
    print(metrics[metrics["category"] == "All"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
