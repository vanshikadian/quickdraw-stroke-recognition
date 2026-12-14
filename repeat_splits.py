# reruns experiment.py on 10 other splits (seeds 1-10) to see if the gap holds up.
# PCA size gets re-picked for each split
# --check = seed 42 only, should give the same numbers as test_accuracy.csv

import sys

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split

from experiment import LABELS, PCA_SIZES, RESULTS, STAGES, VALIDATION_STAGES, knn, load_sample, render

SEEDS = range(1, 11)


def run_split(images, words, seed):
    rows = np.arange(len(words))
    train_val, test = train_test_split(rows, test_size=0.2, random_state=seed, stratify=words)
    train, val = train_test_split(train_val, test_size=0.25, random_state=seed, stratify=words[train_val])

    pcas = {}
    scores = {k: [] for k in PCA_SIZES}
    for stage, X in images.items():
        pca = PCA(n_components=max(PCA_SIZES), svd_solver="randomized", random_state=seed)
        pca.fit(X[train])
        pcas[stage] = pca
        if stage in VALIDATION_STAGES:
            Z_train = pca.transform(X[train])
            Z_val = pca.transform(X[val])
            for k in PCA_SIZES:
                scores[k].append(knn(Z_train[:, :k], words[train]).score(Z_val[:, :k], words[val]))
    best = max(PCA_SIZES, key=lambda k: np.mean(scores[k]))

    out = []
    for stage, X in images.items():
        pca = pcas[stage]
        raw_guess = knn(X[train], words[train]).predict(X[test])
        pca_guess = knn(pca.transform(X[train])[:, :best], words[train]).predict(pca.transform(X[test])[:, :best])
        for cat in ("All", *LABELS):
            keep = np.ones(len(test), dtype=bool) if cat == "All" else words[test] == cat
            out.append({
                "split_seed": seed,
                "pca_size": best,
                "stage": stage,
                "category": cat,
                "raw_accuracy": np.mean(raw_guess[keep] == words[test][keep]),
                "pca_accuracy": np.mean(pca_guess[keep] == words[test][keep]),
            })
    return out


def main(seeds):
    sample, _ = load_sample()
    words = sample["word"].to_numpy()
    # rendering is the slow part so do it once for all splits
    images = {stage: np.stack([render(d[:n]) for d in sample["drawing"]]) for stage, n in STAGES.items()}

    rows = []
    for seed in seeds:
        rows += run_split(images, words, seed)
        print("seed", seed, "done")
    res = pd.DataFrame(rows)
    res["pca_minus_raw_pp"] = 100 * (res["pca_accuracy"] - res["raw_accuracy"])
    return res


def summarize(res):
    g = res.groupby(["stage", "category"], sort=False)["pca_minus_raw_pp"]
    return pd.DataFrame({
        "splits": g.size(),
        "mean_gap_pp": g.mean(),
        "lowest_gap_pp": g.min(),
        "highest_gap_pp": g.max(),
        "pca_ahead": g.apply(lambda x: int((x > 0).sum())),
        "tied": g.apply(lambda x: int((x == 0).sum())),
    }).reset_index()


if __name__ == "__main__":
    if "--check" in sys.argv:
        res = main([42])
        print(res[res["category"] == "All"][["stage", "pca_size", "raw_accuracy", "pca_accuracy"]])
    else:
        res = main(SEEDS)
        res.to_csv(RESULTS / "repeated_splits.csv", index=False)
        summary = summarize(res)
        summary.to_csv(RESULTS / "repeated_splits_summary.csv", index=False)
        print(summary[summary["category"] == "All"].round(2).to_string(index=False))
