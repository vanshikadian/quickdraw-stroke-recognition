from io import BytesIO

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from sklearn.decomposition import PCA

from experiment import PCA_SIZES, RESULTS, SEED, STAGES, STROKE_STAGES, VALIDATION_STAGES, accuracy_plot, render
from get_data import DATA, LABELS

st.set_page_config(page_title="When Does It Start Looking Like a Cat?", layout="wide")


@st.cache_data
def load():
    preds = pd.read_csv(RESULTS / "test_predictions.csv", dtype={"key_id": str})
    acc = pd.read_csv(RESULTS / "test_accuracy.csv")
    val = pd.read_csv(RESULTS / "validation_accuracy.csv", index_col="stage")
    split = pd.read_csv(RESULTS / "drawing_split.csv", dtype={"key_id": str})
    raw = pd.read_json(DATA, lines=True, dtype={"key_id": str})
    # just the 4500 drawings the experiment used
    df = raw.drop_duplicates("key_id").set_index("key_id").loc[split["key_id"]]
    df["split"] = split["split"].to_numpy()
    df["stroke_count"] = split["stroke_count"].to_numpy()
    return df, preds.set_index(["key_id", "stage"]), acc, val


@st.cache_resource(show_spinner=False)
def fit_pca(stage):
    # same as experiment.py, PCA on the train drawings for this stage
    # kinda slow the first time bc it has to render all 2700
    df = load()[0]
    train = df.loc[df["split"] == "train", "drawing"]
    X = np.stack([render(d[:STAGES[stage]]) for d in train])
    return PCA(n_components=max(PCA_SIZES), svd_solver="randomized", random_state=SEED).fit(X)


@st.cache_data
def mean_images(stage):
    df = load()[0]
    train = df[df["split"] == "train"]
    return {w: np.stack([render(d[:STAGES[stage]]) for d in train.loc[train["word"] == w, "drawing"]]).mean(axis=0)
            for w in LABELS}


def to_img(pixels, size=280):
    # dark ink on white, NEAREST so the 28x28 pixels stay sharp
    ink = np.clip(pixels.reshape(28, 28), 0, 1)
    return Image.fromarray((255 * (1 - ink)).astype("uint8")).resize((size, size), Image.Resampling.NEAREST)


def show(fig, width=680):
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=150)
    plt.close(fig)
    st.image(buf, width=width)


def next_sketch(total):
    st.session_state.sketch_number = (st.session_state.sketch_number + 1) % total
    st.session_state.stroke_count = 1
    st.session_state.guess = None


st.title("When Does It Start Looking Like a Cat?")
st.write(
    "For students learning image classification. After only a few strokes, can a nearest-neighbor model "
    "on PCA features recognize a sketch as well as the same model on all 784 pixels?"
)
with st.expander("New here? How this works"):
    st.markdown(
        "- Sketch replay: move the slider to add strokes one at a time and guess the animal. "
        "Both models' answers show up after you guess.\n"
        "- Raw pixels: the sketch is a 28 x 28 image (784 pixels). The model finds the 5 training "
        "sketches whose pixels are closest and goes with the majority vote.\n"
        "- PCA: same 5-sketch vote, but each image is first shrunk to 50 numbers that capture the "
        "most common ways the training sketches differ. Turn on \"Show what the PCA model sees\" to see "
        "the sketch rebuilt from those 50 numbers.\n"
        "- The other tabs show the data, how accurate each model was at each stroke, and where they went wrong."
    )

if not (RESULTS / "test_predictions.csv").exists():
    st.error("Run `python experiment.py` first.")
    st.stop()

df, preds, acc, val = load()
# st.write(df.shape, preds.shape)
test = df[df["split"] == "test"]
pca_size = int(val.loc[list(VALIDATION_STAGES)].mean().idxmax())
order = test.sample(frac=1, random_state=42).index 
if "sketch_number" not in st.session_state:
    st.session_state.sketch_number = 0
    st.session_state.stroke_count = 1

tab1, tab2, tab3, tab4 = st.tabs(["Sketch replay", "The data", "Test results", "Where the models miss"])

with tab1:
    i = st.session_state.sketch_number
    key = order[i]
    strokes = test.loc[key, "drawing"]
    left, right = st.columns(2, gap="large")

    with left:
        st.caption(f"Test sketch {i + 1} of {len(order)}")
        shown = st.slider("Strokes shown", 1, len(strokes), key="stroke_count")
        st.image(to_img(render(strokes[:shown])), width=280)
        st.button("Next sketch", on_click=next_sketch, args=(len(order),))

    with right:
        st.subheader("Your guess")
        st.radio("What are they drawing?", [w.title() for w in LABELS], index=None, horizontal=True, key="guess")

        stages = []
        if shown in STROKE_STAGES:
            stages.append(STROKE_STAGES[shown])
        if shown == len(strokes):
            stages.append("Finished")

        if st.session_state.guess is None:
            st.caption("The models' guesses appear once you pick yours.")
        else:
            if not stages:
                st.info("The models only have guesses for 1-8 strokes and the finished sketch.")
            for stage in stages:
                row = preds.loc[(key, stage)]
                st.markdown(f"**Model guesses at {stage}**")
                c1, c2 = st.columns(2)
                c1.metric("Raw pixels", row["raw_prediction"].title())
                c2.metric(f"PCA ({pca_size} components)", row["pca_prediction"].title())
        if st.toggle("Reveal the drawing label", key=f"answer_{key}_{i}"):
            st.markdown(f"**It's a {test.loc[key, 'word']}**")

        if stages and st.toggle("Show what the PCA model sees"):
            with st.spinner("Fitting PCA..."):
                pca = fit_pca(stages[-1])
            x = render(strokes[:shown]) - pca.mean_
            C = pca.components_[:pca_size]
            st.image(to_img(pca.mean_ + x @ C.T @ C), width=200)
            st.caption(f"The sketch rebuilt from its {pca_size} PCA features.")

with tab2:
    st.write(
        "Each row is one drawing from Google's Quick, Draw! game, where players get a prompt (cat, dog or rabbit) "
        "and 20 seconds to draw it. Strokes are stored in the order they were drawn. The prompt is the label."
    )

    st.subheader("Data checks")
    check = pd.read_csv(RESULTS / "data_check.csv", index_col="word")
    st.dataframe(pd.DataFrame({
        "Downloaded": check["downloaded"],
        "One stroke (removed)": check["fewer_than_two_strokes"],
        "Duplicates (removed)": check["downloaded"] - check["fewer_than_two_strokes"] - check["eligible_after_deduplication"],
        "Left": check["eligible_after_deduplication"],
        "Used": 1500,
    }).rename(index=str.title).rename_axis("Animal"))
    st.caption(
        "No missing values or duplicates. One-stroke drawings look the same at every stroke budget, so they were "
        "dropped. This removed many more dogs than cats. Then 1,500 per animal were sampled and split "
        "900 / 300 / 300 into train / validation / test, by drawing."
    )

    st.subheader("Strokes per drawing")
    counts = df[["word", "stroke_count"]]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.6))
    for w in LABELS:
        c = counts.loc[counts["word"] == w, "stroke_count"]
        ax1.hist(c.clip(upper=30), bins=np.arange(2, 32), histtype="step", lw=2, label=w.title())
        ax2.plot(range(1, 9), [(c <= b).mean() * 100 for b in range(1, 9)], marker="o", label=w.title())
    ax1.set(xlabel="Strokes in the finished drawing (30 = 30+)", ylabel="Drawings")
    ax2.set(xlabel="Stroke budget", ylabel="Already finished (%)", ylim=(0, 100))
    ax1.legend()
    ax2.legend()
    fig.tight_layout()
    show(fig, width=900)
    st.caption("Cats take the most strokes. By 8 strokes about two thirds of dogs and rabbits are already finished.")

    st.subheader("Average drawing")
    stage = st.radio("View", ["2 strokes", "Finished"], horizontal=True, key="avg_stage")
    means = mean_images(stage)
    for col, w in zip(st.columns(3), LABELS):
        col.image(to_img(means[w] / means[w].max(), 200), caption=w.title(), width=200)

    st.markdown(
        "Data: [Google Quick, Draw! dataset](https://github.com/googlecreativelab/quickdraw-dataset) (CC BY 4.0)"
    )

with tab3:
    st.write(f"Both models guessed the same {len(order)} test sketches at each stroke budget.")
    cat = st.selectbox("Category", ["All", *LABELS], format_func=str.title)
    show(accuracy_plot(acc, cat))

    t = acc[acc["category"] == cat].set_index("stage")
    st.dataframe(pd.DataFrame({
        "Drawings": t["n"],
        "Raw pixels": t["raw_accuracy"].map("{:.1%}".format),
        "PCA": t["pca_accuracy"].map("{:.1%}".format),
        "PCA minus raw": t["pca_minus_raw_pp"].map("{:+.1f}".format),
        "95% interval": [f"{lo:+.1f} to {hi:+.1f}" for lo, hi in zip(t["ci_low_pp"], t["ci_high_pp"])],
    }))
    st.caption(
        "Gap in percentage points. The 95% interval comes from resampling the test sketches 2,000 times. "
        "If it crosses zero, either model could be ahead."
    )

    with st.expander("How the PCA size was chosen"):
        v = val.loc[list(VALIDATION_STAGES)].copy()
        v.loc["Average"] = v.mean()
        st.dataframe(v.map("{:.1%}".format).rename_axis("Validation accuracy"))
        var = pd.read_csv(RESULTS / "pca_variance.csv", index_col="components")
        fig, ax = plt.subplots(figsize=(7, 3.4))
        for s in VALIDATION_STAGES:
            ax.plot(var.index, 100 * var[s], label=s)
        ax.axvline(pca_size, color="gray", ls="--", label=f"{pca_size} components")
        ax.set(xlabel="PCA components", ylabel="Pixel variance kept (%)", ylim=(0, 100))
        ax.legend()
        fig.tight_layout()
        show(fig, width=600)
        st.caption(
            f"{pca_size} had the best average on validation and keeps about "
            f"{100 * var.loc[pca_size, 'Finished']:.0f}% of the variance on finished sketches."
        )

    with st.expander("What changed with the fourth stroke?"):
        # only sketches that actually have a 4th stroke
        p4 = preds[preds["stroke_count"] >= 4]
        if cat != "All":
            p4 = p4[p4["word"] == cat]
        s3 = p4.xs("3 strokes", level="stage")
        s4 = p4.xs("4 strokes", level="stage").loc[s3.index]
        rows = []
        for name, col in [("Raw pixels", "raw_prediction"), ("PCA", "pca_prediction")]:
            ok3 = s3[col] == s3["word"]
            ok4 = s4[col] == s4["word"]
            rows.append({"Model": name, "Wrong to right": int((~ok3 & ok4).sum()),
                         "Right to wrong": int((ok3 & ~ok4).sum()), "Net": int(ok4.sum() - ok3.sum())})
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        st.caption("{} sketches with at least four strokes.".format(len(s3)))

    with st.expander("Does it hold on other splits?"):
        r = pd.read_csv(RESULTS / "repeated_splits_summary.csv")
        r = r[r["category"] == cat].set_index("stage")
        st.dataframe(pd.DataFrame({
            "PCA ahead": [f"{a} of {n}" for a, n in zip(r["pca_ahead"], r["splits"])],
            "Average gap": r["mean_gap_pp"].map("{:+.1f}".format),
            "Range": [f"{lo:+.1f} to {hi:+.1f}" for lo, hi in zip(r["lowest_gap_pp"], r["highest_gap_pp"])],
        }))
        st.caption("Same method on 10 new random splits, with the PCA size picked again each time.")

    with st.expander("What can't these results tell you?"):
        st.markdown(
            "- Only three animals, and only the first 3,000 drawings of each from Google's files, not a random sample.\n"
            "- Dropping one-stroke drawings removed far more dogs (190) than cats (7), so the dogs here are "
            "only the multi-stroke ones.\n"
            "- Both models see a flat image, so the order and timing of strokes aren't used.\n"
            "- Raw-pixel distances often tie, so a few raw-pixel guesses can change from one computer to another. "
            "The PCA guesses don't."
        )

with tab4:
    stage = st.select_slider("Stroke budget", options=list(STAGES), value="2 strokes")
    at = preds.xs(stage, level="stage")
    names = [w.title() for w in LABELS]
    cols = st.columns(2)
    for col, name, field in [(cols[0], "Raw pixels", "raw_prediction"), (cols[1], f"PCA ({pca_size})", "pca_prediction")]:
        cm = pd.crosstab(at["word"].str.title(), at[field].str.title()).reindex(index=names, columns=names, fill_value=0)
        cm.index.name = "Drawn"
        cm.columns.name = "Guessed"
        col.markdown(f"**{name}**")
        col.dataframe(cm.style.background_gradient(cmap="Greens", axis=None))
    st.caption("Rows are the 300 test drawings of each animal. Early on, both models guess cat too often.")

    raw_ok = at["raw_prediction"] == at["word"]
    pca_ok = at["pca_prediction"] == at["word"]
    groups = {"Both wrong": ~raw_ok & ~pca_ok, "Only PCA right": pca_ok & ~raw_ok, "Only raw right": raw_ok & ~pca_ok}
    group = st.radio("Show", list(groups), horizontal=True)
    st.caption(f"{int(groups[group].sum())} sketches. first 8:")
    picked = [k for k in order if groups[group][k]][:8] 
    cols = st.columns(4)
    for j, k in enumerate(picked):
        row = at.loc[k]
        cols[j % 4].image(to_img(render(test.loc[k, "drawing"][:STAGES[stage]]), 160), width=160)
        cols[j % 4].caption(f"{row['word']} (raw: {row['raw_prediction']}, PCA: {row['pca_prediction']})")
