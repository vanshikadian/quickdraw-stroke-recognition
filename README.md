# When Does It Start Looking Like a Cat?

[Open the Quick, Draw! app](https://quickdraw-stroke-recognition.streamlit.app/)

CMSE 830 final project. Can a model that uses PCA recognize a sketch as early as a model that sees all 784 pixels?

This is meant for students learning image classification. The app lets you watch a real Quick, Draw! sketch get drawn stroke by stroke, make your own guess, and compare it with two models: the same 5-nearest-neighbor classifier on raw pixels and on PCA features. Both are tested after 1 to 8 strokes and on the finished sketch.

It builds on my HW08 pilot. New since then: a bigger test set (900 drawings instead of 240), stroke budgets 3 to 8, paired bootstrap intervals, results by animal, a fourth-stroke comparison, a rerun on 10 new random splits, and the Streamlit app.

## Files

- `get_data.py` downloads the data (only needed if `data/` is missing)
- `experiment.py` cleans the data, makes the images, picks the PCA size and writes everything to `results/`
- `repeat_splits.py` reruns the comparison on 10 new splits
- `app.py` is the Streamlit app
- `data/` has the sampled drawings and a checksum, `results/` has the outputs the app reads

## How to run

Python 3.11 or later. From this folder:

```bash
python -m pip install -r requirements.txt
python experiment.py
python repeat_splits.py
python -m streamlit run app.py
```

The data and results are already included, so you can skip straight to the last line. `experiment.py` takes about a minute and `repeat_splits.py` a few minutes. If you rerun the experiment, restart Streamlit so it reloads the results.

The app has four tabs:

- Sketch replay: move the slider to add strokes, pick a guess to see what both models said, and reveal the label. "Show what the PCA model sees" rebuilds the sketch from its PCA features (the first time takes a few seconds).
- The data: data checks, strokes per drawing, and the average drawing for each animal.
- Test results: accuracy at each stroke budget with intervals, how the PCA size was chosen, the fourth-stroke comparison and the repeated splits. The category menu changes all of these.
- Where the models miss: confusion tables at any stroke budget, and examples of sketches both models or only one model got wrong.

## Data and method

- Data is from Google's Quick, Draw! raw stroke files. I took the first 3,000 cat, dog and rabbit drawings and kept the drawing ID, prompt, the game's recognized flag and the strokes. One row = one drawing.
- Removed duplicate IDs and identical stroke paths (none turned up) and drawings with only one stroke (7 cats, 190 dogs, 46 rabbits). A one-stroke drawing looks the same at every stroke budget.
- Sampled 1,500 per animal (seed 42) and split by drawing into 2,700 train, 900 validation and 900 test. The same split is used at every stroke budget, so every view of one drawing stays in one split.
- Each view is drawn onto a 28 x 28 image, scaled using only the strokes visible so far. Otherwise the finished drawing's size would leak into the early views.
- PCA is fit on the training images only. The size (10, 25, 50 or 100) was picked by average validation accuracy at 1 stroke, 2 strokes and finished, and that size (50) was used at every stage.
- Always guessing one animal gives 33.3% because the test set is balanced. The 95% intervals are a paired bootstrap within each animal on this test set, so they don't cover what would happen with a different split. That is what `repeat_splits.py` is for.

## Results files

- `data_check.csv`: counts before and after filtering
- `drawing_split.csv`: which split each drawing is in
- `validation_accuracy.csv`: validation accuracy for each PCA size
- `pca_variance.csv`: share of pixel variance kept by 1 to 100 components at each stage
- `test_accuracy.csv`: accuracy, intervals and how often only one model was right, overall and by animal
- `test_predictions.csv`: both models' guesses for every test drawing at every stage
- `repeated_splits.csv` and `repeated_splits_summary.csv`: results on the 10 new splits
- `accuracy.png`: the accuracy curve

## Repeated splits

`repeat_splits.py` keeps the same 4,500 drawings and method, but uses 10 new splits (seeds 1 to 10) and picks the PCA size again each time. `python repeat_splits.py --check` runs seed 42 and gives the same numbers as `test_accuracy.csv`.

- PCA was ahead on all 10 splits at 2 and 3 strokes, and 9 of 10 at 1 stroke (the other one was a tie). Average gaps were +2.7, +3.1 and +1.5 points.
- From 4 strokes on, PCA was ahead on 3 to 8 of the 10 splits, with average gaps of 0.0 to +0.6.
- At 2 strokes PCA helped rabbits on all 10 splits (+9.9 on average). Dogs were 5 and 5, so the -5.7 for dogs on my main split doesn't hold up.
- The main split's +3.6 at 3 strokes is higher than any of the new splits (+0.2 to +2.8).
- Validation picked 25, 50 or 100 components depending on the split.

## Limitations

- One slice of the data (the first 3,000 per animal) and only three animals.
- Leaving out one-stroke drawings removed far more dogs than cats or rabbits.
- Both models see a flat image, so stroke order and timing aren't used.
- Raw-pixel images are pure black and white, so distances are whole numbers and ties are common. When training sketches tie for 5th nearest, which one scikit-learn keeps can differ between computers. Running the same code on another computer changed 73 of the 8,100 raw-pixel test guesses (all ties). PCA guesses didn't change. The 3-stroke result is the same either way, and the 2-stroke rabbit gap moved from +10.0 to +8.7.

## Sources

- [Google Quick, Draw! Dataset](https://github.com/googlecreativelab/quickdraw-dataset), Google, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- [Recognition of Partial Drawing Sequences for Constructing an AI Player in Drawing Werewolf](https://www.mdpi.com/2079-9292/15/6/1189), related work on recognizing partial sketches with sequence models
- scikit-learn, pandas, NumPy, Matplotlib, Pillow and Streamlit

## AI disclosure

I developed the project question and chose to examine rabbits and dogs separately. I wanted to know whether the small overall difference at two strokes also held for each animal. I worked on the analysis in experiment.py and the replay in app.py, with coding help from Codex on data preparation and the Streamlit interface. I used Claude Code for the repeated-split debugging.
