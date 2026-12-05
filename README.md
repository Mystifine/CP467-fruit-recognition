# CP467 Group 13: Fruit Recognition Using Colour and Shape Features

Classifies single 100×100 images of **apples, bananas and oranges** from the Fruits-360 dataset and compares three methods on the same held-out test set:

1. **HSV colour rules**: hand-written colour thresholds, no training
2. **KNN on colour**: 64-bin Hue × Saturation histogram
3. **KNN on colour + shape**: histogram plus aspect ratio, circularity and solidity

## 1. Setup

Clone the repository, open a terminal **in the project folder**, then run:

```
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
```

On macOS / Linux, activate with `source venv/bin/activate` instead.

In VS Code, select the `venv` Python as the interpreter and notebook kernel.

## 2. Dataset

Download **one** of these:

- **Our 900-image subset (recommended):** [Download Here](https://drive.google.com/file/d/1A4Vdh54qxw5OuLOfUUMa9xhcQIY3uR1E/view)
- **The full dataset:** https://www.kaggle.com/datasets/moltean/fruits (download it and use the `fruits-360_100x100` folder)

Place it so the folders look like this:

```
data/
  fruits-360_100x100/
    fruits-360/
      Training/
      Test/
```

The project uses its own split, not Fruits-360's Training/Test split. The 730 development and 170 test images are listed in `splits/dev.csv` and `splits/test.csv`. Whole varieties are held out for testing, so no fruit appears in both sets.

## 3. Run the project

Run every command from the project folder. Results are already saved in `results/`, so running these steps again should reproduce the same numbers.

| Step | Command | What it does |
|---|---|---|
| 1 | `python -m scripts.build_features` | Segments each image and saves its features to `results/features/` |
| 2 | `python -m scripts.tune` | Chooses K and the shape weight using cross-validation on the development set |
| 3 | `python -m scripts.evaluate` | Runs all three methods on the test set and saves the metrics, confusion matrices and predictions |
| 4 | `python -m scripts.predict "<path to image>"` | Predicts one or more images and saves a picture with the outline and the three predictions |

Example for step 4:

```
python -m scripts.predict "data/fruits-360_100x100/fruits-360/Test/Banana 1/r_15_100.jpg"
```

The output picture is saved in `results/figures/predictions/`. Green text means a correct prediction and red means wrong.

> **Do not run `python -m src.data`.** It rebuilds the train/test split and overwrites `splits/`. To see which fruit varieties exist without changing anything, run `python -m src.data list`.

## 4. Notebooks

Open them in VS Code and choose **Run All**.

| Notebook | Shows |
|---|---|
| `notebooks/features.ipynb` | How the colour and shape features differ between fruits |
| `notebooks/hsv_thresholds.ipynb` | How the HSV colour bands and thresholds were chosen from the development set (takes about 1–2 minutes) |
| `notebooks/segmentation_and_errors.ipynb` | Segmentation check, leakage check, and examples of correct and wrong predictions (cells 3–4 need step 3 above first) |

## 5. Project layout

```
src/
  data.py          dataset paths, train/test split, loading features
  segment.py       separates the fruit from the background
  features.py      colour histogram, shape features, hue fractions
  classifiers.py   HSV rules and KNN models
scripts/
  build_features.py, tune.py, evaluate.py, predict.py
notebooks/         analysis and figures for the report
splits/            dev.csv and test.csv (which images are in each set)
results/           features, chosen settings, metrics and figures
```

## Results

| Method | Test macro-F1 | Test accuracy |
|---|---|---|
| HSV colour rules | 0.805 | 0.818 |
| KNN colour (K = 51) | 0.614 | 0.618 |
| KNN colour + shape (K = 31, shape weight 3) | 0.826 | 0.824 |

Full results are in `results/metrics.csv` and `results/test_report.txt`.
