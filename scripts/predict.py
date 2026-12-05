import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from src.classifiers import build_X, hsv_predict, make_knn
from src.data import FIGURES_DIR, RESULTS_DIR, get_fruit, load_features
from src.features import extract_features
from src.segment import draw_result, load_image

METHODS = ["hsv_rules", "knn_color", "knn_color_shape"]
SHORT_NAMES = {"hsv_rules": "HSV", "knn_color": "KNN-C", "knn_color_shape": "KNN-CS"}


def train_knn_models():
    dev = load_features("dev")
    with open(RESULTS_DIR / "best_params.json") as f:
        best = json.load(f)

    models = {}
    for name, use_shape in [("knn_color", False), ("knn_color_shape", True)]:
        k = best[name]["k"]
        weight = best[name].get("shape_weight", 1.0)
        model = make_knn(k, use_shape, weight)
        model.fit(build_X(dev, use_shape), dev["label"])
        models[name] = model
    return models


def predict_image(features, models):
    one_image = {
        "hist": features["hist"].reshape(1, -1),
        "shape": features["shape"].reshape(1, -1),
    }

    predictions = {}
    predictions["hsv_rules"] = hsv_predict(features["hue"].reshape(1, -1))[0]
    predictions["knn_color"] = models["knn_color"].predict(build_X(one_image, False))[0]
    predictions["knn_color_shape"] = models["knn_color_shape"].predict(build_X(one_image, True))[0]
    return predictions


def true_label(path):
    folder = Path(path).parent.name
    if folder == "":
        return None
    return get_fruit(folder)


def draw_panels(img, contour, predictions, truth):
    panels = []
    for name in METHODS:
        label = SHORT_NAMES[name] + ": " + predictions[name]
        if truth is None:
            correct = None
        else:
            correct = predictions[name] == truth
        panels.append(draw_result(img, contour, label, correct))
    return np.hstack(panels)


def main():
    parser = argparse.ArgumentParser(description="Predict the fruit in one or more images with all three methods.")
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, default=FIGURES_DIR / "predictions")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    models = train_knn_models()

    for path in args.images:
        img = load_image(path)
        features = extract_features(img)
        if features["contour"] is None:
            print(path, "-> no fruit found")
            continue

        predictions = predict_image(features, models)
        truth = true_label(path)
        result = draw_panels(img, features["contour"], predictions, truth)

        out_file = args.out / (path.parent.name + "_" + path.stem + ".png")
        cv2.imwrite(str(out_file), result)

        print(path)
        print("  true label:", truth)
        for name in METHODS:
            print("  " + name + ":", predictions[name])
        print("  saved", out_file)


if __name__ == "__main__":
    main()
