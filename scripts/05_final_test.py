"""Evaluate selected models once on the locked test split."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
)

from reco_song.config import SEED
from reco_song.data import prepare_model_data, split_model_data
from reco_song.models import make_baseline, make_tuned_models

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "spotify_songs.csv"
TABLE_DIR = ROOT / "reports" / "tables"
FIGURE_DIR = ROOT / "reports" / "figures"


def main() -> None:
    features, labels, track_ids, _ = prepare_model_data(DATA_PATH)
    X_train, X_test, y_train, y_test, _, _ = split_model_data(
        features, labels, track_ids, SEED
    )
    best_path = TABLE_DIR / "cv_best_params.json"
    with best_path.open(encoding="utf-8") as source:
        best_params = json.load(source)

    estimators = [("DummyClassifier", make_baseline())]
    for name, (pipeline, _) in make_tuned_models().items():
        pipeline.set_params(**{
            f"classifier__{key}": value
            for key, value in best_params[name].items()
        })
        estimators.append((name, pipeline))

    result_rows = []
    class_rows = []
    best_predictions = None
    best_name = pd.read_csv(TABLE_DIR / "cv_model_summary.csv").iloc[0]["model"]
    for name, estimator in estimators:
        estimator.fit(X_train, y_train)
        predictions = estimator.predict(X_test)
        accuracy = accuracy_score(y_test, predictions)
        macro_f1 = f1_score(y_test, predictions, average="macro")
        result_rows.append({
            "model": name,
            "test_accuracy": accuracy,
            "test_macro_f1": macro_f1,
        })
        report = classification_report(
            y_test, predictions, output_dict=True, zero_division=0
        )
        for genre, metrics in report.items():
            if genre in set(y_train.unique()):
                class_rows.append({
                    "model": name,
                    "playlist_genre": genre,
                    "precision": metrics["precision"],
                    "recall": metrics["recall"],
                    "f1": metrics["f1-score"],
                    "support": int(metrics["support"]),
                })
        if name == best_name:
            best_predictions = predictions

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(result_rows).to_csv(TABLE_DIR / "final_test_results.csv", index=False)
    pd.DataFrame(class_rows).to_csv(TABLE_DIR / "final_per_class_metrics.csv", index=False)

    labels_order = sorted(y_test.unique())
    matrix = confusion_matrix(y_test, best_predictions, labels=labels_order)
    pd.DataFrame(
        matrix,
        index=pd.Index(labels_order, name="true_genre"),
        columns=labels_order,
    ).to_csv(TABLE_DIR / "final_confusion_matrix.csv")
    display = ConfusionMatrixDisplay(matrix, display_labels=labels_order)
    display.plot(cmap="Blues", colorbar=False, values_format="d")
    display.ax_.set_title(f"Final test confusion matrix: {best_name}")
    display.ax_.set_xlabel("Predicted genre")
    display.ax_.set_ylabel("True genre")
    display.figure_.tight_layout()
    display.figure_.savefig(FIGURE_DIR / "05_final_confusion_matrix.png", dpi=180)
    plt.close(display.figure_)

    print("Final test evaluation completed once for each selected model.")
    print(pd.DataFrame(result_rows).to_string(index=False))
    print(f"CV-selected model for confusion matrix: {best_name}")


if __name__ == "__main__":
    main()
