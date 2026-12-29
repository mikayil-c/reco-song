"""Training-only analysis of parameter and scaling effects, plus RF importance."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

from reco_song.config import SEED
from reco_song.data import AUDIO_FEATURES, prepare_model_data, split_model_data, make_preprocessor
from reco_song.models import make_tuned_models

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "spotify_songs.csv"
TABLE_DIR = ROOT / "reports" / "tables"
FIGURE_DIR = ROOT / "reports" / "figures"


def main() -> None:
    features, labels, track_ids, _ = prepare_model_data(DATA_PATH)
    X_train, _, y_train, _, _, _ = split_model_data(features, labels, track_ids, SEED)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    best = json.loads((TABLE_DIR / "cv_best_params.json").read_text(encoding="utf-8"))
    cv_rows = []
    models = make_tuned_models()

    # Compare scaling using the selected kNN and SVM settings, on training folds only.
    for name in ["kNN", "RBF SVM"]:
        for scaled in [True, False]:
            if name == "kNN":
                from sklearn.neighbors import KNeighborsClassifier
                estimator = KNeighborsClassifier(**best[name])
            else:
                from sklearn.svm import SVC
                estimator = SVC(kernel="rbf", **best[name])
            pipeline = Pipeline([
                ("preprocess", make_preprocessor(scale_numeric=scaled)),
                ("classifier", estimator),
            ])
            scores = cross_validate(
                pipeline, X_train, y_train, cv=cv, scoring="f1_macro", n_jobs=1
            )
            cv_rows.append({
                "model": name,
                "numeric_scaling": scaled,
                "cv_macro_f1_mean": scores["test_score"].mean(),
                "cv_macro_f1_std": scores["test_score"].std(),
            })
            print(f"{name}, scaling={scaled}: {scores['test_score'].mean():.4f}", flush=True)
    pd.DataFrame(cv_rows).to_csv(TABLE_DIR / "scaling_comparison.csv", index=False)

    search = pd.read_csv(TABLE_DIR / "cv_search_results.csv")
    search["parameters"] = search["candidate"].map(json.loads)
    parameter_rows = []
    for model_name, parameter_name in [("Random Forest", "max_depth"), ("RBF SVM", "C")]:
        subset = search[search["model"] == model_name].copy()
        subset["parameter_value"] = subset["parameters"].map(
            lambda parameters: parameters[f"classifier__{parameter_name}"]
        )
        for value, group in subset.groupby("parameter_value", dropna=False):
            parameter_rows.append({
                "model": model_name,
                "parameter": parameter_name,
                "value": "None" if pd.isna(value) else str(value),
                "mean_candidate_macro_f1": group["cv_macro_f1_mean"].mean(),
                "best_candidate_macro_f1": group["cv_macro_f1_mean"].max(),
            })
    pd.DataFrame(parameter_rows).to_csv(TABLE_DIR / "model_parameter_effects.csv", index=False)

    knn = search[search["model"] == "kNN"].copy()
    knn["n_neighbors"] = knn["candidate"].str.extract(r"n_neighbors[^0-9]*(\d+)").astype(int)
    fig, ax = plt.subplots(figsize=(7, 5))
    for weights, group in knn.groupby(knn["candidate"].str.contains("distance").map({True: "distance", False: "uniform"})):
        ax.plot(group["n_neighbors"], group["cv_macro_f1_mean"], marker="o", label=weights)
    ax.set(title="kNN validation macro-F1 by number of neighbors", xlabel="n_neighbors", ylabel="Mean CV macro-F1")
    ax.legend(title="weights")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "06_knn_parameter_effect.png", dpi=180)
    plt.close(fig)

    # Refit the CV-selected forest on training data for feature importance only.
    rf, _ = models["Random Forest"]
    rf.set_params(**{f"classifier__{key}": value for key, value in best["Random Forest"].items()})
    rf.fit(X_train, y_train)
    names = rf.named_steps["preprocess"].get_feature_names_out()
    importances = rf.named_steps["classifier"].feature_importances_
    importance = pd.DataFrame({"feature": names, "importance": importances}).sort_values("importance", ascending=False)
    importance.to_csv(TABLE_DIR / "rf_feature_importance.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 6))
    top = importance.head(12).sort_values("importance")
    ax.barh(top["feature"], top["importance"], color="#4C78A8")
    ax.set(title="Random Forest feature importance", xlabel="Importance", ylabel="Audio feature")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "07_rf_feature_importance.png", dpi=180)
    plt.close(fig)

    # Out-of-fold training errors give song examples without reusing locked test predictions.
    cv_predictions = cross_val_predict(rf, X_train, y_train, cv=cv, n_jobs=1)
    metadata = pd.read_csv(DATA_PATH).drop_duplicates(subset="track_id", keep="first")
    metadata = metadata.loc[X_train.index]
    wrong = metadata.loc[cv_predictions != y_train.to_numpy()].copy()
    wrong["true_genre"] = y_train.to_numpy()[cv_predictions != y_train.to_numpy()]
    wrong["predicted_genre"] = cv_predictions[cv_predictions != y_train.to_numpy()]
    examples = wrong.sample(n=min(15, len(wrong)), random_state=SEED)
    keep = ["track_name", "track_artist", "true_genre", "predicted_genre", "key", "danceability", "energy", "acousticness", "valence"]
    examples[keep].to_csv(TABLE_DIR / "oof_misclassified_examples.csv", index=False)

    # Combine dataset class counts with already-saved final test recall; no test rerun.
    class_counts = metadata["playlist_genre"].value_counts().rename_axis("playlist_genre").reset_index(name="train_count")
    final_metrics = pd.read_csv(TABLE_DIR / "final_per_class_metrics.csv")
    rf_metrics = final_metrics[final_metrics["model"] == "Random Forest"]
    class_counts.merge(rf_metrics[["playlist_genre", "recall", "support"]], on="playlist_genre").to_csv(
        TABLE_DIR / "class_count_vs_test_recall.csv", index=False
    )
    print("Saved Step 6 analyses; song-level error examples are out-of-fold training errors.")


if __name__ == "__main__":
    main()
