"""Run training-only cross-validation and save auditable result tables."""

import json
import time
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate

from reco_song.config import SEED
from reco_song.models import make_baseline, make_tuned_models


SCORING = {"macro_f1": "f1_macro", "accuracy": "accuracy"}


def run_model_comparison(X_train, y_train, table_dir: Path):
    """Compare baseline and tuned pipelines using only the training data."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    table_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    candidate_rows = []
    best_params = {}

    baseline_started = time.perf_counter()
    baseline_scores = cross_validate(
        make_baseline(), X_train, y_train, cv=cv, scoring=SCORING,
        n_jobs=1, return_train_score=False,
    )
    baseline_elapsed = time.perf_counter() - baseline_started
    summaries.append({
        "model": "DummyClassifier",
        "cv_macro_f1_mean": baseline_scores["test_macro_f1"].mean(),
        "cv_macro_f1_std": baseline_scores["test_macro_f1"].std(),
        "cv_accuracy_mean": baseline_scores["test_accuracy"].mean(),
        "cv_accuracy_std": baseline_scores["test_accuracy"].std(),
        "mean_fit_seconds": baseline_scores["fit_time"].mean(),
        "search_minutes": round(baseline_elapsed / 60, 1),
        "best_params": "strategy=most_frequent",
    })
    print(f"Dummy baseline complete ({baseline_elapsed:.1f}s)", flush=True)

    for name, (pipeline, parameter_grid) in make_tuned_models().items():
        started = time.perf_counter()
        search = GridSearchCV(
            pipeline,
            parameter_grid,
            scoring=SCORING,
            refit="macro_f1",
            cv=cv,
            n_jobs=1,
            return_train_score=False,
            error_score="raise",
        )
        search.fit(X_train, y_train)
        elapsed = time.perf_counter() - started
        scores = search.cv_results_
        best_index = search.best_index_
        params_for_model = {
            key.replace("classifier__", ""): value
            for key, value in search.best_params_.items()
        }
        best_params[name] = params_for_model
        summaries.append({
            "model": name,
            "cv_macro_f1_mean": scores["mean_test_macro_f1"][best_index],
            "cv_macro_f1_std": scores["std_test_macro_f1"][best_index],
            "cv_accuracy_mean": scores["mean_test_accuracy"][best_index],
            "cv_accuracy_std": scores["std_test_accuracy"][best_index],
            "mean_fit_seconds": scores["mean_fit_time"][best_index],
            "search_minutes": round(elapsed / 60, 1),
            "best_params": json.dumps(params_for_model, sort_keys=True),
        })
        for index, parameters in enumerate(scores["params"]):
            candidate_rows.append({
                "model": name,
                "candidate": json.dumps(parameters, sort_keys=True),
                "cv_macro_f1_mean": scores["mean_test_macro_f1"][index],
                "cv_macro_f1_std": scores["std_test_macro_f1"][index],
                "cv_accuracy_mean": scores["mean_test_accuracy"][index],
                "cv_accuracy_std": scores["std_test_accuracy"][index],
                "rank_by_macro_f1": scores["rank_test_macro_f1"][index],
            })
        print(
            f"{name} complete ({elapsed / 60:.1f} min); "
            f"best macro-F1={search.best_score_:.4f}",
            flush=True,
        )

    summary = pd.DataFrame(summaries).sort_values("cv_macro_f1_mean", ascending=False)
    summary.to_csv(table_dir / "cv_model_summary.csv", index=False)
    pd.DataFrame(candidate_rows).to_csv(table_dir / "cv_search_results.csv", index=False)
    with (table_dir / "cv_best_params.json").open("w", encoding="utf-8") as output:
        json.dump(best_params, output, indent=2)
    return summary
