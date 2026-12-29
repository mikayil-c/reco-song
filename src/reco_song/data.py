"""Dataset inspection and feature diagnostics for the project."""

import csv
from collections import Counter, defaultdict
from pathlib import Path

TARGET = "playlist_genre"
TRACK_ID = "track_id"
AUDIO_FEATURES = [
    "danceability", "energy", "key", "loudness", "mode", "speechiness",
    "acousticness", "instrumentalness", "liveness", "valence", "tempo",
    "duration_ms",
]
BOUNDED_FEATURES = [
    "danceability", "energy", "speechiness", "acousticness",
    "instrumentalness", "liveness", "valence",
]


def inspect_dataset(path: Path) -> tuple[dict[str, int], Counter[str]]:
    """Return verified row-level counts and the target class counts."""
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        columns = reader.fieldnames or []
        rows = list(reader)

    if TARGET not in columns or TRACK_ID not in columns:
        raise ValueError(f"Dataset must contain {TARGET!r} and {TRACK_ID!r} columns")
    missing_cells = sum(
        not (row.get(column) or "").strip()
        for row in rows
        for column in columns
    )
    track_labels: dict[str, set[str]] = defaultdict(set)
    track_rows: Counter[str] = Counter()
    exact_rows: set[tuple[str, ...]] = set()
    exact_duplicate_count = 0
    for row in rows:
        track_id = row[TRACK_ID]
        if track_id:
            track_rows[track_id] += 1
            track_labels[track_id].add(row[TARGET])
        signature = tuple(row.get(column, "") for column in columns)
        if signature in exact_rows:
            exact_duplicate_count += 1
        exact_rows.add(signature)

    summary = {
        "rows": len(rows),
        "columns": len(columns),
        "audio_features_expected_by_plan": sum(name in columns for name in AUDIO_FEATURES),
        "missing_cells": missing_cells,
        "track_ids_repeated": sum(count > 1 for count in track_rows.values()),
        "rows_with_repeated_track_id": sum(count for count in track_rows.values() if count > 1),
        "track_ids_with_conflicting_genre": sum(len(labels) > 1 for labels in track_labels.values()),
        "exact_duplicate_rows": exact_duplicate_count,
    }
    return summary, Counter(row[TARGET] for row in rows)


def feature_diagnostics(data):
    """Summarize IQR outliers and domain-rule violations."""
    diagnostic_rows = []
    for feature in AUDIO_FEATURES:
        values = data[feature]
        q1, q3 = values.quantile([0.25, 0.75])
        spread = q3 - q1
        lower, upper = q1 - 1.5 * spread, q3 + 1.5 * spread
        diagnostic_rows.append({
            "feature": feature,
            "minimum": values.min(),
            "q1": q1,
            "median": values.median(),
            "q3": q3,
            "maximum": values.max(),
            "iqr_lower_bound": lower,
            "iqr_upper_bound": upper,
            "iqr_outlier_count": int(((values < lower) | (values > upper)).sum()),
        })

    invalid_rows = []
    for feature in BOUNDED_FEATURES:
        count = int((~data[feature].between(0, 1)).sum())
        invalid_rows.append({"feature": feature, "valid_rule": "0 <= value <= 1", "invalid_count": count})
    invalid_rows.extend([
        {"feature": "key", "valid_rule": "integer from 0 through 11", "invalid_count": int((~data["key"].between(0, 11)).sum())},
        {"feature": "mode", "valid_rule": "0 or 1", "invalid_count": int((~data["mode"].isin([0, 1])).sum())},
        {"feature": "tempo", "valid_rule": "greater than 0", "invalid_count": int((data["tempo"] <= 0).sum())},
        {"feature": "duration_ms", "valid_rule": "greater than 0", "invalid_count": int((data["duration_ms"] <= 0).sum())},
    ])
    return diagnostic_rows, invalid_rows


def prepare_model_data(path: Path):
    """Apply the chosen row policy and return features, labels, and track IDs."""
    import pandas as pd

    data = pd.read_csv(path)
    raw_rows = len(data)
    conflicting_ids = int(
        data.groupby(TRACK_ID)[TARGET].nunique().gt(1).sum()
    )
    data = data.drop_duplicates(subset=TRACK_ID, keep="first").copy()
    tempo_zero_count = int(data["tempo"].eq(0).sum())
    data.loc[data["tempo"].eq(0), "tempo"] = float("nan")

    features = data[AUDIO_FEATURES].copy()
    labels = data[TARGET].copy()
    track_ids = data[TRACK_ID].copy()
    summary = {
        "raw_rows": raw_rows,
        "deduplicated_rows": len(data),
        "duplicate_rows_removed": raw_rows - len(data),
        "conflicting_track_ids_before_deduplication": conflicting_ids,
        "tempo_zero_values_marked_missing": tempo_zero_count,
    }
    return features, labels, track_ids, summary


def make_preprocessor(scale_numeric: bool = True):
    """Build train-fitted imputing/scaling and categorical key encoding."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    numeric_features = [feature for feature in AUDIO_FEATURES if feature != "key"]
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    numeric_pipeline = Pipeline(numeric_steps)
    key_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("one_hot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("key", key_pipeline, ["key"]),
    ])


def split_model_data(features, labels, track_ids, seed: int):
    """Create the stratified split and retain IDs. Only for leakage checking."""
    from sklearn.model_selection import train_test_split

    return train_test_split(
        features,
        labels,
        track_ids,
        test_size=0.20,
        random_state=seed,
        stratify=labels,
    )
