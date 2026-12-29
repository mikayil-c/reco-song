"""Create the leak-free train/test split and record its summary."""

from pathlib import Path

import pandas as pd

from reco_song.config import SEED
from reco_song.data import make_preprocessor, prepare_model_data, split_model_data

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "spotify_songs.csv"
SUMMARY_PATH = ROOT / "reports" / "tables" / "split_summary.csv"


def main() -> None:
    features, labels, track_ids, summary = prepare_model_data(DATA_PATH)
    X_train, X_test, y_train, y_test, ids_train, ids_test = split_model_data(
        features, labels, track_ids, SEED
    )

    overlap = set(ids_train).intersection(set(ids_test))
    if overlap:
        raise AssertionError(f"Track ID leakage detected: {len(overlap)} IDs overlap")

    summary.update({
        "train_rows": len(X_train),
        "test_rows_locked_until_step_5": len(X_test),
        "raw_input_features": features.shape[1],
        "seed": SEED,
        "train_test_track_id_overlap": len(overlap),
        "preprocessor": "median imputation + StandardScaler for numeric; one-hot key",
    })
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [{"measure": key, "value": value} for key, value in summary.items()]
    ).to_csv(SUMMARY_PATH, index=False)

    # Do not fit here: the preprocessor is fitted inside the model pipeline on training folds.
    make_preprocessor()
    print(f"Rows after duplicate removal: {len(features)}")
    print(f"Train rows: {len(X_train)}; locked test rows: {len(X_test)}")
    print(f"Track ID overlap: {len(overlap)}")
    print(f"Saved split summary to {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
