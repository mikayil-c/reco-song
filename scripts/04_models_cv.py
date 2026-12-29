"""Run the baseline and model grids on the training split only."""

from pathlib import Path

from reco_song.config import SEED
from reco_song.data import prepare_model_data, split_model_data
from reco_song.evaluate import run_model_comparison

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "spotify_songs.csv"
TABLE_DIR = ROOT / "reports" / "tables"


def main() -> None:
    features, labels, track_ids, _ = prepare_model_data(DATA_PATH)
    X_train, _, y_train, _, _, _ = split_model_data(
        features, labels, track_ids, SEED
    )
    # The split is recreated deterministically; the locked test partition is not scored or tuned.
    summary = run_model_comparison(X_train, y_train, TABLE_DIR)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
