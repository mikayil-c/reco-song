"""Create the Step 1 dataset profile tables."""

import csv
from pathlib import Path

from reco_song.data import inspect_dataset


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "spotify_songs.csv"
TABLE_DIR = ROOT / "reports" / "tables"


def write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Place spotify_songs.csv at {DATA_PATH}")
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    summary, class_counts = inspect_dataset(DATA_PATH)
    write_rows(
        TABLE_DIR / "dataset_overview.csv",
        [{"measure": measure, "value": value} for measure, value in summary.items()],
    )
    write_rows(
        TABLE_DIR / "class_counts.csv",
        [{"playlist_genre": genre, "count": count} for genre, count in sorted(class_counts.items())],
    )
    print(f"Dataset: {summary['rows']} rows x {summary['columns']} columns")
    print(f"Target classes: {len(class_counts)}")
    print(f"Missing cells: {summary['missing_cells']}")
    print(f"Conflicting track IDs: {summary['track_ids_with_conflicting_genre']}")
    print(f"Saved profile tables to {TABLE_DIR}")


if __name__ == "__main__":
    main()
