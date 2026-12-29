"""Create descriptive plots and value diagnostics without modifying the data."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from reco_song.data import AUDIO_FEATURES, feature_diagnostics

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "spotify_songs.csv"
FIGURE_DIR = ROOT / "reports" / "figures"
TABLE_DIR = ROOT / "reports" / "tables"


def main() -> None:
    data = pd.read_csv(DATA_PATH)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    counts = data["playlist_genre"].value_counts().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(x=counts.index, y=counts.values, color="#4C78A8", ax=ax)
    ax.set(title="Playlist genre counts", xlabel="Playlist genre", ylabel="Tracks")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "01_class_distribution.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(3, 4, figsize=(14, 9))
    for axis, feature in zip(axes.flat, AUDIO_FEATURES):
        sns.histplot(data=data, x=feature, bins=30, ax=axis, color="#4C78A8")
        axis.set_title(feature.replace("_", " ").title())
    fig.suptitle("Audio feature distributions", y=1.01)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "02_feature_histograms.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    box_features = ["danceability", "energy", "acousticness", "valence"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for axis, feature in zip(axes.flat, box_features):
        sns.boxplot(data=data, x="playlist_genre", y=feature, ax=axis, showfliers=False)
        axis.set_title(f"{feature.title()} by playlist genre")
        axis.set_xlabel("Playlist genre")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "03_genre_boxplots.png", dpi=180)
    plt.close(fig)

    correlations = data[AUDIO_FEATURES].corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(correlations, cmap="vlag", center=0, square=True, ax=ax)
    ax.set_title("Audio feature correlation matrix")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "04_correlation_heatmap.png", dpi=180)
    plt.close(fig)

    upper_triangle = correlations.where(
        pd.DataFrame(
            np.triu(np.ones(correlations.shape, dtype=bool), k=1),
            index=correlations.index,
            columns=correlations.columns,
        )
    )
    correlation_pairs = (
        upper_triangle.stack()
        .rename("correlation")
        .reset_index()
        .rename(columns={"level_0": "feature_a", "level_1": "feature_b"})
    )
    correlation_pairs["absolute_correlation"] = correlation_pairs["correlation"].abs()
    correlation_pairs.nlargest(5, "absolute_correlation").to_csv(
        TABLE_DIR / "top_correlations.csv", index=False
    )

    feature_rows, invalid_rows = feature_diagnostics(data)
    pd.DataFrame(feature_rows).to_csv(TABLE_DIR / "feature_diagnostics.csv", index=False)
    pd.DataFrame(invalid_rows).to_csv(TABLE_DIR / "invalid_value_checks.csv", index=False)
    print(f"Saved 4 exploration figures to {FIGURE_DIR}")
    print(f"Saved feature diagnostics to {TABLE_DIR}")
    print("Invalid value counts:")
    print(pd.DataFrame(invalid_rows).to_string(index=False))
    print("Tempo == 0 rows:", int((data["tempo"] == 0).sum()))
    print("Key values:", sorted(data["key"].unique().tolist()))


if __name__ == "__main__":
    main()
