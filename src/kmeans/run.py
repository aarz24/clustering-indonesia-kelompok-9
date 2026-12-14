"""Reproducible K-Means clustering for the shared Indonesia 2024 dataset.

Jalankan dari root repository:
    python src/kmeans/run.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


DEFAULT_INPUT = Path("data/processed/indonesia_cluster.csv")
DEFAULT_OUTPUT = Path("src/kmeans")
FEATURE_COLUMNS = [
    "uhh_tahun",
    "hls_tahun",
    "rls_tahun",
    "pengeluaran_ribu_rp",
]
LABEL_COLUMN = "provinsi"
DEFAULT_K = 4
RANDOM_STATE = 42
N_INIT = 20


def validate_and_prepare(
    frame: pd.DataFrame,
    label_column: str = LABEL_COLUMN,
    feature_columns: list[str] | None = None,
) -> tuple[list[str], np.ndarray]:
    """Validate input DataFrame and extract the numeric feature matrix."""
    if frame.empty:
        raise ValueError("Dataset tidak memiliki baris.")
    if label_column not in frame.columns:
        raise ValueError(f"Kolom label {label_column!r} tidak ditemukan.")
    if frame[label_column].isna().any():
        raise ValueError(f"Kolom label {label_column!r} mengandung nilai kosong.")

    selected = list(feature_columns or FEATURE_COLUMNS)
    missing = [col for col in selected if col not in frame.columns]
    if missing:
        raise ValueError(f"Fitur tidak ditemukan: {', '.join(missing)}")
    if label_column in selected:
        raise ValueError("Kolom label wilayah tidak boleh dimasukkan sebagai fitur.")

    values = frame[selected].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Fitur mengandung nilai kosong atau tidak hingga.")
    return selected, values


def evaluate_k_range(
    scaled: np.ndarray,
    k_min: int = 2,
    k_max: int = 6,
    random_state: int = RANDOM_STATE,
    n_init: int = N_INIT,
) -> tuple[pd.DataFrame, dict[int, KMeans]]:
    """Fit K-Means for k in [k_min, k_max] and compute inertia & silhouette."""
    n_samples = scaled.shape[0]
    upper_k = min(k_max, n_samples - 1)
    if k_min < 2 or k_min > upper_k:
        raise ValueError(f"Rentang k tidak valid: [{k_min}, {upper_k}] untuk n={n_samples}.")

    rows: list[dict[str, Any]] = []
    models: dict[int, KMeans] = {}
    for k in range(k_min, upper_k + 1):
        model = KMeans(n_clusters=k, n_init=n_init, random_state=random_state)
        labels = model.fit_predict(scaled)
        sil = float(silhouette_score(scaled, labels))
        rows.append(
            {
                "k": k,
                "inertia": float(model.inertia_),
                "silhouette": sil,
            }
        )
        models[k] = model

    return pd.DataFrame(rows), models


def plot_elbow_silhouette(
    k_table: pd.DataFrame,
    chosen_k: int,
    output_path: Path,
) -> None:
    """Save side-by-side Elbow (Inertia) and Silhouette Score plots."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), dpi=150)

    axes[0].plot(k_table["k"], k_table["inertia"], marker="o", color="#1f4e79", linewidth=2)
    chosen_row = k_table.loc[k_table["k"] == chosen_k].iloc[0]
    axes[0].scatter([chosen_k], [chosen_row["inertia"]], color="#c0392b", s=90, zorder=5, label=f"k dipilih = {chosen_k}")
    axes[0].set_title("Metode Elbow (Inertia vs k)")
    axes[0].set_xlabel("Jumlah Cluster (k)")
    axes[0].set_ylabel("Inertia (Within-Cluster SSE)")
    axes[0].set_xticks(k_table["k"])
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend()

    axes[1].plot(k_table["k"], k_table["silhouette"], marker="s", color="#117a65", linewidth=2)
    axes[1].scatter([chosen_k], [chosen_row["silhouette"]], color="#c0392b", s=90, zorder=5, label=f"k dipilih = {chosen_k}")
    axes[1].set_title("Silhouette Score vs k")
    axes[1].set_xlabel("Jumlah Cluster (k)")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].set_xticks(k_table["k"])
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend()

    fig.suptitle("Evaluasi Pemilihan Jumlah Cluster K-Means (38 Provinsi, 2024)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_pca_clusters(
    scaled: np.ndarray,
    labels: np.ndarray,
    provinces: pd.Series,
    model: KMeans,
    output_path: Path,
) -> tuple[float, float]:
    """Project standardized features to 2D PCA and plot K-Means clusters."""
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    coords = pca.fit_transform(scaled)
    centroids_2d = pca.transform(model.cluster_centers_)
    var_ratio = pca.explained_variance_ratio_ * 100.0

    palette = ["#1f77b4", "#2ca02c", "#d62728", "#ff7f0e", "#9467bd", "#8c564b"]
    unique_clusters = sorted(np.unique(labels))

    fig, ax = plt.subplots(figsize=(10.5, 7.2), dpi=150)
    for c in unique_clusters:
        mask = labels == c
        color = palette[c % len(palette)]
        ax.scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=75,
            color=color,
            alpha=0.88,
            edgecolors="white",
            linewidth=0.8,
            label=f"Cluster {c} (n={int(mask.sum())})",
        )

    ax.scatter(
        centroids_2d[:, 0],
        centroids_2d[:, 1],
        marker="X",
        s=180,
        color="black",
        edgecolors="white",
        linewidth=1.0,
        zorder=6,
        label="Centroid",
    )

    for idx, prov in enumerate(provinces):
        ax.annotate(
            str(prov),
            (coords[idx, 0], coords[idx, 1]),
            fontsize=6.8,
            alpha=0.85,
            xytext=(4, 3),
            textcoords="offset points",
        )

    ax.axhline(0, color="gray", linestyle=":", linewidth=0.8, alpha=0.6)
    ax.axvline(0, color="gray", linestyle=":", linewidth=0.8, alpha=0.6)
    ax.set_title(
        f"Visualisasi Cluster K-Means (k={len(unique_clusters)}) pada Proyeksi PCA 2D",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xlabel(f"PC1 ({var_ratio[0]:.1f}% varians)")
    ax.set_ylabel(f"PC2 ({var_ratio[1]:.1f}% varians)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="best", frameon=True)

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return float(var_ratio[0]), float(var_ratio[1])


def plot_cluster_profiles(
    clustered_df: pd.DataFrame,
    features: list[str],
    output_path: Path,
) -> None:
    """Plot mean original feature values per cluster across 4 subplots."""
    titles = {
        "uhh_tahun": "UHH (tahun)",
        "hls_tahun": "HLS (tahun)",
        "rls_tahun": "RLS (tahun)",
        "pengeluaran_ribu_rp": "Pengeluaran (ribu Rp)",
    }
    palette = ["#1f77b4", "#2ca02c", "#d62728", "#ff7f0e", "#9467bd", "#8c564b"]
    summary = clustered_df.groupby("cluster")[features].mean().sort_index()
    clusters = summary.index.tolist()
    colors = [palette[c % len(palette)] for c in clusters]

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.0), dpi=150)
    for ax, feat in zip(axes.flat, features):
        vals = summary[feat].to_numpy()
        bars = ax.bar([f"C{c}" for c in clusters], vals, color=colors, edgecolor="black", linewidth=0.6)
        ax.set_title(titles.get(feat, feat), fontsize=10.5, fontweight="bold")
        ax.set_ylabel("Rata-rata nilai asli")
        ax.grid(True, axis="y", linestyle="--", alpha=0.4)
        for bar, val in zip(bars, vals):
            fmt = f"{val:,.0f}" if feat == "pengeluaran_ribu_rp" else f"{val:.2f}"
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                fmt,
                ha="center",
                va="bottom",
                fontsize=8.5,
            )
        ax.set_ylim(0, max(vals) * 1.15)

    fig.suptitle("Profil Rata-Rata Nilai Asli Tiap Cluster K-Means", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def run_pipeline(
    input_path: Path = DEFAULT_INPUT,
    output_dir: Path = DEFAULT_OUTPUT,
    chosen_k: int = DEFAULT_K,
    k_min: int = 2,
    k_max: int = 6,
    random_state: int = RANDOM_STATE,
    n_init: int = N_INIT,
) -> dict[str, Any]:
    """Execute full preprocessing, k-comparison, clustering, and artifact export."""
    frame = pd.read_csv(input_path)
    features, values = validate_and_prepare(frame, LABEL_COLUMN, FEATURE_COLUMNS)

    # Preprocessing: fit StandardScaler on the 38 x 4 numeric matrix
    scaler = StandardScaler()
    scaled = scaler.fit_transform(values)

    k_table, models = evaluate_k_range(
        scaled,
        k_min=k_min,
        k_max=k_max,
        random_state=random_state,
        n_init=n_init,
    )

    if chosen_k not in models:
        raise ValueError(f"chosen_k={chosen_k} tidak ada dalam rentang evaluasi [{k_min}, {k_max}].")

    final_model = models[chosen_k]
    labels = final_model.labels_

    # Re-number clusters ordered by mean pengeluaran_ribu_rp (descending or ascending)
    # Using ascending order (0 = terendah, k-1 = tertinggi) for intuitive reading
    temp_df = frame[[LABEL_COLUMN] + features].copy()
    temp_df["_raw_cluster"] = labels
    order = (
        temp_df.groupby("_raw_cluster")["pengeluaran_ribu_rp"]
        .mean()
        .sort_values(ascending=True)
        .index.tolist()
    )
    remap = {old: new for new, old in enumerate(order)}
    ordered_labels = np.array([remap[int(lbl)] for lbl in labels], dtype=int)

    # Update model cluster_centers_ order to match ordered_labels for plotting
    ordered_model = KMeans(n_clusters=chosen_k, n_init=n_init, random_state=random_state)
    ordered_model.cluster_centers_ = final_model.cluster_centers_[order]

    result_df = frame[[LABEL_COLUMN] + features].copy()
    result_df["cluster"] = ordered_labels

    # Cluster size and profile summary in original units
    summary_rows: list[dict[str, Any]] = []
    for c in range(chosen_k):
        sub = result_df.loc[result_df["cluster"] == c]
        row: dict[str, Any] = {
            "cluster": c,
            "jumlah_provinsi": int(len(sub)),
            "persentase": round(100.0 * len(sub) / len(result_df), 2),
        }
        for feat in features:
            row[f"{feat}_mean"] = round(float(sub[feat].mean()), 2)
            row[f"{feat}_min"] = round(float(sub[feat].min()), 2)
            row[f"{feat}_max"] = round(float(sub[feat].max()), 2)
        summary_rows.append(row)
    summary_df = pd.DataFrame(summary_rows)

    figures_dir = output_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    k_table.to_csv(output_dir / "k_comparison.csv", index=False)
    result_df.to_csv(output_dir / "clusters.csv", index=False)
    summary_df.to_csv(output_dir / "cluster_summary.csv", index=False)

    plot_elbow_silhouette(k_table, chosen_k, figures_dir / "elbow_silhouette.png")
    pc1_var, pc2_var = plot_pca_clusters(
        scaled,
        ordered_labels,
        result_df[LABEL_COLUMN],
        ordered_model,
        figures_dir / "pca_clusters.png",
    )
    plot_cluster_profiles(result_df, features, figures_dir / "cluster_profiles.png")

    chosen_metrics = k_table.loc[k_table["k"] == chosen_k].iloc[0]
    metadata = {
        "input_path": str(input_path),
        "n_samples": int(len(result_df)),
        "features": features,
        "scaler": "StandardScaler",
        "scaler_mean": [round(float(x), 4) for x in scaler.mean_],
        "scaler_scale": [round(float(x), 4) for x in scaler.scale_],
        "random_state": random_state,
        "n_init": n_init,
        "chosen_k": chosen_k,
        "inertia": round(float(chosen_metrics["inertia"]), 4),
        "silhouette_score": round(float(chosen_metrics["silhouette"]), 4),
        "pca_explained_variance_pct": [round(pc1_var, 2), round(pc2_var, 2)],
        "cluster_sizes": {int(r["cluster"]): int(r["jumlah_provinsi"]) for r in summary_rows},
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="K-Means clustering untuk dataset IPM Indonesia 2024.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Path ke CSV dataset bersama.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Direktori output src/kmeans.")
    parser.add_argument("--k", type=int, default=DEFAULT_K, help=f"Jumlah cluster k (default: {DEFAULT_K}).")
    parser.add_argument("--k-min", type=int, default=2, help="Nilai k minimum untuk perbandingan.")
    parser.add_argument("--k-max", type=int, default=6, help="Nilai k maksimum untuk perbandingan.")
    args = parser.parse_args()

    metadata = run_pipeline(
        input_path=args.input,
        output_dir=args.output,
        chosen_k=args.k,
        k_min=args.k_min,
        k_max=args.k_max,
    )
    print(json.dumps(metadata, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
