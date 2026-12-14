"""Reproducible Ward hierarchical clustering for the shared Indonesia dataset."""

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
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


DEFAULT_INPUT = Path("data/processed/indonesia_cluster.csv")
DEFAULT_OUTPUT = Path("src/hierarchical")


def _validate_and_select_features(
    frame: pd.DataFrame,
    label_column: str,
    feature_columns: list[str] | None,
) -> tuple[list[str], np.ndarray]:
    if frame.empty:
        raise ValueError("Dataset tidak memiliki baris.")
    if label_column not in frame.columns:
        raise ValueError(
            f"Kolom label {label_column!r} tidak ditemukan. "
            f"Kolom tersedia: {', '.join(map(str, frame.columns))}"
        )
    if frame[label_column].isna().any():
        raise ValueError(f"Kolom label {label_column!r} mengandung nilai kosong.")

    if feature_columns is None:
        selected = [
            str(column)
            for column in frame.select_dtypes(include=[np.number]).columns
            if column != label_column
        ]
    else:
        selected = feature_columns
        missing = [column for column in selected if column not in frame.columns]
        if missing:
            raise ValueError(f"Fitur tidak ditemukan: {', '.join(missing)}")

    if not selected:
        raise ValueError(
            "Tidak ada fitur numerik. Tentukan fitur numerik dengan --features."
        )
    if label_column in selected:
        raise ValueError("Kolom label tidak boleh menjadi fitur clustering.")

    try:
        values = frame[selected].to_numpy(dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError("Semua fitur clustering harus berisi angka.") from error

    if not np.isfinite(values).all():
        raise ValueError(
            "Fitur mengandung nilai kosong atau tidak hingga; "
            "bersihkan data sebelum clustering."
        )
    return selected, values


def analyze(
    frame: pd.DataFrame,
    label_column: str = "provinsi",
    feature_columns: list[str] | None = None,
    max_clusters: int = 6,
    n_clusters: int | None = None,
) -> dict[str, Any]:
    """Scale features, select/fit Ward clusters, and return reproducible results."""
    features, values = _validate_and_select_features(
        frame, label_column, feature_columns
    )
    n_samples = len(frame)
    if n_samples < 3:
        raise ValueError("Diperlukan minimal 3 baris untuk evaluasi silhouette.")
    if max_clusters < 2:
        raise ValueError("--max-clusters harus minimal 2.")
    if n_clusters is not None and not 2 <= n_clusters < n_samples:
        raise ValueError(
            f"--n-clusters harus antara 2 dan {n_samples - 1}."
        )

    scaled = StandardScaler().fit_transform(values)
    upper_k = min(max_clusters, n_samples - 1)
    candidate_scores: dict[str, float] = {}
    candidate_labels: dict[int, np.ndarray] = {}

    for k in range(2, upper_k + 1):
        labels = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(
            scaled
        )
        candidate_labels[k] = labels
        candidate_scores[str(k)] = float(silhouette_score(scaled, labels))

    selected_k = (
        n_clusters
        if n_clusters is not None
        else max(candidate_scores, key=lambda key: candidate_scores[key])
    )
    selected_k = int(selected_k)
    labels = candidate_labels.get(selected_k)
    if labels is None:
        labels = AgglomerativeClustering(
            n_clusters=selected_k, linkage="ward"
        ).fit_predict(scaled)

    assignments = frame[[label_column]].copy()
    assignments["cluster"] = labels + 1

    profile_data = frame[features].copy()
    profile_data["cluster"] = labels + 1
    profiles = profile_data.groupby("cluster", sort=True).agg(
        jumlah_wilayah=("cluster", "size"),
        **{
            f"rata_rata_{column}": (column, "mean")
            for column in features
        },
    )

    metrics = {
        "method": "AgglomerativeClustering",
        "linkage": "ward",
        "distance_metric": "euclidean",
        "scaling": "StandardScaler",
        "features": features,
        "selected_n_clusters": selected_k,
        "silhouette_score": float(silhouette_score(scaled, labels)),
        "candidate_silhouette_scores": candidate_scores,
        "n_samples": n_samples,
    }

    return {
        "assignments": assignments,
        "profiles": profiles,
        "metrics": metrics,
        "scaled_features": scaled,
        "linkage_matrix": linkage(scaled, method="ward", metric="euclidean"),
        "feature_values": values,
        "cluster_labels": labels + 1,
        "label_column": label_column,
    }


def _save_outputs(results: dict[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "figures").mkdir(exist_ok=True)
    results["assignments"].to_csv(
        output_dir / "assignments.csv", index=False, encoding="utf-8-sig"
    )
    results["profiles"].to_csv(
        output_dir / "cluster_profiles.csv", encoding="utf-8-sig"
    )
    (output_dir / "metrics.json").write_text(
        json.dumps(results["metrics"], indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )

    fig, ax = plt.subplots(figsize=(13, 7))
    dendrogram(
        results["linkage_matrix"],
        labels=results["assignments"][results["label_column"]]
        .astype(str)
        .to_list(),
        leaf_rotation=90,
        leaf_font_size=7,
        ax=ax,
    )
    ax.set_title("Dendrogram Hierarchical Clustering (Ward)")
    ax.set_xlabel("Wilayah")
    ax.set_ylabel("Jarak")
    fig.tight_layout()
    fig.savefig(output_dir / "figures" / "dendrogram.png", dpi=180)
    plt.close(fig)

    scaled = results["scaled_features"]
    if scaled.shape[1] >= 2:
        coordinates = PCA(n_components=2).fit_transform(scaled)
        x_label, y_label = "Komponen Utama 1", "Komponen Utama 2"
    else:
        coordinates = np.column_stack((scaled[:, 0], np.zeros(len(scaled))))
        x_label, y_label = results["metrics"]["features"][0], "Sumbu bantu"

    fig, ax = plt.subplots(figsize=(8, 6))
    scatter = ax.scatter(
        coordinates[:, 0],
        coordinates[:, 1],
        c=results["cluster_labels"],
        cmap="tab10",
        s=55,
        edgecolors="black",
        linewidths=0.3,
    )
    for index, name in enumerate(
        results["assignments"][results["label_column"]].astype(str)
    ):
        ax.annotate(name, (coordinates[index, 0], coordinates[index, 1]), fontsize=6)
    ax.set_title("Visualisasi Cluster (proyeksi 2D)")
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.legend(
        *scatter.legend_elements(),
        title="Cluster",
        loc="best",
        fontsize=8,
    )
    fig.tight_layout()
    fig.savefig(output_dir / "figures" / "cluster_projection.png", dpi=180)
    plt.close(fig)

    sizes = results["assignments"]["cluster"].value_counts().sort_index()
    score = results["metrics"]["silhouette_score"]
    summary = [
        "# Hasil Hierarchical Clustering",
        "",
        f"- Metode: Agglomerative Clustering, Ward linkage.",
        f"- Jumlah data: {results['metrics']['n_samples']}.",
        f"- Fitur: {', '.join(results['metrics']['features'])}.",
        f"- Jumlah cluster terpilih: {results['metrics']['selected_n_clusters']}.",
        f"- Silhouette score: {score:.4f}.",
        "- Ukuran cluster: "
        + "; ".join(f"Cluster {cluster}: {size}" for cluster, size in sizes.items())
        + ".",
        "",
        "## Interpretasi",
        "",
        "Lengkapi setelah memeriksa `cluster_profiles.csv`: jelaskan fitur yang "
        "membedakan tiap cluster dengan merujuk pada nilai rata-rata asli. "
        "Hindari klaim sebab-akibat.",
        "",
        "## Batasan",
        "",
        "Jelaskan keterbatasan dataset, pemilihan jumlah cluster, dan informasi "
        "yang hilang akibat standardisasi/proyeksi visual.",
    ]
    (output_dir / "hasil.md").write_text("\n".join(summary) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Hierarchical clustering Ward untuk dataset provinsi Indonesia."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--label-column", default="provinsi")
    parser.add_argument(
        "--features",
        help="Nama fitur numerik dipisahkan koma. Default: semua kolom numerik selain label.",
    )
    parser.add_argument("--max-clusters", type=int, default=6)
    parser.add_argument(
        "--n-clusters",
        type=int,
        help="Paksa jumlah cluster; jika kosong, pilih silhouette terbaik dari k=2..max-clusters.",
    )
    args = parser.parse_args()

    if not args.input.is_file():
        parser.error(
            f"File dataset tidak ditemukan: {args.input}. "
            "Minta dataset bersama di data/processed/indonesia_cluster.csv."
        )

    feature_columns = (
        [column.strip() for column in args.features.split(",") if column.strip()]
        if args.features
        else None
    )
    try:
        frame = pd.read_csv(args.input)
        results = analyze(
            frame,
            label_column=args.label_column,
            feature_columns=feature_columns,
            max_clusters=args.max_clusters,
            n_clusters=args.n_clusters,
        )
    except (OSError, pd.errors.ParserError, ValueError) as error:
        parser.error(str(error))

    _save_outputs(results, args.output_dir)
    print(f"Analisis selesai. Hasil tersimpan di: {args.output_dir}")
    print(
        f"k={results['metrics']['selected_n_clusters']}; "
        f"silhouette={results['metrics']['silhouette_score']:.4f}"
    )


if __name__ == "__main__":
    main()
