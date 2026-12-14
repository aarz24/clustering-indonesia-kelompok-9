"""Buat ringkasan dan grafik EDA dari CSV bersama. Jalankan: python data/eda.py"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import MaxNLocator


DATA = Path(__file__).resolve().parent
FEATURES = {
    "uhh_tahun": ("Umur harapan hidup saat lahir", "tahun"),
    "hls_tahun": ("Harapan lama sekolah", "tahun"),
    "rls_tahun": ("Rata-rata lama sekolah", "tahun"),
    "pengeluaran_ribu_rp": ("Pengeluaran per kapita disesuaikan", "ribu rupiah per orang per tahun"),
}


def angka(value: float) -> str:
    return f"{value:,.2f}".translate(str.maketrans(",.", ".,"))


def sebaran(frame: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    fig.suptitle(f"Sebaran empat indikator pada {len(frame)} provinsi", fontsize=16)
    for ax, (column, (label, unit)) in zip(axes.flat, FEATURES.items()):
        values = frame[column]
        ax.hist(values, bins="sturges", color="#387e82", edgecolor="white")
        ax.axvline(values.median(), color="#923d28", linestyle="--", label="Median")
        ax.set(title=label, xlabel=unit.capitalize(), ylabel="Jumlah provinsi")
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=9)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    frame = pd.read_csv(DATA / "processed" / "indonesia_cluster.csv")
    if list(frame.columns) != ["provinsi", *FEATURES]:
        raise ValueError("Nama atau urutan kolom CSV berbeda dari daftar fitur bersama.")
    if frame.empty or frame.isna().any().any() or frame["provinsi"].duplicated().any():
        raise ValueError("Periksa baris kosong, nilai hilang, atau duplikat provinsi.")

    output = DATA / "eda"
    output.mkdir(exist_ok=True)
    sebaran(frame, output / "sebaran_indikator.png")
    summary = [
        "# Eksplorasi indikator pembangunan manusia per provinsi",
        "",
        f"Dataset bersih memuat {len(frame)} baris dan {len(frame.columns)} kolom. "
        "Tiap baris mewakili satu provinsi. Kolom `provinsi` menjadi label "
        "dan empat kolom lainnya menjadi fitur. Tahun pengamatan, definisi "
        "dan sumber tercantum di [dokumentasi data](../README.md).",
        "",
        "## Kelengkapan data",
        "",
        "| Kolom | Nilai hilang |",
        "| --- | ---: |",
        *[f"| `{col}` | {count} |" for col, count in frame.isna().sum().items()],
        "",
        "## Statistik antarprovinsi",
        "",
        "Tiap provinsi memiliki bobot yang sama. Simpangan baku (SD) menggunakan "
        "penyebut n−1. Q1 dan Q3 merupakan persentil ke-25 dan ke-75.",
        "",
        "| Indikator (satuan) | Minimum | Q1 | Median | Rata-rata | Q3 | Maksimum | SD |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for col, (label, unit) in FEATURES.items():
        values = frame[col]
        stats = (values.min(), values.quantile(0.25), values.median(), values.mean(),
                 values.quantile(0.75), values.max(), values.std())
        summary.append(f"| {label} ({unit}) | " + " | ".join(map(angka, stats)) + " |")

    summary += [
        "",
        "![Histogram jumlah provinsi untuk tiap indikator](sebaran_indikator.png)",
        "",
        "## Temuan",
        "",
    ]
    for col in ("uhh_tahun", "pengeluaran_ribu_rp"):
        label, unit = FEATURES[col]
        values = frame[col]
        low = ", ".join(frame.loc[values == values.min(), "provinsi"])
        high = ", ".join(frame.loc[values == values.max(), "provinsi"])
        summary.append(
            f"- {label} berkisar dari {angka(values.min())} {unit} ({low}) "
            f"sampai {angka(values.max())} {unit} ({high}). "
            f"Selisih kedua ujung sebaran mencapai {angka(values.max() - values.min())} {unit}."
        )
    summary += [
        "",
        "Statistik ini menggambarkan perbedaan antarprovinsi pada satu tahun. "
        "Rata-rata provinsi dapat menyembunyikan perbedaan antarkabupaten "
        "atau antarkelompok penduduk. Satuan pengeluaran berbeda dari ketiga "
        "indikator berbasis tahun, sehingga kelompok menggunakan StandardScaler "
        "sebelum menghitung jarak dalam clustering.",
    ]
    (output / "ringkasan.md").write_text("\n".join(summary) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
