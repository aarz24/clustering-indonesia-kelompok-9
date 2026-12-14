"""Bentuk matriks fitur provinsi dari ekstrak Lampiran 1 BPS tahun 2024."""

import csv
import re
from pathlib import Path


DATA = Path(__file__).resolve().parent
INPUT = DATA / "raw" / "bps_ipm_2024.csv"
OUTPUT = DATA / "processed" / "indonesia_cluster.csv"
KOLOM = ["provinsi", "uhh_tahun", "hls_tahun", "rls_tahun", "pengeluaran_ribu_rp"]
NAMA_BAKU = {
    "Kep. Bangka Belitung": "Kepulauan Bangka Belitung",
    "Dki Jakarta": "DKI Jakarta",
    "D I Yogyakarta": "DI Yogyakarta",
}


def main():
    hasil = []
    nama_provinsi = set()
    jumlah_nasional = 0
    with INPUT.open(encoding="utf-8-sig", newline="") as sumber:
        for row in csv.DictReader(sumber, delimiter=";"):
            nama = row["provinsi"].strip()
            if nama == "Indonesia":
                jumlah_nasional += 1
                continue
            nama = NAMA_BAKU.get(nama, nama)
            if not nama or nama in nama_provinsi:
                raise ValueError(f"Nama provinsi kosong atau duplikat: {nama!r}")
            nama_provinsi.add(nama)

            # Sumber menggunakan koma desimal untuk ketiga indikator dalam tahun.
            tahun = []
            for fitur in ("uhh", "hls", "rls"):
                nilai = row[fitur].strip()
                if not re.fullmatch(r"\d+,\d{2}", nilai):
                    raise ValueError(f"{nama}: periksa {fitur}={nilai!r} di sumber BPS")
                tahun.append(nilai.replace(",", "."))
            # Titik pada kolom ini memisahkan ribuan, misalnya 10.811 → 10811.
            pengeluaran = row["pengeluaran"].strip()
            if not re.fullmatch(r"\d{1,3}(?:\.\d{3})*", pengeluaran):
                raise ValueError(f"{nama}: periksa pengeluaran={pengeluaran!r} di sumber BPS")
            hasil.append([nama, *tahun, int(pengeluaran.replace(".", ""))])

    if len(hasil) != 38 or jumlah_nasional != 1:
        raise ValueError("Lampiran 1 tahun 2024 harus memuat 38 provinsi dan satu baris Indonesia")

    OUTPUT.parent.mkdir(exist_ok=True)
    with OUTPUT.open("w", encoding="utf-8", newline="") as tujuan:
        writer = csv.writer(tujuan, lineterminator="\n")
        writer.writerow(KOLOM)
        writer.writerows(hasil)
    print(f"{len(hasil)} provinsi dan {len(KOLOM) - 1} fitur ditulis ke {OUTPUT.name}")


if __name__ == "__main__":
    main()
