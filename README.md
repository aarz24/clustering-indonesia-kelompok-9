# Clustering Indonesia - Kelompok 9

Repository kerja untuk tugas clustering pada data nyata Indonesia.

## Status

- Implementasi Naufal untuk Hierarchical (Agglomerative) Clustering tersedia di `src/hierarchical/run.py`.
- Dataset bersama belum ditambahkan. Minta Faishal mengunggah CSV hasil preprocessing ke `data/processed/indonesia_cluster.csv` beserta sumber dan daftar fiturnya di `data/README.md`.
- Hasil yang dibuat dengan data uji sintetis hanya untuk memvalidasi program, bukan hasil tugas dan tidak disimpan sebagai dataset proyek.

## Menyiapkan lingkungan

Gunakan Python 3.10 atau lebih baru.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Menjalankan Hierarchical Clustering

Sesudah dataset bersama tersedia:

```powershell
python src\hierarchical\run.py
```

Secara default program membaca `data/processed/indonesia_cluster.csv`, memakai kolom `provinsi` sebagai label, dan memilih fitur numerik lainnya. Untuk menyesuaikan nama kolom/fitur:

```powershell
python src\hierarchical_clustering.py --input data\processed\indonesia_cluster.csv --label-column Provinsi --features kemiskinan,pengangguran,ipm
```

Program menggunakan StandardScaler dan Ward linkage. Jumlah cluster dipilih dari kandidat k=2 sampai k=6 (dibatasi jumlah baris) dengan silhouette score tertinggi. Untuk menguji jumlah tertentu:

```powershell
python src\hierarchical_clustering.py --n-clusters 3
```

Hasil tersimpan di `src/hierarchical/`: assignment tiap wilayah, profil cluster, metrik, `figures/dendrogram.png`, `figures/cluster_projection.png`, dan `hasil.md`. Lengkapi interpretasi manusia di ringkasan tersebut sebelum memasukkannya ke laporan.

## Uji

```powershell
python -m unittest discover -s tests -v
```

## Struktur kontribusi

- `data/`: data sumber dan dataset bersama.
- `src/hierarchical/run.py`: implementasi tugas Naufal.
- `src/hierarchical/`: output analisis yang dapat direproduksi.
- Anggota lain menaruh pekerjaan di folder masing-masing dan mengirim Pull Request ke `main`.

Pastikan sumber data dan tahun dicatat. Jangan memasukkan nama/kode wilayah sebagai fitur, jangan mengarang nilai, dan jangan mengunggah kredensial.
