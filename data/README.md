# Dataset bersama · Pembangunan manusia di 38 provinsi Indonesia, 2024

[Unduh CSV untuk clustering](processed/indonesia_cluster.csv) · [Baca hasil EDA dan grafik](eda/ringkasan.md)

Dataset ini dapat dipakai untuk menjawab pertanyaan “Provinsi mana yang memiliki profil kesehatan, pendidikan, dan daya beli yang serupa pada 2024?” Satu observasi mewakili satu provinsi. Setiap provinsi memiliki bobot yang sama, berapa pun jumlah penduduknya.

## Sumber

Badan Pusat Statistik, *Indeks Pembangunan Manusia Provinsi Papua Pegunungan 2024*, terbit 22 Mei 2025, Lampiran 1 “Indeks Pembangunan Manusia (IPM) Menurut Provinsi, 2024”. Lampiran ini mencakup seluruh Indonesia. [Halaman publikasi BPS](https://papua.bps.go.id/id/publication/2025/05/22/8c72914f609e3aba1fd1cbfe/indeks-pembangunan-manusia-provinsi-papua-pegunungan--2024.html).

[Ekstrak tabel sumber](raw/bps_ipm_2024.csv) memuat 38 provinsi dan satu agregat Indonesia dengan notasi angka asli serta nama kolom yang dipersingkat. Tahun data **2024**, tanggal akses **14 Desember 2026**. Keempat angka setiap provinsi juga dicocokkan dengan Tabel 2 dalam [Berita Resmi Statistik IPM 2024](https://www.bps.go.id/id/pressrelease/2024/11/15/2296/indonesias-human-development-index--hdi--in-2024-reached-75-02--an-increase-of-0-63-points-or-0-85-percent-compared-to-the-previous-year-which-was-74-39-.html).

## Kolom dan urutan fitur

| Kolom CSV | Peran | Definisi dan satuan |
| --- | --- | --- |
| `provinsi` | Label | Nama wilayah sesuai cakupan provinsi tahun 2024. |
| `uhh_tahun` | Fitur 1 | Umur harapan hidup saat lahir (tahun), seri berbasis Long Form SP2020. |
| `hls_tahun` | Fitur 2 | Lama sekolah yang diharapkan akan dijalani anak usia 7 tahun (tahun). |
| `rls_tahun` | Fitur 3 | Rata-rata tahun pendidikan formal yang telah dijalani penduduk usia 25 tahun ke atas. |
| `pengeluaran_ribu_rp` | Fitur 4 | Pengeluaran riil per kapita per tahun yang disesuaikan dengan daya beli, dalam **ribu rupiah**. Misalnya, nilai Aceh 10811 berarti Rp10.811.000 per orang per tahun. |

Gunakan empat fitur di atas dalam urutan tabel, dengan `provinsi` sebagai label hasil. CSV bersih menyimpan satuan asli. Tiap metode menjalankan `StandardScaler().fit_transform(X)` pada seluruh matriks 38 × 4 yang sama sebelum clustering. IPM merupakan indeks gabungan dari indikator tersebut. Menambahkannya sebagai fitur akan menghitung informasi yang sama lagi. Pertumbuhan IPM mengukur perubahan antartahun sehingga juga disisihkan.

## Preprocessing dan pemeriksaan

1. Baca ekstrak bertanda pisah titik koma. Keluarkan baris `Indonesia` karena merupakan agregat nasional. Semua 38 provinsi dipertahankan sesuai urutan BPS.
2. Seragamkan tiga label: `Kep. Bangka Belitung` → `Kepulauan Bangka Belitung`, `Dki Jakarta` → `DKI Jakarta`, dan `D I Yogyakarta` → `DI Yogyakarta`.
3. Ubah koma desimal menjadi titik pada UHH, HLS, dan RLS. Hilangkan titik pemisah ribuan pada pengeluaran dengan mempertahankan satuannya.
4. Validasi jumlah baris, keunikan label, dan format setiap angka sebelum menulis CSV. Semua 152 nilai fitur terisi. Tidak ada imputasi. Jika ada nilai hilang atau format angka menyimpang, skrip berhenti agar nilai dapat diperiksa pada tabel BPS.

## Reproduksi

Dari direktori utama repo, jalankan:

```bash
python -m pip install -r requirements.txt
python data/preprocess.py
python data/eda.py
```

Perintah kedua membuat ulang `data/processed/indonesia_cluster.csv` dari ekstrak yang disertakan. Perintah ketiga membaca CSV bersih untuk menghasilkan statistik deskriptif dan grafik di `data/eda/`. Pemrosesan data setelah instalasi dapat dijalankan tanpa akses internet.
