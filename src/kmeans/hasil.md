# Hasil K-Means Clustering — Muhammad Hamdani Adz Dzikra

## 1. Metode dan Urutan Preprocessing

Clustering dilakukan menggunakan algoritma **K-Means** (`scikit-learn`) pada dataset bersama [`data/processed/indonesia_cluster.csv`](../../data/processed/indonesia_cluster.csv) yang memuat 38 provinsi di Indonesia tahun 2024.

Urutan preprocessing yang diterapkan secara konsisten sebelum clustering:
1. **Seleksi kolom:** Menggunakan hanya 4 fitur numerik yang disepakati pada [`data/README.md`](../../data/README.md), yaitu `uhh_tahun`, `hls_tahun`, `rls_tahun`, dan `pengeluaran_ribu_rp`. Kolom `provinsi` hanya disimpan sebagai label wilayah dan tidak dimasukkan ke matriks fitur.
2. **Validasi data:** Memastikan seluruh 38 × 4 nilai fitur bertipe numerik dan tidak mengandung nilai kosong (`NaN`) atau tak hingga.
3. **Standardisasi:** Menerapkan `StandardScaler().fit_transform(X)` pada seluruh matriks fitur 38 × 4 agar keempat indikator berada pada skala yang setara (rata-rata 0, simpangan baku 1).

## 2. Parameter Model

- **Algoritma:** `sklearn.cluster.KMeans`
- **Rentang evaluasi `k`:** 2 sampai 6
- **Jumlah cluster terpilih (`k`):** `4`
- **`random_state`:** `42` (menjamin hasil dapat direproduksi)
- **`n_init`:** `20` (inisialisasi centroid diulang 20 kali dan diambil inertia terkecil)
- **Scaler:** `StandardScaler`

## 3. Evaluasi Pemilihan `k` dan Metrik

| `k` | Inertia (Within-Cluster SSE) | Silhouette Score |
| --- | ---: | ---: |
| 2 | 89.4577 | 0.6577 |
| 3 | 55.9378 | 0.3681 |
| **4** | **36.5340** | **0.3818** |
| 5 | 29.9971 | 0.3236 |
| 6 | 24.8960 | 0.3283 |

**Alasan pemilihan `k = 4`:**
- Pada kurva **Elbow (Inertia)**, penurunan inertia terbesar terjadi dari `k = 2` ke `k = 3` (turun 33.52) dan `k = 3` ke `k = 4` (turun 19.40), lalu melandai mulai `k = 4` ke `k = 5` (hanya turun 6.54) dan `k = 5` ke `k = 6` (turun 5.10). Titik siku (*elbow*) terlihat jelas pada `k = 4`.
- Pada **Silhouette Score**, nilai tertinggi secara matematis berada di `k = 2` (`0.6577`), namun pembagian `k = 2` hanya memisahkan 2 provinsi ekstrem bawah (Papua Tengah dan Papua Pegunungan) dari 36 provinsi lainnya sehingga kurang informatif untuk pemetaan profil wilayah. Di antara `k >= 3`, `k = 4` memiliki silhouette score tertinggi (`0.3818`) dan menghasilkan 4 kelompok yang terinterpretasi dengan baik.

## 4. Ringkasan Ukuran dan Profil Cluster (Nilai Fitur Asli)

Label cluster diurutkan berdasarkan rata-rata `pengeluaran_ribu_rp` dari terendah (`Cluster 0`) ke tertinggi (`Cluster 3`). Output lengkap tersimpan di [`cluster_summary.csv`](cluster_summary.csv) dan [`clusters.csv`](clusters.csv).

| Cluster | Jumlah Provinsi | Persentase | Rata-rata UHH (tahun) | Rata-rata HLS (tahun) | Rata-rata RLS (tahun) | Rata-rata Pengeluaran (ribu Rp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Cluster 0** | 2 | 5.26% | 67.78 (67.39–68.18) | 9.80 (9.63–9.97) | 5.17 (4.21–6.12) | 6,758.00 (5,707–7,809) |
| **Cluster 1** | 12 | 31.58% | 70.64 (68.46–72.25) | 13.47 (12.67–14.09) | 8.74 (7.86–10.26) | 10,030.33 (8,534–11,606) |
| **Cluster 2** | 19 | 50.00% | 74.18 (73.20–75.16) | 13.19 (12.49–14.39) | 8.91 (7.78–9.93) | 11,948.16 (10,197–13,667) |
| **Cluster 3** | 5 | 13.16% | 75.30 (74.94–75.99) | 14.03 (13.27–15.70) | 10.29 (9.54–11.49) | 15,920.00 (13,793–19,953) |

### Daftar Wilayah dan Label Cluster

| Provinsi | UHH (tahun) | HLS (tahun) | RLS (tahun) | Pengeluaran (ribu Rp) | Cluster |
| --- | ---: | ---: | ---: | ---: | ---: |
| Papua Tengah | 68.18 | 9.63 | 6.12 | 7,809 | 0 |
| Papua Pegunungan | 67.39 | 9.97 | 4.21 | 5,707 | 0 |
| Nusa Tenggara Barat | 72.25 | 13.98 | 7.87 | 11,606 | 1 |
| Nusa Tenggara Timur | 71.83 | 13.23 | 8.02 | 8,534 | 1 |
| Sulawesi Tengah | 70.84 | 13.34 | 9.04 | 10,536 | 1 |
| Sulawesi Tenggara | 71.88 | 13.71 | 9.42 | 10,606 | 1 |
| Gorontalo | 70.73 | 13.17 | 8.29 | 11,539 | 1 |
| Sulawesi Barat | 71.03 | 12.89 | 8.15 | 10,208 | 1 |
| Maluku | 70.68 | 14.09 | 10.26 | 9,684 | 1 |
| Maluku Utara | 71.05 | 13.75 | 9.37 | 9,320 | 1 |
| Papua Barat | 68.47 | 13.17 | 7.86 | 8,805 | 1 |
| Papua Barat Daya | 70.02 | 13.88 | 8.39 | 8,733 | 1 |
| Papua | 70.47 | 13.72 | 9.82 | 11,037 | 1 |
| Papua Selatan | 68.46 | 12.67 | 8.38 | 9,756 | 1 |
| Aceh | 73.20 | 14.39 | 9.64 | 10,811 | 2 |
| Sumatera Utara | 73.90 | 13.49 | 9.93 | 11,460 | 2 |
| Sumatera Barat | 74.37 | 14.30 | 9.44 | 11,718 | 2 |
| Riau | 74.41 | 13.42 | 9.43 | 11,857 | 2 |
| Jambi | 74.06 | 13.14 | 8.90 | 11,621 | 2 |
| Sumatera Selatan | 74.26 | 12.64 | 8.57 | 12,015 | 2 |
| Bengkulu | 73.31 | 13.75 | 9.04 | 11,733 | 2 |
| Lampung | 74.39 | 12.78 | 8.36 | 11,258 | 2 |
| Kepulauan Bangka Belitung | 74.12 | 12.49 | 8.33 | 13,667 | 2 |
| Jawa Barat | 75.16 | 12.80 | 8.87 | 12,157 | 2 |
| Jawa Tengah | 74.91 | 12.86 | 8.02 | 12,276 | 2 |
| Jawa Timur | 75.07 | 13.43 | 8.28 | 12,852 | 2 |
| Banten | 74.97 | 13.10 | 9.23 | 13,097 | 2 |
| Kalimantan Barat | 73.94 | 12.68 | 7.78 | 10,321 | 2 |
| Kalimantan Tengah | 73.73 | 12.77 | 8.81 | 12,303 | 2 |
| Kalimantan Selatan | 74.18 | 12.87 | 8.62 | 13,399 | 2 |
| Kalimantan Utara | 73.57 | 13.21 | 9.35 | 10,197 | 2 |
| Sulawesi Utara | 74.08 | 12.97 | 9.84 | 11,998 | 2 |
| Sulawesi Selatan | 73.83 | 13.55 | 8.86 | 12,275 | 2 |
| Kepulauan Riau | 75.12 | 13.27 | 10.50 | 15,573 | 3 |
| DKI Jakarta | 75.99 | 13.51 | 11.49 | 19,953 | 3 |
| DI Yogyakarta | 75.36 | 15.70 | 9.92 | 15,361 | 3 |
| Bali | 75.10 | 13.62 | 9.54 | 14,920 | 3 |
| Kalimantan Timur | 74.94 | 14.03 | 10.02 | 13,793 | 3 |

## 5. Visualisasi

- Evaluasi Elbow & Silhouette: [`figures/elbow_silhouette.png`](figures/elbow_silhouette.png)
- Proyeksi PCA 2D (PC1 = 71.32% varians, PC2 = 18.47% varians): [`figures/pca_clusters.png`](figures/pca_clusters.png)
- Profil rata-rata fitur asli tiap cluster: [`figures/cluster_profiles.png`](figures/cluster_profiles.png)

## 6. Interpretasi Profil Cluster

Interpretasi berikut bersifat deskriptif berdasarkan nilai keempat indikator tahun 2024 (bukan hubungan sebab-akibat):

- **Cluster 0 (2 provinsi: Papua Tengah, Papua Pegunungan):** Kelompok dengan nilai rata-rata terendah di seluruh indikator: UHH 67.78 tahun, HLS 9.80 tahun, RLS 5.17 tahun, dan pengeluaran Rp6.758 ribu/orang/tahun.
- **Cluster 1 (12 provinsi, mayoritas kawasan timur seperti NTB, NTT, sebagian Sulawesi, Maluku, dan sebagian Papua):** Memiliki UHH menengah-bawah (rata-rata 70.64 tahun) dan pengeluaran rata-rata Rp10.030 ribu/orang/tahun, namun rata-rata HLS (13.47 tahun) dan RLS (8.74 tahun) berada pada tingkat menengah dan sebanding dengan Cluster 2.
- **Cluster 2 (19 provinsi — kelompok terbesar, mencakup sebagian besar Sumatera, Jawa selain DKI/DIY, sebagian Kalimantan, serta Sulut & Sulsel):** Memiliki UHH relatif tinggi (rata-rata 74.18 tahun) dan pengeluaran menengah-tinggi (rata-rata Rp11.948 ribu/orang/tahun), dengan HLS rata-rata 13.19 tahun dan RLS 8.91 tahun.
- **Cluster 3 (5 provinsi: DKI Jakarta, DI Yogyakarta, Kepulauan Riau, Bali, Kalimantan Timur):** Kelompok dengan capaian tertinggi secara keseluruhan: UHH rata-rata 75.30 tahun, HLS 14.03 tahun, RLS 10.29 tahun, dan pengeluaran rata-rata Rp15.920 ribu/orang/tahun.

## 7. Batasan

1. **Jumlah observasi kecil (`n = 38`):** Setiap provinsi memiliki bobot yang sama tanpa memperhitungkan jumlah penduduk, sehingga batas cluster sensitif terhadap posisi beberapa provinsi ekstrem (seperti Papua Pegunungan, Papua Tengah, atau DKI Jakarta).
2. **Asumsi K-Means:** K-Means mengasumsikan cluster berbentuk bulat (*spherical*) dengan ukuran/varians yang relatif seimbang di ruang terstandardisasi dan sensitif terhadap outlier karena menggunakan rata-rata sebagai centroid.
3. **Bukan klaim kausalitas:** Pengelompokan ini hanya menggambarkan kemiripan profil indikator pembangunan manusia pada tahun 2024 dan tidak menjelaskan hubungan sebab-akibat antarindikator.

## 8. Perintah Menjalankan dari Root Repository

```bash
python src/kmeans/run.py
```

Seluruh output (`clusters.csv`, `cluster_summary.csv`, `k_comparison.csv`, `metrics.json`, dan gambar di `figures/`) akan dihasilkan otomatis ke dalam folder `src/kmeans/`.
