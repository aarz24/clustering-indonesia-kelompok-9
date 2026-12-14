# Eksplorasi indikator pembangunan manusia per provinsi

Dataset bersih memuat 38 baris dan 5 kolom. Tiap baris mewakili satu provinsi. Kolom `provinsi` menjadi label dan empat kolom lainnya menjadi fitur. Tahun pengamatan, definisi dan sumber tercantum di [dokumentasi data](../README.md).

## Kelengkapan data

| Kolom | Nilai hilang |
| --- | ---: |
| `provinsi` | 0 |
| `uhh_tahun` | 0 |
| `hls_tahun` | 0 |
| `rls_tahun` | 0 |
| `pengeluaran_ribu_rp` | 0 |

## Statistik antarprovinsi

Tiap provinsi memiliki bobot yang sama. Simpangan baku (SD) menggunakan penyebut n−1. Q1 dan Q3 merupakan persentil ke-25 dan ke-75.

| Indikator (satuan) | Minimum | Q1 | Median | Rata-rata | Q3 | Maksimum | SD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Umur harapan hidup saat lahir (tahun) | 67,39 | 71,03 | 73,87 | 72,87 | 74,41 | 75,99 | 2,30 |
| Harapan lama sekolah (tahun) | 9,63 | 12,86 | 13,25 | 13,21 | 13,72 | 15,70 | 1,02 |
| Rata-rata lama sekolah (tahun) | 4,21 | 8,30 | 8,88 | 8,84 | 9,51 | 11,49 | 1,23 |
| Pengeluaran per kapita disesuaikan (ribu rupiah per orang per tahun) | 5.707,00 | 10.236,25 | 11.613,50 | 11.591,97 | 12.296,25 | 19.953,00 | 2.463,45 |

![Histogram jumlah provinsi untuk tiap indikator](sebaran_indikator.png)

## Temuan

- Umur harapan hidup saat lahir berkisar dari 67,39 tahun (Papua Pegunungan) sampai 75,99 tahun (DKI Jakarta). Selisih kedua ujung sebaran mencapai 8,60 tahun.
- Pengeluaran per kapita disesuaikan berkisar dari 5.707,00 ribu rupiah per orang per tahun (Papua Pegunungan) sampai 19.953,00 ribu rupiah per orang per tahun (DKI Jakarta). Selisih kedua ujung sebaran mencapai 14.246,00 ribu rupiah per orang per tahun.

Statistik ini menggambarkan perbedaan antarprovinsi pada satu tahun. Rata-rata provinsi dapat menyembunyikan perbedaan antarkabupaten atau antarkelompok penduduk. Satuan pengeluaran berbeda dari ketiga indikator berbasis tahun, sehingga kelompok menggunakan StandardScaler sebelum menghitung jarak dalam clustering.
