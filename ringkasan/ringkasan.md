---
# Build dari root proyek: pandoc ringkasan/ringkasan.md -o ringkasan/ringkasan.pdf --pdf-engine=xelatex
documentclass: article
fontsize: 11pt
geometry: a4paper, margin=2.2cm
linestretch: 1.1
mainfont: texgyrepagella
mainfontoptions: [Extension=.otf, UprightFont=*-regular, BoldFont=*-bold, ItalicFont=*-italic, BoldItalicFont=*-bolditalic]
sansfont: texgyreheros
sansfontoptions: [Extension=.otf, UprightFont=*-regular, BoldFont=*-bold, ItalicFont=*-italic, BoldItalicFont=*-bolditalic]
mathfont: texgyrepagella-math.otf
monofont: JetBrains Mono
monofontoptions: [Scale=0.82]
title-meta: Ringkasan Hasil Pelatihan dan Modifikasi
author-meta: Kelompok 13, TI 2024C
header-includes: |
  ```{=latex}
  \usepackage{float}
  \makeatletter\def\fps@figure{H}\makeatother
  \usepackage{caption}
  \captionsetup{font=small,labelfont=bf,labelsep=period}
  \renewcommand{\figurename}{Gambar}
  \renewcommand{\tablename}{Tabel}
  \usepackage{etoolbox}
  \AtBeginEnvironment{longtable}{\small}
  \usepackage{titlesec}
  \titleformat*{\section}{\large\bfseries\sffamily}
  \titleformat*{\subsection}{\normalsize\bfseries\sffamily}
  \titlespacing*{\section}{0pt}{1.2em}{0.5em}
  \usepackage{fancyhdr}
  \pagestyle{fancy}\fancyhf{}
  \fancyhead[L]{\small\sffamily Ringkasan Hasil UAS Machine Learning}
  \fancyhead[R]{\small\sffamily Kelompok 13}
  \fancyfoot[C]{\small\thepage}
  \setlength{\emergencystretch}{3em}
  ```
---

```{=latex}
\thispagestyle{plain}
{\sffamily\bfseries\LARGE Ringkasan Hasil Pelatihan dan Modifikasi\par}
\vspace{0.3em}
{\large Model Generatif Terawasi dengan Label dari Model Difusi\par}
\vspace{0.5em}
{\small Kelompok 13, TI 2024C: Mohammad Ariffansyah (24051204099), Ananda Whisnu Nur Hidayat (24051204096), Josua Moreno Silitonga (24051204091). Desember 2026.\par}
\vspace{0.3em}\hrule\vspace{0.8em}
```

**Paper acuan:** Liu, Yang, Zhang, Bao, Cao & Zhang (2024). *Diffusion-Model-Assisted Supervised Learning of Generative Models for Density Estimation.* JMLMC 5(1):25--38. Penjelasan lengkap ada di laporan (`METODE.md`); dokumen ini hanya merangkum metode, hasil pelatihan, dan modifikasi.

# 1. Metode yang dipakai

Model difusi dipakai sebagai **pembuat label**, bukan sebagai generator. Generatornya MLP biasa yang dilatih dengan regresi MSE.

1. Ambil $M$ noise $y_m \sim \mathcal{N}(0, I)$.
2. Bawa setiap $y_m$ ke data $x_m$ dengan **ODE difusi** (probability flow ODE, Persamaan 13 paper), dari $t = 1$ ke $t = 0$.
3. **Skor dihitung tanpa pelatihan** (Persamaan 11--12): rata-rata berbobot arah menuju titik-titik data dalam satu batch referensi, dengan bobot softmax dari likelihood Gaussian. Tidak ada jaringan saraf untuk skor.
4. Latih MLP $F(y)$ dengan loss MSE pada pasangan $(y_m, x_m)$. Sampel baru cukup dibuat dengan satu *forward pass* $F(y)$.

| Komponen | Pengaturan |
|--------------------|--------------------------------------------------------------------------------|
| Implementasi | PyTorch, dari nol; CPU laptop (Ryzen 5 6600H), tanpa GPU |
| Jadwal difusi | $\alpha_t = 1 - 0{,}99t$, $\beta_t^2 = 0{,}01 + 0{,}99t$ (dari kode penulis) |
| Data 2D | 1.000 label, ODE Euler 100 langkah, MLP 4 × 100 (tanh), Adam lr 0,005, 5.000 epoch |
| Data UCI | 200.000 label, ODE Euler 500 langkah, batch referensi 1.000 titik, MLP 2 hidden layer (256--1400 neuron), Adam lr 0,002, mini-batch 1024, 100 epoch |
| Dataset | `gaussians`, `moons`, `spirals`, `checkerboard`; POWER (6-D), GAS (8-D), HEPMASS (21-D), MINIBOONE (43-D) |
| Metrik | Cross entropy (2D); KL marjinal per dimensi, simpangan baku, waktu komputasi (UCI) |

: Pengaturan replikasi.

# 2. Hasil pelatihan (replikasi paper)

| Dataset | CE data asli | CE label | CE generator | Waktu latih |
|---|---|---|---|---|
| gaussians | 2,83 | 2,87 | 2,87 | 13,8 s |
| moons | 2,85 | 2,88 | 2,87 | 10,9 s |
| spirals | 3,55 | 3,56 | 3,57 | 10,8 s |
| checkerboard | 4,08 | 4,10 | 4,09 | 13,5 s |

: Data 2D. Cross entropy generator hanya ≤ 0,04 di atas data asli; semua mode tertangkap.

![Data asli, label ODE, dan sampel generator pada data 2D.](presentasi/img/toys.png){width=62%}

| Dataset | KL label | KL generator | Std generator (target 1) | Pelabelan | Latih $F$ | 100k sampel |
|------------------|----------|------------|--------------|-----------|---------|-----------|
| POWER (6-D) | 0,0065 | 0,0157 | 0,98 | 338 s | 75 s | 0,11 s |
| GAS (8-D) | 0,0050 | 0,0061 | 0,97 | 357 s | 164 s | 0,26 s |
| HEPMASS (21-D) | 0,0019 | **0,1103** | **0,79** | 385 s | 493 s | 0,81 s |
| MINIBOONE (43-D) | 0,0028 | 0,0241 | 0,89 | 320 s | 772 s | 1,45 s |

: Data UCI (KL marjinal rata-rata semua dimensi, terhadap data latih).

- **Label hasil ODE akurat di semua dataset** (KL ≤ 0,02), bahkan sampai 43 dimensi.
- **POWER dan GAS mereproduksi paper** dengan baik.
- **HEPMASS dan MINIBOONE: sebaran generator menyusut** (simpangan baku 0,79 dan 0,89), sehingga KL HEPMASS jauh di atas paper.
- KL terhadap data uji hampir sama dengan terhadap data latih, jadi generator tidak menghafal data latih.
- Sampling 100.000 data hanya 0,1--1,5 detik di CPU, keunggulan utama metode ini dibanding model difusi biasa.

# 3. Apa yang dimodifikasi

## Penyesuaian implementasi terhadap paper

- Jadwal $\alpha_t, \beta_t^2$ digeser sedikit (dari kode penulis), karena rumus di teks paper membuat koefisien tak hingga di $t = 0$ dan $t = 1$.
- Bobot skor dihitung dengan **softmax** (identik secara matematis, tetapi tidak menghasilkan NaN di dekat $t = 0$) dan dengan satu perkalian matriks (memori $O(BN)$, bukan $O(BNd)$).
- Generator UCI dilatih dengan **mini-batch** Adam (jumlah langkah setara), karena full batch terlalu berat untuk CPU.
- Dataset "Diffeqml" diganti `checkerboard`; HEPMASS 21 dimensi (loader resmi), bukan 11 seperti teks paper.

## Temuan: kenapa sebaran generator menyusut

Setiap potongan 5.000 lintasan memakai batch referensi skor acak yang berbeda. Di dimensi tinggi, bobot skor hampir seluruhnya jatuh ke satu titik referensi terdekat, sehingga noise $y$ yang sama berakhir di $x$ yang berbeda tergantung batchnya. **41% variansi label HEPMASS dan 33% MINIBOONE hanya ditentukan oleh pilihan batch** (POWER 6%, GAS 4%). Regresi MSE lalu mempelajari rata-ratanya, sehingga simpangan baku generator ≈ $\sqrt{R^2}$ (HEPMASS: 0,79 vs 0,79).

## Dua modifikasi (`train.py --mod`)

Skor tanpa pelatihan, ODE, MLP, loss MSE, dan hyperparameter lain tetap sama dengan paper.

1. **Batch referensi skor bersama, hanya jika diperlukan.** Inkonsistensi label diukur dulu dari data latih; jika di atas 20% (HEPMASS 42%, MINIBOONE 31%), satu batch dipakai bersama untuk semua lintasan. POWER (6%) dan GAS (3%) tetap memakai batch acak, karena batch bersama justru memperburuk POWER.
2. **Solver ODE Heun 100 langkah** (orde 2) menggantikan Euler 500 langkah. Galatnya setara (0,35% vs 0,27% pada HEPMASS) dengan 200 evaluasi skor, bukan 500.

| Dataset | KL generator | Std generator | Waktu pelabelan |
|---|---|---|---|
| POWER (6-D) | 0,0157 → 0,0155 | 0,98 → 0,99 | 338 s → 119 s |
| GAS (8-D) | 0,0061 → 0,0059 | 0,97 → 0,97 | 357 s → 115 s |
| HEPMASS (21-D) | 0,1103 → **0,0429** (−61%) | 0,79 → **0,87** | 385 s → 119 s |
| MINIBOONE (43-D) | 0,0241 → 0,0216 (−10%) | 0,89 → 0,90 | 320 s → 113 s |

: Replikasi → modifikasi (200.000 label, 100 epoch).

![Replikasi paper (biru) vs modifikasi (oranye).](runs/compare.png){width=100%}

Hasilnya: **pelabelan 2,8--3,2× lebih cepat di semua dataset**, KL HEPMASS turun 61%, dan POWER/GAS tidak memburuk. MINIBOONE hanya membaik 10% karena batch 1.000 titik terlalu sedikit untuk 43 dimensi.

\newpage

# 4. Semua run pelatihan

| Run | Solver | Batch bersama | MLP | Epoch | Label | Latih | 100k sampel |
|-------------|-----------|---------------|------------|------|----------|----------|---------|
| `gaussians` | Euler 100 | – | 100 × 4 | 5000 | 0,6 s | 13,8 s | 0,08 s |
| `moons` | Euler 100 | – | 100 × 4 | 5000 | 0,1 s | 10,9 s | 0,09 s |
| `spirals` | Euler 100 | – | 100 × 4 | 5000 | 0,1 s | 10,8 s | 0,08 s |
| `checkerboard` | Euler 100 | – | 100 × 4 | 5000 | 0,1 s | 13,5 s | 0,10 s |
| `power` | Euler 500 | – | 256 × 2 | 100 | 338,2 s | 75,2 s | 0,11 s |
| `gas` | Euler 500 | – | 512 × 2 | 100 | 357,2 s | 164,4 s | 0,26 s |
| `hepmass` | Euler 500 | – | 1024 × 2 | 100 | 385,3 s | 492,5 s | 0,81 s |
| `miniboone` | Euler 500 | – | 1400 × 2 | 100 | 320,0 s | 771,5 s | 1,45 s |
| `power_mod` | Heun 100 | tidak (6%) | 256 × 2 | 100 | 118,9 s | 64,4 s | 0,13 s |
| `gas_mod` | Heun 100 | tidak (3%) | 512 × 2 | 100 | 114,6 s | 169,5 s | 0,26 s |
| `hepmass_mod` | Heun 100 | ya (42%) | 1024 × 2 | 100 | 119,2 s | 531,1 s | 0,92 s |
| `miniboone_mod` | Heun 100 | ya (31%) | 1400 × 2 | 100 | 112,7 s | 770,0 s | 1,43 s |

: Ringkasan 12 run (`runs/*/metrics.json`). Data 2D: 1.000 label; data UCI: 200.000 label.

# 5. Penerapan di aplikasi (singkat)

- **Data sintetis dari CSV** (Streamlit): pada California Housing selisih korelasi rata-rata 0,034 dan baris sintetis tidak lebih dekat ke data latih daripada data baru (0,62 vs 0,57). Pada data gagal jantung, model yang dilatih dengan data sintetis mencapai AUC 0,870 vs 0,917 dengan data asli; data sekecil ini belum boleh dianggap anonim.
- **Penyeimbangan kelas** (data gagal jantung 80/20, 10 pembagian): generator difusi menaikkan recall kelas minoritas sekitar 0,22. Dengan random forest F1-nya tertinggi (0,743 vs SMOTE 0,705); dengan logistic regression setara SMOTE. *Class weights* yang lebih sederhana memberi hasil sebanding. Menaikkan recall selalu disertai turunnya precision.

# 6. Kesimpulan

Replikasi berhasil: label difusi tanpa pelatihan akurat sampai 43 dimensi, dan hasil paper tereproduksi pada data 2D, POWER, dan GAS. Kami menemukan penyebab sebaran generator menyusut di dimensi tinggi (label tidak konsisten antar-batch referensi), lalu dua modifikasi (batch bersama adaptif dan solver Heun) menurunkan KL HEPMASS 61% dan mempercepat pelabelan sekitar 3× di semua dataset.
