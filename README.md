# 🍎 Fruit Classification Machine Learning Project

## 📌 Deskripsi Project
Project ini merupakan implementasi **Machine Learning untuk klasifikasi buah** menggunakan **dataset berbasis fitur hasil ekstraksi citra**. Dataset berisi berbagai fitur visual buah seperti **warna, tekstur (GLCM), bentuk, dan garis tepi**, yang kemudian digunakan untuk membangun dan membandingkan performa **7 algoritma machine learning**.

Project ini dikembangkan untuk memenuhi **Ujian Akhir Semester (UAS)** mata kuliah Pengolahan Data Tak Terstruktur, dengan fokus pada:
- Penerapan algoritma klasifikasi
- Evaluasi performa model
- Analisis perbandingan hasil antar algoritma

Dataset yang digunakan berbentuk **tabular (CSV)** sehingga seluruh algoritma yang diterapkan merupakan **machine learning klasik (non-deep learning)**.

---

## 🎯 Tujuan Project
1. Menguji performa beberapa algoritma machine learning pada dataset fitur buah.
2. Membandingkan nilai **Accuracy, Precision, Recall, dan F1-Score**.
3. Menentukan algoritma yang paling optimal untuk kasus klasifikasi buah berbasis fitur.
4. Membangun project machine learning yang terstruktur dan terdokumentasi dengan baik.

---

## 📂 Struktur Folder Project

```
UAS_Machine_Learning/
│
├── data/
│   └── hasil_semua_fitur_buah.csv
│
├── src/
│   ├── logistic_regression.py
│   ├── knn.py
│   ├── svm_linear.py
│   ├── svm_kernel.py
│   ├── naive_bayes.py
│   ├── decision_tree.py
│   └── random_forest.py
│   └── visualizer.py
|   └── data_counter.py
│
├── requirements.txt
└── README.md
```

**Penjelasan struktur:**
- `data/` : Menyimpan dataset mentah (CSV)
- `src/` : Berisi 7 script Python, masing-masing untuk satu algoritma machine learning, visualizer.py untuk visualisasi
- `requirements.txt` : Daftar library yang dibutuhkan
- `README.md` : Dokumentasi project

---

## 📊 Dataset
Dataset yang digunakan merupakan hasil ekstraksi fitur citra buah, dengan karakteristik:
- Bentuk data: **Tabular (CSV)**
- Target/label: `Kategori` (jenis buah)
- Fitur:
  - Warna (RGB/HSV)
  - Tekstur (GLCM)
  - Bentuk (area, perimeter, circularity)
  - Edge dan fitur statistik lainnya

Dataset telah melalui proses **preprocessing**, meliputi:
- Penghapusan kolom tidak relevan (nama file, warna teks)
- Penghapusan duplikasi data
- Encoding label kategori
- Normalisasi fitur menggunakan StandardScaler

---

## ⚙️ Algoritma Machine Learning yang Digunakan

Project ini mengimplementasikan **7 algoritma machine learning**, masing-masing berada pada file terpisah.

### 1️⃣ Logistic Regression (`logistic_regression.py`)
Algoritma linear yang digunakan sebagai baseline klasifikasi.
- Cocok untuk data terstruktur
- Cepat dan mudah diinterpretasikan

### 2️⃣ K-Nearest Neighbors / KNN (`knn.py`)
Algoritma berbasis jarak yang mengklasifikasikan data berdasarkan tetangga terdekat.
- Sensitif terhadap skala data
- Cocok untuk dataset dengan pola lokal

### 3️⃣ Support Vector Machine - Linear (`svm_linear.py`)
SVM dengan kernel linear untuk memisahkan data secara linier.
- Efektif untuk data berdimensi tinggi
- Cocok untuk klasifikasi berbasis fitur

### 4️⃣ Support Vector Machine - Kernel RBF (`svm_kernel.py`)
SVM non-linear menggunakan kernel Radial Basis Function.
- Mampu menangani pola kompleks
- Lebih fleksibel dibanding SVM linear

### 5️⃣ Naive Bayes (`naive_bayes.py`)
Algoritma probabilistik berdasarkan Teorema Bayes.
- Cepat dan ringan
- Mengasumsikan independensi antar fitur

### 6️⃣ Decision Tree (`decision_tree.py`)
Algoritma berbasis pohon keputusan.
- Mudah dipahami
- Rentan terhadap overfitting jika tidak dikontrol

### 7️⃣ Random Forest (`random_forest.py`)
Ensemble learning dari beberapa decision tree.
- Akurasi tinggi
- Lebih stabil dibanding single decision tree

---

## 🧪 Metode Evaluasi
Setiap algoritma dievaluasi menggunakan metrik:
- **Accuracy**
- **Precision**
- **Recall**
- **F1-Score**

Evaluasi dilakukan menggunakan data uji (test set) sebesar **20%** dari total dataset, dengan stratified split untuk menjaga distribusi kelas.

Output evaluasi ditampilkan langsung di terminal dan digunakan sebagai bahan screenshot untuk laporan UAS.

---

## 🛠️ Setup Environment

### 1️⃣ Membuat Virtual Environment (Opsional)
```bash
python -m venv venv
```

Aktivasi:
- Windows:
```bash
venv\Scripts\activate
```
- Linux / MacOS:
```bash
source venv/bin/activate
```

### 2️⃣ Install Dependency
```bash
pip install -r requirements.txt
```

Isi `requirements.txt`:
```
numpy
pandas
scikit-learn
```

---

## ▶️ Cara Menjalankan Project

Setiap algoritma dijalankan **secara terpisah** sesuai instruksi UAS.

Contoh:
```bash
python src/logistic_regression.py
```

Jalankan algoritma lainnya:
```bash
python src/knn.py
python src/svm_linear.py
python src/svm_kernel.py
python src/naive_bayes.py
python src/decision_tree.py
python src/random_forest.py
```

Setiap perintah akan menampilkan:
- Accuracy
- Precision
- Recall
- F1-score

---

## 📄 Output yang Diharapkan
- Output terminal berupa metrik evaluasi
- Screenshot kode dan hasil evaluasi
- Tabel perbandingan performa algoritma pada laporan PDF

---

## 🚀 Alasan Project Ini Dimasukkan ke GitHub
Project ini dimasukkan ke repositori GitHub dengan tujuan:
1. **Version Control** – memudahkan pengelolaan dan pelacakan perubahan kode
2. **Reproducibility** – memudahkan orang lain menjalankan ulang eksperimen
3. **Portofolio Akademik** – menunjukkan pemahaman implementasi machine learning
4. **Dokumentasi Terbuka** – sebagai referensi pembelajaran di masa depan
5. **Profesionalisme** – membiasakan workflow pengembangan berbasis repository

---

## 🏁 Penutup
Project ini menunjukkan implementasi lengkap machine learning klasifikasi buah berbasis fitur, mulai dari preprocessing data, pelatihan model, hingga evaluasi performa. Dengan membandingkan 7 algoritma berbeda, project ini diharapkan dapat memberikan pemahaman praktis mengenai kelebihan dan kekurangan masing-masing metode klasifikasi.

---

✍️ **Author:** Muhammad Sufyan  
📚 **Context:** UAS Pengolahan Data Tak Terstruktur
🏫 **Program Studi:** Sistem Informasi
