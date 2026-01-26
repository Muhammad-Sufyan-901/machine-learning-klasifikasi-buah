import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from visualizer import plot_decision_boundary

"""
Algoritma Regresi Logistik
--------------------------
Skrip ini menggunakan algoritma Regresi Logistik untuk klasifikasi.
Regresi Logistik adalah metode statistik untuk menganalisis dataset di mana terdapat satu atau lebih variabel independen yang menentukan hasil.
Ini memperkirakan probabilitas bahwa instans tertentu termasuk dalam kelas tertentu.
Meskipun namanya demikian, ini adalah model linear untuk klasifikasi daripada regresi.

Langkah Utama:
1. Muat dataset.
2. Pilih fitur (Mean_R, Mean_G) dan target (Kategori).
3. Bagi data menjadi set pelatihan dan pengujian.
4. Skalakan fitur menggunakan StandardScaler.
5. Latih model Regresi Logistik.
6. Evaluasi menggunakan akurasi, presisi, recall, dan skor F1.
7. Visualisasikan batas keputusan.
"""

# Muat data
df = pd.read_csv("data/hasil_semua_fitur_buah.csv")

# Pilih fitur (Rata-rata Merah dan Rata-rata Hijau) dan variabel target
X = df[['Mean_R', 'Mean_G']].values
y = LabelEncoder().fit_transform(df['Kategori'])

# Bagi dataset menjadi set pelatihan dan pengujian
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=0
)

# Penskalaan Fitur
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

# Inisialisasi dan latih model Regresi Logistik
model = LogisticRegression()
model.fit(X_train, y_train)

# Prediksi hasil
y_pred = model.predict(X_test)

# Evaluasi model
print("=== Logistic Regression ===")
print("Accuracy :", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred, average='macro'))
print("Recall   :", recall_score(y_test, y_pred, average='macro'))
print("F1 Score :", f1_score(y_test, y_pred, average='macro'))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# Visualisasikan batas keputusan
plot_decision_boundary(X_train, y_train, model, "Logistic Regression (Training Set)")
plot_decision_boundary(X_test, y_test, model, "Logistic Regression (Test Set)")
