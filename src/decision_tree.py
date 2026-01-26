import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from visualizer import plot_decision_boundary

"""
Algoritma Decision Tree (Pohon Keputusan)
-----------------------------------------
Skrip ini menggunakan algoritma Decision Tree untuk klasifikasi.
Decision Trees adalah metode pembelajaran terawasi non-parametrik.
Tujuannya adalah untuk membuat model yang memprediksi nilai variabel target dengan mempelajari
aturan keputusan sederhana yang disimpulkan dari fitur data.
Representasi pohon digunakan untuk memecahkan masalah di mana setiap simpul daun sesuai dengan label kelas
dan atribut direpresentasikan pada simpul internal pohon.

Langkah Utama:
1. Muat dataset.
2. Pilih fitur (Mean_R, Mean_G) dan target (Kategori).
3. Bagi data menjadi set pelatihan dan pengujian.
4. Skalakan fitur menggunakan StandardScaler.
5. Latih model Decision Tree Classifier.
6. Evaluasi menggunakan akurasi, presisi, recall, dan skor F1.
7. Visualisasikan batas keputusan.
"""

# Muat data
df = pd.read_csv("data/hasil_semua_fitur_buah.csv")

# Pilih fitur (Rata-rata Merah dan Rata-rata Hijau) dan variabel target
X = df[['Mean_R', 'Mean_G']].values
y = LabelEncoder().fit_transform(df['Kategori'])

# Bagi dataset menjadi set pelatihan dan pengujian
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)

# Penskalaan Fitur
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

# Inisialisasi dan latih model Decision Tree
model = DecisionTreeClassifier(random_state=0)
model.fit(X_train, y_train)

# Prediksi hasil
y_pred = model.predict(X_test)

# Evaluasi model
print("=== Decision Tree ===")
print("Accuracy :", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred, average='macro'))
print("Recall   :", recall_score(y_test, y_pred, average='macro'))
print("F1 Score :", f1_score(y_test, y_pred, average='macro'))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# Visualisasikan batas keputusan
plot_decision_boundary(X_train, y_train, model, "Decision Tree (Training Set)")
plot_decision_boundary(X_test, y_test, model, "Decision Tree (Test Set)")
