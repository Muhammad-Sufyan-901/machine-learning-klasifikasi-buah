import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report


# Load dataset
df = pd.read_csv("data/hasil_semua_fitur_buah.csv")

# Drop kolom tidak relevan
df = df.drop(columns=[
    "Nama_File", "Warna_1", "Warna_2", "Warna_3", "Warna_4",
    "Hue_2", "Hue_3", "Hue_4"
], errors="ignore")

# Hapus duplikasi
df = df.drop_duplicates()

# Encode label
le = LabelEncoder()
df["Kategori"] = le.fit_transform(df["Kategori"])

# Pisahkan fitur & target
X = df.drop("Kategori", axis=1)
y = df["Kategori"]

# Scaling
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Prediksi
y_pred = model.predict(X_test)

# Evaluasi
print("=== Random Forest ===")
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))
