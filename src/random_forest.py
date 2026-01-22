import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

df = pd.read_csv("data/hasil_semua_fitur_buah.csv")
df = df.drop(columns=[
    "Nama_File", "Warna_1", "Warna_2", "Warna_3", "Warna_4",
    "Hue_2", "Hue_3", "Hue_4"
], errors="ignore")
df = df.drop_duplicates()

le = LabelEncoder()
df["Kategori"] = le.fit_transform(df["Kategori"])

X = df.drop("Kategori", axis=1)
y = df["Kategori"]

scaler = StandardScaler()
X = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("=== Random Forest ===")
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))
