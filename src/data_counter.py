import pandas as pd

df = pd.read_csv("data/hasil_semua_fitur_buah.csv")

print("Total data:", len(df))
print("\nJumlah data per kelas:")
print(df['Kategori'].value_counts())
