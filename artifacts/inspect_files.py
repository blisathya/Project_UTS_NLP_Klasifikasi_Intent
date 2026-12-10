import os
import pickle
import joblib
import numpy as np
import pandas as pd
from scipy.sparse import load_npz

#Jangan lupa run = pip install numpy scipy pandas joblib
#Baru jalankan = python inspect_files.py
# Lokasi folder data
DATA_DIR = "."


def inspect_pkl(file_path):
    print("\n========== FILE PKL ==========")

    # Gunakan hanya file dari sumber terpercaya
    data = joblib.load(file_path)

    print("Tipe data:", type(data))

    if isinstance(data, dict):
        print("Keys:", list(data.keys()))

        for key, value in data.items():
            print(f"\nKey: {key}")
            print("Tipe:", type(value))

            if hasattr(value, "shape"):
                print("Shape:", value.shape)

            print("Isi:", str(value)[:1000])

    elif isinstance(data, pd.DataFrame):
        print(data.head(10))

    else:
        print(data)


def inspect_npz(file_path):
    print("\n========== FILE NPZ ==========")

    try:
        # Coba membaca sebagai SciPy sparse matrix
        data = load_npz(file_path)

        print("Tipe:", type(data))
        print("Shape:", data.shape)
        print("Jumlah elemen:", data.nnz)
        print("Contoh data:")
        print(data[:5].toarray())

    except (ValueError, TypeError):
        # Jika bukan sparse matrix, coba NumPy NPZ
        with np.load(file_path, allow_pickle=False) as data:
            print("Daftar array:", data.files)

            for key in data.files:
                array = data[key]
                print("\nNama:", key)
                print("Shape:", array.shape)
                print("Tipe:", array.dtype)
                print("Isi:")
                print(array[:5])


def inspect_npy(file_path):
    print("\n========== FILE NPY ==========")

    data = np.load(file_path, allow_pickle=True)

    print("Tipe:", type(data))
    print("Shape:", data.shape)
    print("Data type:", data.dtype)

    print("\nContoh isi:")

    if data.ndim == 0:
        print(data.item())
    else:
        for item in data[:5]:
            print(item)

# Membaca seluruh file dalam folder data
for filename in os.listdir(DATA_DIR):

    file_path = os.path.join(DATA_DIR, filename)

    if filename.endswith(".pkl"):
        inspect_pkl(file_path)

    elif filename.endswith(".npz"):
        inspect_npz(file_path)

    elif filename.endswith(".npy"):
        inspect_npy(file_path)
