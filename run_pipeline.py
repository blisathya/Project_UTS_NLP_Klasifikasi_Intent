#!/usr/bin/env python3
#Jangan lupa run pip install Sastrawi
#Jangan lupa run pip install scikit-learn
#Jangan lupa run pip install pandas
#Jangan lupa run pip install numpy
#Jangan lupa run pip install scipy
#Baru jalankan = python run_pipeline.py

"""Jalankan ulang seluruh pipeline UTS (data → preprocessing → split → TF-IDF)."""
import os, re, json, pickle, random
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from scipy import sparse

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE, "data", "dataset_intent_mahasiswa.csv")
ARTIFACT_DIR = os.path.join(BASE, "artifacts")
os.makedirs(ARTIFACT_DIR, exist_ok=True)

df = pd.read_csv(DATA_PATH, encoding="utf-8")
df_clean = df.drop_duplicates(subset=["teks"], keep="first")
df_clean = df_clean[df_clean["teks"].astype(str).str.strip().str.len() > 0].copy()

STOPWORDS_ID = set([
    "yang", "dan", "di", "ke", "dari", "ini", "itu", "dengan", "untuk", "pada",
    "adalah", "atau", "juga", "akan", "sudah", "belum", "bisa", "ada", "tidak",
    "ya", "saya", "anda", "kamu", "kami", "kita", "mereka", "dia",
    "apa", "siapa", "dimana", "kapan", "bagaimana", "mengapa", "kenapa",
    "tolong", "mohon", "maaf", "halo", "permisi", "pak", "bu", "dong",
    "sekarang", "segera", "info", "cara", "gimana", "apakah"
])
stemmer = StemmerFactory().create_stemmer()
STOPWORDS_ID = STOPWORDS_ID.union(set(StopWordRemoverFactory().get_stop_words()))

def preprocess(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+|@\w+", " ", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = [t for t in text.split() if t not in STOPWORDS_ID and len(t) > 2]
    return " ".join(stemmer.stem(t) for t in tokens)

df_clean["teks_bersih"] = df_clean["teks"].apply(preprocess)
df_clean = df_clean[df_clean["teks_bersih"].str.strip().str.len() > 0].copy()

X = df_clean["teks_bersih"].values
y = df_clean["intent"].values
idx = df_clean.index.values

X_temp, X_test, y_temp, y_test, idx_temp, idx_test = train_test_split(
    X, y, idx, test_size=0.15, random_state=RANDOM_SEED, stratify=y)
X_train, X_val, y_train, y_val, idx_train, idx_val = train_test_split(
    X_temp, y_temp, idx_temp, test_size=0.1765, random_state=RANDOM_SEED, stratify=y_temp)

print(f"Train {len(X_train)} | Val {len(X_val)} | Test {len(X_test)}")

tfidf = TfidfVectorizer(max_features=3000, ngram_range=(1, 2), min_df=2,
                        max_df=0.95, sublinear_tf=True, norm="l2")
X_train_tfidf = tfidf.fit_transform(X_train)
X_val_tfidf = tfidf.transform(X_val)
X_test_tfidf = tfidf.transform(X_test)

with open(os.path.join(ARTIFACT_DIR, "tfidf_vectorizer.pkl"), "wb") as f:
    pickle.dump(tfidf, f)
sparse.save_npz(os.path.join(ARTIFACT_DIR, "X_train_tfidf.npz"), X_train_tfidf)
sparse.save_npz(os.path.join(ARTIFACT_DIR, "X_val_tfidf.npz"), X_val_tfidf)
sparse.save_npz(os.path.join(ARTIFACT_DIR, "X_test_tfidf.npz"), X_test_tfidf)
np.save(os.path.join(ARTIFACT_DIR, "y_train.npy"), y_train)
np.save(os.path.join(ARTIFACT_DIR, "y_val.npy"), y_val)
np.save(os.path.join(ARTIFACT_DIR, "y_test.npy"), y_test)
df_clean.to_csv(os.path.join(ARTIFACT_DIR, "dataset_bersih.csv"), index=False)

split_info = {"seed": RANDOM_SEED, "n_train": len(X_train), "n_val": len(X_val),
              "n_test": len(X_test), "n_features": X_train_tfidf.shape[1]}
with open(os.path.join(ARTIFACT_DIR, "split_indices.json"), "w") as f:
    json.dump({**split_info,
               "train_idx": idx_train.tolist(),
               "val_idx": idx_val.tolist(),
               "test_idx": idx_test.tolist()}, f, indent=2)

print("Fitur TF-IDF:", X_train_tfidf.shape[1])
print("Selesai. Artefak diperbarui di", ARTIFACT_DIR)
