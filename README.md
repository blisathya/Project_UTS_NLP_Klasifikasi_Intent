# Project UTS NLP – Klasifikasi Intent Pertanyaan Mahasiswa FAST

**Judul lengkap:** Klasifikasi Intent Pertanyaan Mahasiswa pada Layanan Informasi Akademik Fakultas Sains dan Teknologi Menggunakan TF-IDF dan Support Vector Machine (SVM)

**Mahasiswa:** I Gede Sathya Adi Wijaya (2313231015)  
**Mata kuliah:** Pemrosesan Bahasa Alami (MKP04)  
**Dosen:** I Made Anom Mahartha Dinata, S.Kom., M.Kom.  
**Fakultas/Universitas:** Informatika / UHN I Gusti Bagus Sugriwa Denpasar

## Isi Folder

```
project_uts_nlp/
├── data/
│   └── dataset_intent_mahasiswa.csv      # dataset mentah (280 baris, 7 intent)
├── artifacts/
│   ├── dataset_bersih.csv                # setelah preprocessing
│   ├── split_indices.json                # indeks train/val/test + seed
│   ├── tfidf_vectorizer.pkl              # vectorizer ter-fit (hanya train)
│   ├── X_train_tfidf.npz / X_val / X_test
│   └── y_train.npy / y_val / y_test
├── notebooks/
│   └── 01_persiapan_data_dan_representasi.ipynb
├── requirements.txt
└── README.md
```

## Cara Menjalankan Ulang

```bash
pip install -r requirements.txt
cd notebooks
jupyter notebook 01_persiapan_data_dan_representasi.ipynb
```

Atau jalankan sebagai skrip Python (lihat `run_pipeline.py`).

## Parameter Penting

- `RANDOM_SEED = 42`
- Split stratified: ~70% train / 15% val / 15% test
- TF-IDF: `max_features=3000`, `ngram_range=(1,2)`, `min_df=2`, `max_df=0.95`, `sublinear_tf=True`
- Preprocessing: lowercasing, cleaning non-huruf, stopword Bahasa Indonesia + domain, stemming Sastrawi

## Catatan UTS vs UAS

UTS hanya sampai representasi fitur (data siap dimodelkan).  
Pelatihan SVM, evaluasi (macro-F1, confusion matrix), dan demo chatbot dilakukan pada UAS.
