# Hybrid News Search Engine (Antaranews Corpus) - Final Project IR

Repositori ini berisi implementasi tugas akhir *Information Retrieval* berupa mesin pencari berita hibrid berbahasa Indonesia yang menggabungkan pencarian leksikal (**BM25**) dan pemahaman semantik (**Dense Retrieval - Sentence Transformers**) melalui metode penggabungan peringkat **Reciprocal Rank Fusion (RRF)**.

## Struktur Direktori
- `korpus_berita_1000_sinkron.csv`: Korpus data mentah (1000 dokumen berita Antaranews).
- `korpus_berita_preprocessing.csv`: Hasil praproses teks (normalisasi, stopword removal, stemming Sastrawi).
- `preprocessing.py`: Modul praproses teks.
- `retrieval_engine.py`: Modul inti indeks BM25, Dense Embedding, dan RRF.
- `evaluate.py`: Modul perhitungan metrik MRR dan MAP.
- `main.py`: Skrip utama untuk menjalankan sistem dan evaluasi.
- `requirements.txt`: Daftar pustaka yang dibutuhkan.

## Cara Menjalankan
1. Instal dependensi:
   ```bash
   pip install -r requirements.txt
   ```
2. Jalankan skrip utama:
   ```bash
   python main.py
   ```
