import pandas as pd
import re
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

def preprocess_corpus(input_csv="korpus_berita_1000_sinkron.csv", output_csv="korpus_berita_preprocessing.csv"):
    df_korpus = pd.read_csv(input_csv, sep=';')
    
    stopword_factory = StopWordRemoverFactory()
    stopword = stopword_factory.create_stop_word_remover()

    stemmer_factory = StemmerFactory()
    stemmer = stemmer_factory.create_stemmer()

    kamus_normalisasi = {
        "yg": "yang", "dgn": "dengan", "tdk": "tidak", "utk": "untuk",
        "dlm": "dalam", "bgt": "banget", "mrk": "mereka", "pemp": "pemerintah",
        "bbm": "bahan bakar minyak", "ai": "kecerdasan buatan"
    }

    def clean_text(teks):
        if pd.isna(teks):
            return ""
        teks = str(teks).lower()
        teks = re.sub(r'[^a-z\s]', '', teks)
        kata_kata = teks.split()
        kata_normal = [kamus_normalisasi.get(kata, kata) for kata in kata_kata]
        teks_normal = " ".join(kata_normal)
        teks_tanpa_stopword = stopword.remove(teks_normal)
        return stemmer.stem(teks_tanpa_stopword)

    df_korpus['teks_gabung'] = df_korpus['judul'].fillna('') + " " + df_korpus['ringkasan'].fillna('')
    df_korpus['teks_clean'] = df_korpus['teks_gabung'].apply(clean_text)
    
    df_korpus.to_csv(output_csv, index=False, sep=';', encoding='utf-8-sig')
    print(f"[Preprocessing] Berhasil menyimpan file ke {output_csv}")
    return df_korpus

if __name__ == "__main__":
    preprocess_corpus()
