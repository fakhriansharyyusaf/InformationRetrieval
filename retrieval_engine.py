import re
import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

KAMUS_NORMALISASI = {
    "yg": "yang", "dgn": "dengan", "tdk": "tidak", "utk": "untuk",
    "dlm": "dalam", "bgt": "banget", "mrk": "mereka", "pemp": "pemerintah",
    "bbm": "bahan bakar minyak", "ai": "kecerdasan buatan",
}


def preprocess_query(query: str) -> list[str]:
    """Tokenisasi & normalisasi ringan agar kueri konsisten dengan teks_clean."""
    teks = re.sub(r"[^a-z\s]", " ", str(query).lower())
    return [KAMUS_NORMALISASI.get(kata, kata) for kata in teks.split() if kata]


class HybridRetrievalEngine:
    def __init__(self, csv_path="korpus_berita_preprocessing.csv"):
        self.df_korpus = pd.read_csv(csv_path, sep=";")
        self.df_korpus["teks_clean"] = self.df_korpus["teks_clean"].fillna("")
        self.corpus_texts = self.df_korpus["teks_clean"].tolist()

        # 1. Model Leksikal: BM25Okapi
        tokenized_corpus = [doc.split() for doc in self.corpus_texts]
        self.bm25 = BM25Okapi(tokenized_corpus)

        # 2. Model Modern/Semantik: Dense Retriever
        self.model_embed = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
        self.corpus_embeddings = self.model_embed.encode(
            self.corpus_texts, show_progress_bar=False
        )

    def _row_to_dict(self, doc_idx: int, score: float, score_key: str) -> dict:
        row = self.df_korpus.iloc[int(doc_idx)]
        raw_id = row["id"]
        if pd.notna(raw_id):
            try:
                clean_id = int(raw_id)
            except (ValueError, TypeError):
                clean_id = str(raw_id)
        else:
            clean_id = ""

        return {
            "id": clean_id,
            "judul": str(row["judul"]) if pd.notna(row["judul"]) else "Tanpa Judul",
            "url": str(row["url"]).strip() if pd.notna(row["url"]) else "",
            "sumber": str(row["sumber"]).strip() if pd.notna(row["sumber"]) else "-",
            score_key: float(score),
        }

    def search_bm25(self, query, top_k=50, return_scores=False):
        query_tokenized = preprocess_query(query)
        scores = self.bm25.get_scores(query_tokenized)
        top_indices = [int(i) for i in np.argsort(scores)[::-1][:top_k]]
        if return_scores:
            return [
                self._row_to_dict(idx, scores[idx], "score")
                for idx in top_indices
            ]
        return top_indices

    def search_dense(self, query, top_k=50, return_scores=False):
        query_embedding = self.model_embed.encode([query])
        similarities = cosine_similarity(query_embedding, self.corpus_embeddings)[0]
        top_indices = [int(i) for i in np.argsort(similarities)[::-1][:top_k]]
        if return_scores:
            return [
                self._row_to_dict(idx, similarities[idx], "score")
                for idx in top_indices
            ]
        return top_indices

    def reciprocal_rank_fusion(self, bm25_ranking, dense_ranking, k=60, top_k=5):
        rrf_scores = {}
        for rank, doc_idx in enumerate(bm25_ranking):
            idx = int(doc_idx)
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (k + (rank + 1))
        for rank, doc_idx in enumerate(dense_ranking):
            idx = int(doc_idx)
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (k + (rank + 1))

        sorted_docs = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        return [
            self._row_to_dict(doc_idx, score, "rrf_score")
            for doc_idx, score in sorted_docs[:top_k]
        ]

    def search_all(self, query, top_k=5, pool_k=50, rrf_k=60):
        """Mengembalikan hasil BM25, Dense, dan Hybrid RRF sekaligus untuk UI pembanding."""
        bm25_idx = self.search_bm25(query, top_k=pool_k)
        dense_idx = self.search_dense(query, top_k=pool_k)

        bm25_scores = self.bm25.get_scores(preprocess_query(query))
        dense_sims = cosine_similarity(
            self.model_embed.encode([query]), self.corpus_embeddings
        )[0]

        return {
            "bm25": [self._row_to_dict(i, bm25_scores[i], "score") for i in bm25_idx[:top_k]],
            "dense": [self._row_to_dict(i, dense_sims[i], "score") for i in dense_idx[:top_k]],
            "rrf": self.reciprocal_rank_fusion(bm25_idx, dense_idx, k=rrf_k, top_k=top_k),
        }