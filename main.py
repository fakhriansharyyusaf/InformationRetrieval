from retrieval_engine import HybridRetrievalEngine
from evaluate import KUERI_20, QRELS_PATH, evaluate_all_methods, siapkan_queries_evaluation_data

if __name__ == "__main__":
    print("Memuat Mesin Pencari Hybrid (BM25 + Dense + RRF)...")
    engine = HybridRetrievalEngine("korpus_berita_preprocessing.csv")

    query = "kecerdasan buatan dan transformasi digital umkm"
    print(f"\nMenjalankan perbandingan pencarian untuk kueri: '{query}'")
    hasil = engine.search_all(query, top_k=3)

    for label, key, score_key in [
        ("BM25 (Leksikal)", "bm25", "score"),
        ("Dense (Semantik)", "dense", "score"),
        ("Hybrid (RRF)", "rrf", "rrf_score"),
    ]:
        print(f"\n--- {label} ---")
        for idx, res in enumerate(hasil[key], 1):
            print(f"[{idx}] ID: {res['id']} | Skor: {res[score_key]:.4f} | {res['judul']}")

    print("\n--- EVALUASI KESELURUHAN (BM25 vs Dense vs RRF) ---")
    qrels_data = siapkan_queries_evaluation_data(engine, KUERI_20, QRELS_PATH)
    summary = evaluate_all_methods(qrels_data, engine, top_k=20, exclude_empty=True)
    for metode, m in summary.items():
        print(
            f"[{metode:5s}] MRR@20: {m['MRR']:.4f} | MAP@20: {m['MAP']:.4f} | "
            f"P@5: {m['P@5']:.4f} | Waktu: {m['avg_ms']:.2f} ms/kueri"
        )