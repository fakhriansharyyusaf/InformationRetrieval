import json
import os
import time
import numpy as np
import pandas as pd
from retrieval_engine import HybridRetrievalEngine

QRELS_PATH = "relevance_judgement_1000.json"

KUERI_20 = [
    "surabaya",
    "ekonomi digital",
    "banjir",
    "timnas sepak bola",
    "kecerdasan buatan",
    "umkm",
    "inflasi pangan",
    "pemilu",
    "kpk",
    "ikn nusantara",
    "transformasi digital",
    "stunting",
    "energi terbarukan",
    "suku bunga bank indonesia",
    "gempa bumi",
    "piala dunia",
    "hak cipta",
    "transportasi umum",
    "ketahanan pangan",
    "keamanan siber",
]


def _indices_to_doc_ids(engine: HybridRetrievalEngine, indices) -> list:
    return [int(engine.df_korpus.iloc[int(idx)]["id"]) for idx in indices]


def compute_rr_ap_pk(retrieved_ids: list, relevant_ids: list, k_precision: int = 5):
    """Menghitung RR, AP, dan Precision@K untuk satu kueri."""
    relevant_set = {int(x) for x in relevant_ids}
    retrieved_clean = [int(x) for x in retrieved_ids]

    rr = 0.0
    for rank, doc_id in enumerate(retrieved_clean, start=1):
        if doc_id in relevant_set:
            rr = 1.0 / rank
            break

    hit_count = 0
    sum_precisions = 0.0
    for rank, doc_id in enumerate(retrieved_clean, start=1):
        if doc_id in relevant_set:
            hit_count += 1
            sum_precisions += hit_count / rank
    ap = (sum_precisions / len(relevant_set)) if relevant_set else 0.0

    top_k_slice = retrieved_clean[:k_precision]
    p_at_k = (
        sum(1 for doc_id in top_k_slice if doc_id in relevant_set) / k_precision
        if k_precision > 0
        else 0.0
    )
    return rr, ap, p_at_k


def _compute_mrr_map_from_lists(retrieved_lists: list, relevant_lists: list):
    mrr_list, map_list = [], []
    for retrieved_ids, relevant_ids in zip(retrieved_lists, relevant_lists):
        rr, ap, _ = compute_rr_ap_pk(retrieved_ids, relevant_ids)
        mrr_list.append(rr)
        map_list.append(ap)
    if not mrr_list:
        return 0.0, 0.0
    return float(np.mean(mrr_list)), float(np.mean(map_list))


def siapkan_queries_evaluation_data(
    engine: HybridRetrievalEngine,
    queries: list = KUERI_20,
    qrels_path: str = QRELS_PATH,
) -> list:
    if os.path.exists(qrels_path) and os.path.getsize(qrels_path) > 0:
        with open(qrels_path, "r", encoding="utf-8") as f:
            qrels = json.load(f)
    else:
        by_id = engine.df_korpus.set_index("id")
        qrels = {}
        for q in queries:
            bm25_idx = engine.search_bm25(q, top_k=15)
            dense_idx = engine.search_dense(q, top_k=15)
            rrf_res = engine.reciprocal_rank_fusion(bm25_idx, dense_idx, k=60, top_k=15)

            kandidat_ids = []
            for idx in list(bm25_idx) + list(dense_idx):
                doc_id = int(engine.df_korpus.iloc[int(idx)]["id"])
                if doc_id not in kandidat_ids:
                    kandidat_ids.append(doc_id)
            for res in rrf_res:
                doc_id = int(res["id"])
                if doc_id not in kandidat_ids:
                    kandidat_ids.append(doc_id)

            tokens = [t for t in q.lower().split() if len(t) > 2] or [q.lower()]
            relevan_ids = []
            for doc_id in kandidat_ids:
                row = by_id.loc[doc_id]
                teks = f"{row['judul']} {row['ringkasan']} {row['teks_clean']}".lower()
                if any(tok in teks for tok in tokens):
                    relevan_ids.append(int(doc_id))

            qrels[q] = relevan_ids

        with open(qrels_path, "w", encoding="utf-8") as f:
            json.dump(qrels, f, indent=2, ensure_ascii=False)

    return [{"query": q, "relevant_ids": [int(x) for x in qrels.get(q, [])]} for q in queries]


def calculate_mrr_map(queries_evaluation_data, engine: HybridRetrievalEngine, top_k=5, rrf_k=60):
    rrf_retrieved_all, relevant_all = [], []
    for item in queries_evaluation_data:
        bm25_idx = engine.search_bm25(item["query"], top_k=50)
        dense_idx = engine.search_dense(item["query"], top_k=50)
        results = engine.reciprocal_rank_fusion(bm25_idx, dense_idx, k=rrf_k, top_k=top_k)
        rrf_retrieved_all.append([int(res["id"]) for res in results])
        relevant_all.append([int(x) for x in item["relevant_ids"]])
    return _compute_mrr_map_from_lists(rrf_retrieved_all, relevant_all)


def evaluate_all_methods(
    queries_evaluation_data,
    engine: HybridRetrievalEngine,
    top_k=20,
    rrf_k=60,
    exclude_empty=True,
    return_details=False,
):
    valid_data = (
        [x for x in queries_evaluation_data if len(x["relevant_ids"]) > 0]
        if exclude_empty
        else queries_evaluation_data
    )

    methods = {
        "BM25": {"rr": [], "ap": [], "p5": [], "times_ms": []},
        "Dense": {"rr": [], "ap": [], "p5": [], "times_ms": []},
        "RRF": {"rr": [], "ap": [], "p5": [], "times_ms": []},
    }
    detail_rows = []

    for item in valid_data:
        query = item["query"]
        rel_ids = [int(x) for x in item["relevant_ids"]]

        t0 = time.perf_counter()
        bm25_idx = engine.search_bm25(query, top_k=max(top_k, 50))
        t_bm25 = (time.perf_counter() - t0) * 1000.0
        bm25_ids = _indices_to_doc_ids(engine, bm25_idx[:top_k])

        t0 = time.perf_counter()
        dense_idx = engine.search_dense(query, top_k=max(top_k, 50))
        t_dense = (time.perf_counter() - t0) * 1000.0
        dense_ids = _indices_to_doc_ids(engine, dense_idx[:top_k])

        t0 = time.perf_counter()
        rrf_results = engine.reciprocal_rank_fusion(bm25_idx, dense_idx, k=rrf_k, top_k=top_k)
        t_rrf = (time.perf_counter() - t0) * 1000.0
        rrf_ids = [int(res["id"]) for res in rrf_results]

        per_method = [
            ("BM25", bm25_ids, t_bm25),
            ("Dense", dense_ids, t_dense),
            ("RRF", rrf_ids, t_bm25 + t_dense + t_rrf),
        ]
        row = {"Kueri": query, "Jml Relevan": len(rel_ids)}
        for name, ids, ms in per_method:
            rr, ap, p5 = compute_rr_ap_pk(ids, rel_ids, k_precision=5)
            methods[name]["rr"].append(rr)
            methods[name]["ap"].append(ap)
            methods[name]["p5"].append(p5)
            methods[name]["times_ms"].append(ms)
            row[f"{name} RR"] = round(rr, 4)
            row[f"{name} AP"] = round(ap, 4)
        detail_rows.append(row)

    summary = {}
    for name, data in methods.items():
        summary[name] = {
            "MRR": float(np.mean(data["rr"])) if data["rr"] else 0.0,
            "MAP": float(np.mean(data["ap"])) if data["ap"] else 0.0,
            "P@5": float(np.mean(data["p5"])) if data["p5"] else 0.0,
            "avg_ms": float(np.mean(data["times_ms"])) if data["times_ms"] else 0.0,
            "n_queries": len(valid_data),
        }

    if return_details:
        return summary, pd.DataFrame(detail_rows)
    return summary


if __name__ == "__main__":
    engine = HybridRetrievalEngine(csv_path="korpus_berita_preprocessing.csv")
    queries_eval = siapkan_queries_evaluation_data(engine, KUERI_20, QRELS_PATH)

    top_k_eval = 20
    kosong = [x["query"] for x in queries_eval if len(x["relevant_ids"]) == 0]
    summary, df_detail = evaluate_all_methods(
        queries_eval, engine, top_k=top_k_eval, rrf_k=60,
        exclude_empty=True, return_details=True
    )

    print(f"Evaluasi pada {len(queries_eval) - len(kosong)} kueri valid dari {len(queries_eval)} kueri (Top-{top_k_eval})")
    if kosong:
        print(f"Kueri tanpa dokumen relevan (dikecualikan dari rata-rata): {kosong}\n")

    print("=== RINGKASAN PERBANDINGAN MODEL ===")
    for metode, m in summary.items():
        print(
            f"[{metode:5s}] MRR@{top_k_eval}: {m['MRR']:.4f} | "
            f"MAP@{top_k_eval}: {m['MAP']:.4f} | "
            f"P@5: {m['P@5']:.4f} | "
            f"Waktu: {m['avg_ms']:.2f} ms/kueri"
        )

    print("\n=== RINCIAN RR & AP PER KUERI ===")
    print(df_detail.to_string(index=False))