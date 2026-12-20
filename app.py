import pandas as pd
import streamlit as st
from retrieval_engine import HybridRetrievalEngine
from evaluate import KUERI_20, QRELS_PATH, evaluate_all_methods, siapkan_queries_evaluation_data

st.set_page_config(page_title="Hybrid News Search Engine", page_icon="📰", layout="wide")


@st.cache_resource
def load_engine():
    return HybridRetrievalEngine("korpus_berita_preprocessing.csv")


def render_result_card(rank: int, item: dict, score_label: str, score_key: str):
    url = str(item.get("url") or "").strip()
    judul = str(item.get("judul") or "Tanpa Judul").strip()
    sumber = str(item.get("sumber") or "-").strip()
    doc_id = item.get("id", "-")
    score = float(item.get(score_key, 0.0))

    with st.container(border=True):
        st.caption(f"Peringkat #{rank} | ID: {doc_id} | {score_label}: `{score:.4f}`")
        if url.startswith(("http://", "https://")):
            st.markdown(f"**[{judul}]({url})**")
        else:
            st.markdown(f"**{judul}**")
        st.caption(f"Sumber: {sumber}")


with st.spinner("Memuat model pencarian (BM25 + Dense Retrieval)..."):
    engine = load_engine()

st.title("📰 Mesin Pencari Berita (Antaranews)")
st.markdown(
    "Pilih metode pencarian yang ingin digunakan: **BM25 (Leksikal)**, "
    "**Dense Retrieval (Semantik)**, **Hybrid (RRF)**, atau bandingkan ketiganya."
)

tab_search, tab_eval = st.tabs(["🔍 Pencarian Berita", "📊 Evaluasi MRR & MAP"])

with tab_search:
    metode = st.radio(
        "Pilih Metode Pencarian:",
        options=[
            "BM25 (Leksikal)",
            "Dense Retrieval (Semantik)",
            "Hybrid Search (RRF: BM25 + Dense)",
            "Bandingkan Semua (Side-by-Side)",
        ],
        horizontal=True,
    )

    col_q, col_k = st.columns([4, 1])
    with col_q:
        query = st.text_input(
            "Masukkan Kueri Pencarian Berita:",
            placeholder="Contoh: kecerdasan buatan dan transformasi digital umkm",
        )
    with col_k:
        top_k = st.slider("Top-K:", min_value=1, max_value=10, value=5)

    if st.button("Cari Berita", type="primary"):
        if not query.strip():
            st.warning("Silakan masukkan kata kunci kueri terlebih dahulu!")
        else:
            with st.spinner(f"Mencari berita dengan '{metode}'..."):
                if metode == "BM25 (Leksikal)":
                    hasil = engine.search_bm25(query, top_k=top_k, return_scores=True)
                    st.subheader("1️⃣ Hasil BM25 (Leksikal)")
                    for idx, item in enumerate(hasil, 1):
                        render_result_card(idx, item, "Skor BM25", "score")

                elif metode == "Dense Retrieval (Semantik)":
                    hasil = engine.search_dense(query, top_k=top_k, return_scores=True)
                    st.subheader("2️⃣ Hasil Dense Retrieval (Semantik - MiniLM)")
                    for idx, item in enumerate(hasil, 1):
                        render_result_card(idx, item, "Cosine Sim", "score")

                elif metode == "Hybrid Search (RRF: BM25 + Dense)":
                    bm25_idx = engine.search_bm25(query, top_k=50)
                    dense_idx = engine.search_dense(query, top_k=50)
                    hasil = engine.reciprocal_rank_fusion(bm25_idx, dense_idx, k=60, top_k=top_k)
                    st.subheader("3️⃣ Hasil Hybrid Search (RRF)")
                    for idx, item in enumerate(hasil, 1):
                        render_result_card(idx, item, "Skor RRF", "rrf_score")

                else:  # Bandingkan Semua (Side-by-Side)
                    hasil = engine.search_all(query, top_k=top_k, pool_k=50, rrf_k=60)
                    col_bm25, col_dense, col_rrf = st.columns(3)

                    with col_bm25:
                        st.subheader("1️⃣ BM25 (Leksikal)")
                        for idx, item in enumerate(hasil["bm25"], 1):
                            render_result_card(idx, item, "Skor BM25", "score")

                    with col_dense:
                        st.subheader("2️⃣ Dense (Semantik)")
                        for idx, item in enumerate(hasil["dense"], 1):
                            render_result_card(idx, item, "Cosine Sim", "score")

                    with col_rrf:
                        st.subheader("3️⃣ Hybrid (RRF)")
                        for idx, item in enumerate(hasil["rrf"], 1):
                            render_result_card(idx, item, "Skor RRF", "rrf_score")

with tab_eval:
    st.subheader("Evaluasi Komparatif: MRR, MAP, dan Precision@5")
    top_k_eval = st.slider("Cutoff Evaluasi (@K):", min_value=5, max_value=30, value=20, step=5)
    exclude_empty = st.checkbox(
        "Kecualikan kueri tanpa dokumen relevan di JSON (surabaya, stunting, gempa bumi)",
        value=True,
    )

    if st.button("Jalankan Evaluasi BM25 vs Dense vs RRF"):
        with st.spinner("Menghitung MRR, MAP, dan P@5 pada seluruh kueri..."):
            qrels_data = siapkan_queries_evaluation_data(engine, KUERI_20, QRELS_PATH)
            summary, df_detail = evaluate_all_methods(
                qrels_data,
                engine,
                top_k=top_k_eval,
                rrf_k=60,
                exclude_empty=exclude_empty,
                return_details=True,
            )

        df_summary = pd.DataFrame([
            {
                "Metode": name,
                f"MRR@{top_k_eval}": round(m["MRR"], 4),
                f"MAP@{top_k_eval}": round(m["MAP"], 4),
                "P@5": round(m["P@5"], 4),
                "Waktu (ms/kueri)": round(m["avg_ms"], 2),
                "Kueri Diuji": m["n_queries"],
            }
            for name, m in summary.items()
        ])

        st.dataframe(df_summary, use_container_width=True, hide_index=True)

        st.markdown("**Visualisasi Perbandingan Metrik**")
        chart_df = df_summary.set_index("Metode")[[f"MRR@{top_k_eval}", f"MAP@{top_k_eval}", "P@5"]]
        st.bar_chart(chart_df)

        st.markdown("**Rincian RR & AP per Kueri**")
        st.dataframe(df_detail, use_container_width=True, hide_index=True)