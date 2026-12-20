import time
import gradio as gr
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from retrieval_engine import HybridRetrievalEngine
from evaluate import (
    KUERI_20,
    QRELS_PATH,
    evaluate_all_methods,
    siapkan_queries_evaluation_data,
)

engine = HybridRetrievalEngine("korpus_berita_preprocessing.csv")


def render_column(
    title: str,
    subtitle: str,
    items: list,
    score_label: str,
    score_key: str,
    accent_color: str,
    badge_bg: str,
    badge_text: str,
    overlap_ids: set | None = None,
) -> str:
    if not items:
        return (
            "<div style='padding:16px;border:1px solid #cbd5e1;border-radius:10px;"
            "background:#ffffff;color:#334155 !important;font-size:14px;'>"
            f"Tidak ada hasil untuk {title}.</div>"
        )

    scores = [float(x.get(score_key, 0.0)) for x in items]
    max_score = max(scores) if max(scores) > 0 else 1.0

    cards = []
    for idx, item in enumerate(items, 1):
        judul = str(item.get("judul") or "Tanpa Judul").strip()
        url = str(item.get("url") or "").strip()
        sumber = str(item.get("sumber") or "-").strip()
        doc_id = item.get("id", "-")
        score = float(item.get(score_key, 0.0))
        width_pct = max(5.0, min(100.0, (score / max_score) * 100.0))

        if url.startswith(("http://", "https://")):
            title_html = (
                f"<a href='{url}' target='_blank' rel='noopener noreferrer' "
                "style='color:#0f172a !important;text-decoration:none;font-weight:600;"
                "font-size:14.5px;line-height:1.45;display:block;'>"
                f"{judul}</a>"
            )
        else:
            title_html = (
                "<div style='color:#0f172a !important;font-weight:600;font-size:14.5px;"
                f"line-height:1.45;'>{judul}</div>"
            )

        overlap_html = ""
        if overlap_ids and doc_id in overlap_ids:
            overlap_html = (
                "<span style='background:#fef3c7;color:#92400e !important;border:1px solid #fde68a;"
                "padding:2px 8px;border-radius:999px;font-size:11px;font-weight:600;'>"
                "Cocok di 2 model</span>"
            )

        cards.append(
            "<div style='background:#ffffff;border:1px solid #cbd5e1;border-radius:10px;"
            "padding:14px 16px;margin-bottom:10px;box-shadow:0 1px 2px rgba(15,23,42,0.05);'>"
            "<div style='display:flex;justify-content:space-between;align-items:center;"
            "margin-bottom:8px;gap:6px;'>"
            "<div style='display:flex;align-items:center;gap:8px;'>"
            f"<span style='background:{badge_bg};color:{badge_text} !important;padding:2px 8px;"
            f"border-radius:6px;font-size:12px;font-weight:700;'>#{idx}</span>"
            f"<span style='color:#475569 !important;font-size:12px;font-weight:500;'>ID {doc_id}</span>"
            "</div>"
            f"{overlap_html}"
            "</div>"
            f"{title_html}"
            "<div style='margin-top:10px;'>"
            "<div style='width:100%;height:5px;background:#e2e8f0;border-radius:999px;overflow:hidden;'>"
            f"<div style='width:{width_pct:.1f}%;height:100%;background:{accent_color};border-radius:999px;'></div>"
            "</div>"
            "<div style='display:flex;justify-content:space-between;align-items:center;"
            "margin-top:7px;font-size:12px;color:#334155 !important;'>"
            f"<span style='color:#334155 !important;'>{score_label}: "
            f"<strong style='color:#0f172a !important;'>{score:.4f}</strong></span>"
            f"<span style='color:#475569 !important;max-width:55%;overflow:hidden;"
            f"text-overflow:ellipsis;white-space:nowrap;'>{sumber}</span>"
            "</div>"
            "</div>"
            "</div>"
        )

    header = (
        "<div style='background:#ffffff;border:1px solid #cbd5e1;"
        f"border-top:3px solid {accent_color};border-radius:10px;"
        "padding:10px 14px;margin-bottom:10px;display:flex;"
        "justify-content:space-between;align-items:baseline;'>"
        f"<span style='color:#0f172a !important;font-weight:700;font-size:15px;'>{title}</span>"
        f"<span style='color:#475569 !important;font-size:12px;font-weight:500;'>{subtitle}</span>"
        "</div>"
    )
    return f"<div style='min-width:0;'>{header}{''.join(cards)}</div>"


def render_meta_bar(items: list[tuple[str, str]]) -> str:
    pills = "".join(
        "<div style='background:#ffffff;border:1px solid #cbd5e1;border-radius:8px;"
        "padding:7px 12px;font-size:13px;color:#334155 !important;'>"
        f"{label}: <strong style='color:#0f172a !important;'>{val}</strong></div>"
        for label, val in items
    )
    return (
        "<div style='display:flex;flex-wrap:wrap;gap:8px;margin:6px 0 12px 0;'>"
        f"{pills}</div>"
    )


def cari_berita(query: str, metode: str, top_k: int):
    if not query or not query.strip():
        notice = (
            "<div style='background:#fffbeb;border:1px solid #fde68a;color:#92400e !important;"
            "padding:12px 16px;border-radius:8px;font-size:14px;'>"
            "Masukkan kata kunci pencarian atau pilih salah satu contoh kueri di bawah.</div>"
        )
        return "", notice

    top_k = int(top_k)
    t0 = time.perf_counter()

    if metode == "BM25 (Leksikal)":
        res = engine.search_bm25(query, top_k=top_k, return_scores=True)
        ms = (time.perf_counter() - t0) * 1000.0
        meta = render_meta_bar([("Metode", "BM25Okapi"), ("Hasil", f"{len(res)} berita"), ("Waktu", f"{ms:.1f} ms")])
        body = render_column("BM25", "Leksikal", res, "Skor", "score", "#2563eb", "#dbeafe", "#1e40af")
        return meta, f"<div style='display:grid;grid-template-columns:1fr;gap:14px;'>{body}</div>"

    if metode == "Dense (Semantik)":
        res = engine.search_dense(query, top_k=top_k, return_scores=True)
        ms = (time.perf_counter() - t0) * 1000.0
        meta = render_meta_bar([("Metode", "MiniLM-L12-v2"), ("Hasil", f"{len(res)} berita"), ("Waktu", f"{ms:.1f} ms")])
        body = render_column("Dense Retrieval", "Semantik", res, "Cosine", "score", "#7c3aed", "#ede9fe", "#5b21b6")
        return meta, f"<div style='display:grid;grid-template-columns:1fr;gap:14px;'>{body}</div>"

    if metode == "Hybrid (RRF)":
        bm25_idx = engine.search_bm25(query, top_k=50)
        dense_idx = engine.search_dense(query, top_k=50)
        res = engine.reciprocal_rank_fusion(bm25_idx, dense_idx, k=60, top_k=top_k)
        ms = (time.perf_counter() - t0) * 1000.0
        meta = render_meta_bar([("Metode", "RRF (k=60)"), ("Hasil", f"{len(res)} berita"), ("Waktu", f"{ms:.1f} ms")])
        body = render_column("Hybrid RRF", "BM25 + Dense", res, "RRF", "rrf_score", "#059669", "#d1fae5", "#065f46")
        return meta, f"<div style='display:grid;grid-template-columns:1fr;gap:14px;'>{body}</div>"

    hasil = engine.search_all(query, top_k=top_k, pool_k=50, rrf_k=60)
    ms = (time.perf_counter() - t0) * 1000.0
    overlap_ids = {x["id"] for x in hasil["bm25"]} & {x["id"] for x in hasil["dense"]}
    meta = render_meta_bar([
        ("Mode", "Side-by-Side"),
        ("Top-K", f"{top_k} / model"),
        ("Irisan BM25 & Dense", f"{len(overlap_ids)} dokumen"),
        ("Total Waktu", f"{ms:.1f} ms"),
    ])
    col1 = render_column("BM25", "Leksikal", hasil["bm25"], "Skor", "score", "#2563eb", "#dbeafe", "#1e40af", overlap_ids)
    col2 = render_column("Dense Retrieval", "Semantik", hasil["dense"], "Cosine", "score", "#7c3aed", "#ede9fe", "#5b21b6", overlap_ids)
    col3 = render_column("Hybrid RRF", "BM25 + Dense", hasil["rrf"], "RRF", "rrf_score", "#059669", "#d1fae5", "#065f46", overlap_ids)
    grid = (
        "<div style='display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px;align-items:start;'>"
        f"{col1}{col2}{col3}</div>"
    )
    return meta, grid


def jalankan_evaluasi(top_k_eval: int, exclude_empty: bool):
    top_k_eval = int(top_k_eval)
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

    fig, ax = plt.subplots(figsize=(7.5, 3.4), dpi=120)
    methods = list(summary.keys())
    x = np.arange(len(methods))
    w = 0.24

    mrr_vals = [summary[m]["MRR"] for m in methods]
    map_vals = [summary[m]["MAP"] for m in methods]
    p5_vals = [summary[m]["P@5"] for m in methods]

    b1 = ax.bar(x - w, mrr_vals, w, label=f"MRR@{top_k_eval}", color="#2563eb")
    b2 = ax.bar(x, map_vals, w, label=f"MAP@{top_k_eval}", color="#7c3aed")
    b3 = ax.bar(x + w, p5_vals, w, label="P@5", color="#059669")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
                color="#334155",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(methods, fontsize=10, fontweight="bold", color="#0f172a")
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Skor Metrik", fontsize=9, color="#334155")
    ax.set_title("Perbandingan Efektivitas Retrieval (BM25 vs Dense vs RRF)", fontsize=11, fontweight="bold", color="#0f172a", pad=10)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, ncol=3, loc="upper right", fontsize=9)
    fig.tight_layout()

    return fig, df_summary, df_detail


HEADER_HTML = f"""
<div style="padding:18px 22px;background:#ffffff;border:1px solid #cbd5e1;border-radius:12px;margin-bottom:8px;">
  <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;">
    <div>
      <h1 style="margin:0;font-size:22px;font-weight:700;color:#0f172a !important;letter-spacing:-0.01em;">
        Mesin Pencari Berita Antaranews
      </h1>
      <p style="margin:4px 0 0 0;font-size:14px;color:#334155 !important;">
        Perbandingan baseline leksikal <b style="color:#1d4ed8 !important;">BM25</b>,
        semantik <b style="color:#6d28d9 !important;">Dense Retrieval</b>,
        dan <b style="color:#047857 !important;">Hybrid RRF</b>.
      </p>
    </div>
    <div style="display:flex;gap:8px;flex-wrap:wrap;">
      <span style="background:#f1f5f9;color:#0f172a !important;padding:4px 10px;border-radius:999px;font-size:12px;font-weight:600;">
        {len(engine.df_korpus)} Dokumen
      </span>
      <span style="background:#ede9fe;color:#5b21b6 !important;padding:4px 10px;border-radius:999px;font-size:12px;font-weight:600;">
        MiniLM-L12-v2
      </span>
      <span style="background:#d1fae5;color:#065f46 !important;padding:4px 10px;border-radius:999px;font-size:12px;font-weight:600;">
        RRF k=60
      </span>
    </div>
  </div>
</div>
"""

with gr.Blocks(
    title="Mesin Pencari Berita Antaranews",
    theme=gr.themes.Soft(primary_hue="blue", neutral_hue="slate"),
) as demo:
    gr.HTML(HEADER_HTML)

    with gr.Tab("Pencarian"):
        with gr.Row():
            query_in = gr.Textbox(
                show_label=False,
                placeholder="Cari berita... (contoh: ekonomi digital, inflasi pangan, energi terbarukan)",
                scale=5,
                container=False,
            )
            btn_search = gr.Button("Cari", variant="primary", scale=1)

        with gr.Row():
            metode_in = gr.Radio(
                choices=[
                    "Side-by-Side (Semua)",
                    "BM25 (Leksikal)",
                    "Dense (Semantik)",
                    "Hybrid (RRF)",
                ],
                value="Side-by-Side (Semua)",
                label="Metode Pencarian",
                scale=3,
            )
            topk_in = gr.Slider(1, 10, value=5, step=1, label="Jumlah Hasil (Top-K)", scale=1)

        gr.Examples(
            examples=[
                ["kecerdasan buatan dan transformasi digital umkm"],
                ["ekonomi digital"],
                ["energi terbarukan"],
                ["timnas sepak bola"],
                ["inflasi pangan"],
            ],
            inputs=[query_in],
            label="Contoh Kueri",
        )

        out_meta = gr.HTML()
        out_results = gr.HTML()

        btn_search.click(cari_berita, inputs=[query_in, metode_in, topk_in], outputs=[out_meta, out_results])
        query_in.submit(cari_berita, inputs=[query_in, metode_in, topk_in], outputs=[out_meta, out_results])

    with gr.Tab("Evaluasi MRR & MAP"):
        gr.Markdown(
            "Pengujian performa **BM25**, **Dense Retrieval**, dan **Hybrid RRF** menggunakan "
            "*ground truth* pada `relevance_judgement_1000.json`."
        )
        with gr.Row():
            eval_k = gr.Slider(5, 30, value=20, step=5, label="Cutoff Evaluasi (@K)", scale=2)
            exclude_cb = gr.Checkbox(
                value=True,
                label="Kecualikan kueri kosong di JSON",
                scale=2,
            )
            btn_eval = gr.Button("Jalankan Evaluasi", variant="primary", scale=1)

        out_plot = gr.Plot(label="Grafik Perbandingan Metrik")
        out_summary = gr.Dataframe(label="Ringkasan MRR, MAP & Precision@5")
        out_detail = gr.Dataframe(label="Rincian RR & AP per Kueri")

        btn_eval.click(
            jalankan_evaluasi,
            inputs=[eval_k, exclude_cb],
            outputs=[out_plot, out_summary, out_detail],
        )


if __name__ == "__main__":
    demo.launch(share=True)