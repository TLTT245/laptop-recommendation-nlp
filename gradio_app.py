import gradio as gr
import pandas as pd

from recommender import LaptopRecommender

CSV_PATH = "data/dataset.xlsx"

recommender = LaptopRecommender(CSV_PATH, top_k=5)

# ──────────────────────────────────────────────
# Custom CSS
# ──────────────────────────────────────────────
CUSTOM_CSS = """
/* ── Root & body ── */
.gradio-container {
    font-family:'Inter','Segoe UI',sans-serif !important;
    background:#0f172a !important;
    max-width:1300px !important;
}

/* ── Header banner ── */
.header-banner {
     background: linear-gradient(
        135deg,
        #1e293b,
        #0f172a,
        #2563eb
    );
    box-shadow: 0 10px 30px rgba(0,0,0,.35);
    border-radius: 16px;
    padding: 32px 40px;
    margin-bottom: 24px;
    display: flex;
    align-items: center;
    gap: 20px;
}
.header-banner h1 {
    color: #ffffff !important;
    font-size: 26px !important;
    font-weight: 700 !important;
    margin: 0 !important;
    letter-spacing: -0.3px;
}
.header-banner p {
    color: #94a3b8 !important;
    font-size: 14px !important;
    margin: 4px 0 0 0 !important;
}

/* ── Pipeline stages ── */
.pipeline-row {
    display: flex;
    gap: 4px;
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 12px 16px;
    margin-bottom: 20px;
    overflow-x: auto;
}
.pipeline-stage {
    display: flex;
    align-items: center;
    gap: 6px;
    padding: 6px 14px;
    border-radius: 8px;
    font-size: 12px;
    font-weight: 600;
    white-space: nowrap;
    background: #f1f5f9;
    color: #64748b;
}
.pipeline-stage.active { background: #dbeafe; color: #1d4ed8; }
.pipeline-stage span.dot {
    width: 6px; height: 6px;
    border-radius: 50%;
    background: currentColor;
    display: inline-block;
}

/* ── Search box ── */
#query-input textarea {
    border-radius: 12px !important;
    border: 1.5px solid #e2e8f0 !important;
    font-size: 15px !important;
    padding: 14px 16px !important;
    background: #ffffff !important;
    color: #1e293b !important;
    caret-color: #1e293b !important;
    transition: border-color 0.2s !important;
    box-shadow: 0 1px 3px rgba(0,0,0,0.06) !important;
}
#query-input textarea::placeholder {
    color: #94a3b8 !important;
    opacity: 1 !important;
}
#query-input textarea:focus {
    border-color: #3b82f6 !important;
    box-shadow: 0 0 0 3px rgba(59,130,246,0.12) !important;
    color: #1e293b !important;
}

/* ── Search button ── */
#search-btn {
    background: linear-gradient(135deg, #3b82f6, #2563eb) !important;
    border: none !important;
    border-radius: 12px !important;
    font-weight: 600 !important;
    font-size: 15px !important;
    padding: 0 28px !important;
    color: white !important;
    min-height: 52px !important;
    box-shadow: 0 4px 12px rgba(59,130,246,0.35) !important;
    transition: all 0.2s !important;
}
#search-btn:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 6px 16px rgba(59,130,246,0.45) !important;
}
#search-btn:active { transform: translateY(0) !important; }

/* ── Panel cards ── */
.panel-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 14px;
    overflow: hidden;
}
.panel-card .label {
    font-size: 13px !important;
    font-weight: 600 !important;
    color: #374151 !important;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    padding: 10px 16px 8px !important;
    background: #f8fafc;
    border-bottom: 1px solid #e2e8f0;
}

/* ── Textbox styling ── */
.gr-textbox textarea, .gr-textbox .wrap {
    border-radius: 12px !important;
    border: 1px solid #e2e8f0 !important;
    font-size: 13px !important;
    font-family: 'JetBrains Mono', 'Fira Code', monospace !important;
    background: #fafafa !important;
    color: #1e293b !important;
    line-height: 1.7 !important;
    padding: 12px 14px !important;
}

/* ── Section labels ── */
.gr-textbox label span,
.gr-dataframe label span {
    font-size: 13px !important;
    font-weight: 600 !important;
    color: #374151 !important;
    letter-spacing: 0.03em !important;
}

/* ── Dataframe table ── */
.gr-dataframe table {
    border-radius: 12px !important;
    overflow: hidden !important;
    border: 1px solid #e2e8f0 !important;
    font-size: 13px !important;
}
.gr-dataframe thead tr {
    background: #f1f5f9 !important;
}
.gr-dataframe thead th {
    font-weight: 600 !important;
    color: #374151 !important;
    font-size: 12px !important;
    text-transform: uppercase !important;
    letter-spacing: 0.05em !important;
    padding: 10px 14px !important;
}
.gr-dataframe tbody tr:hover {
    background: #f0f9ff !important;
}
.gr-dataframe tbody td {
    padding: 10px 14px !important;
    color: #1e293b !important;
    border-bottom: 1px solid #f1f5f9 !important;
}

/* ── Section divider labels ── */
.section-label {
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #94a3b8;
    padding: 4px 0 8px 2px;
}

/* ── Accordion / tabs ── */
.gr-accordion {
    border-radius: 12px !important;
    border: 1px solid #e2e8f0 !important;
    overflow: hidden !important;
}

/* ── Tabs ── */
.gr-tab-nav button {
    font-size: 13px !important;
    font-weight: 600 !important;
    color: #64748b !important;
}
.gr-tab-nav button.selected {
    color: #3b82f6 !important;
    border-bottom-color: #3b82f6 !important;
}

/* ── Responsive ── */
@media (max-width: 768px) {
    .gradio-container { padding: 12px !important; }
    .header-banner { padding: 20px !important; }
    .header-banner h1 { font-size: 20px !important; }
}
"""
HEADER_HTML = """
<div class="header-banner">
    <div style="font-size:55px">🤖</div>

    <div>
        <h1>AI Laptop Recommendation System</h1>

        <p>
            NLP • NER • Intent Detection • Domain Reasoning •
            Semantic Search • Hybrid Ranking • Explainable AI
        </p>
    </div>
</div>

<div class="pipeline-row">

    <div class="pipeline-stage">
        <span class="dot"></span> Stage 1: Preprocessing
    </div>

    <div class="pipeline-stage">
        <span class="dot"></span> Stage 2: NER
    </div>

    <div class="pipeline-stage">
        <span class="dot"></span> Stage 3: Intent
    </div>

    <div class="pipeline-stage">
        <span class="dot"></span> Stage 4: Reasoning
    </div>

    <div class="pipeline-stage">
        <span class="dot"></span> Stage 5: Retrieval
    </div>

    <div class="pipeline-stage">
        <span class="dot"></span> Stage 6: Ranking
    </div>

    <div class="pipeline-stage active">
        <span class="dot"></span> Stage 7: Explainability
    </div>

</div>
"""

EXAMPLE_QUERIES = []


# ──────────────────────────────────────────────
# Core function
# ──────────────────────────────────────────────
def search_laptop(query: str):
    if not query or not query.strip():
        empty = "—"
        return empty, empty, empty, pd.DataFrame(columns=["Rank","Laptop","Price","Score"]), empty

    preprocessed = recommender.stage1.process(query)
    ner, intent   = recommender.stage2.extract(preprocessed)
    sc            = recommender.stage3.reason(ner, intent)
    results       = recommender.recommend(query)

    def fmt(v):
        return str(v) if v not in (None, "", "None") else "—"

    ner_info = (
        f"{'Budget min':<18}: {fmt(ner.budget_min)}\n"
        f"{'Budget max':<18}: {fmt(ner.budget_max)}\n"
        f"{'RAM':<18}: {fmt(ner.ram_gb)} GB\n"
        f"{'SSD':<18}: {fmt(ner.storage_gb)} GB\n"
        f"{'Brand':<18}: {fmt(ner.brand)}\n"
        f"{'CPU series':<18}: {fmt(ner.cpu_series)}\n"
        f"{'GPU':<18}: {fmt(ner.gpu_keyword)}\n"
        f"{'OS':<18}: {fmt(ner.os_keyword)}\n"
        f"{'Use case':<18}: {fmt(ner.use_case)}\n"
        f"{'Refresh rate':<18}: {fmt(ner.refresh_rate)} Hz"
    )

    intent_info = (
        f"{'Primary intent':<20}: {fmt(intent.primary)}\n"
        f"{'Secondary':<20}: {fmt(intent.secondary)}\n"
        f"{'Price sensitive':<20}: {'✅ Yes' if intent.price_sensitive else '❌ No'}\n"
        f"{'Performance':<20}: {'✅ Yes' if intent.performance_focused else '❌ No'}\n"
        f"{'Portability':<20}: {'✅ Yes' if intent.portability_focused else '❌ No'}\n"
        f"{'Battery':<20}: {'✅ Yes' if intent.battery_focused else '❌ No'}"
    )

    weights_str = ""
    if sc.weights:
        weights_str = "\n" + "\n".join(
            f"  {'  '+k:<20}: {v:.2f}" for k, v in sc.weights.items()
        )

    reasoning = (
        f"{'Min RAM':<22}: {fmt(sc.min_ram)} GB\n"
        f"{'Min SSD':<22}: {fmt(sc.min_storage)} GB\n"
        f"{'Discrete GPU':<22}: {'✅ Required' if sc.require_discrete_gpu else '❌ Not required'}\n"
        f"{'High refresh rate':<22}: {'✅ Required' if sc.require_high_refresh else '❌ Not required'}\n"
        f"{'Min battery':<22}: {fmt(sc.min_battery_wh)} Wh\n"
        f"\n── Scoring weights ──{weights_str}"
    )

    rows = []
    explain_parts = []
    for item in results:
        price_fmt = f"{int(item['price']):,} đ" if item.get("price") else "—"
        rows.append([
            f"#{item['rank']}",
            item.get("name", "—"),
            price_fmt,
            round(item.get("final_score", 0), 4),
        ])
        if item.get("explanation"):
            explain_parts.append(
                f"{'─'*60}\n"
                f"#{item['rank']}  {item.get('name','—')}\n"
                f"{'─'*60}\n"
                f"{item['explanation'].strip()}"
            )

    df = pd.DataFrame(rows, columns=["Rank", "Laptop", "Price", "Score"])
    explain_text = "\n\n".join(explain_parts) if explain_parts else "—"

    return ner_info, intent_info, reasoning, df, explain_text


# ──────────────────────────────────────────────
# UI
# ──────────────────────────────────────────────
with gr.Blocks(css=CUSTOM_CSS, title="💻 Laptop Recommender") as demo:

    gr.HTML(HEADER_HTML)

    # ── Search row ──
    with gr.Row(equal_height=True):
        query_input = gr.Textbox(
            label="",
            placeholder="Nhập yêu cầu, ví dụ: Laptop gaming RTX 4060 dưới 30 triệu RAM 16GB...",
            lines=1,
            max_lines=2,
            elem_id="query-input",
            scale=5,
        )
        search_btn = gr.Button(
            "🚀  Tìm Laptop",
            variant="primary",
            elem_id="search-btn",
            scale=1,
        )

    # ── Example queries ──
    gr.Examples(
        examples=[[q] for q in EXAMPLE_QUERIES],
        inputs=query_input,
        label="💡 Gợi ý câu hỏi",
    )

    gr.HTML("<div style='height:4px'></div>")

    # ── Stage outputs ──
    with gr.Tabs():

        # Tab 1: NLP Analysis
        with gr.Tab("🧠  NLP Analysis"):
            with gr.Row():
                ner_box = gr.Textbox(
                    label="📍 NER — Named Entity Recognition",
                    lines=12,
                    interactive=False,
                )
                intent_box = gr.Textbox(
                    label="🎯 Intent Detection",
                    lines=12,
                    interactive=False,
                )
                reasoning_box = gr.Textbox(
                    label="⚙️ Domain Reasoning",
                    lines=12,
                    interactive=False,
                )

        # Tab 2: Results
        with gr.Tab("📊  Kết quả gợi ý"):
            result_table = gr.Dataframe(
                label="🏆 Top Recommendations",
                headers=["Rank", "Laptop", "Price", "Score"],
                interactive=False,
                wrap=True,
            )

        # Tab 3: Explainability
        with gr.Tab("💬  Explainability"):
            explain_box = gr.Textbox(
                label="🔍 Lý do gợi ý (Explainable AI)",
                lines=22,
                interactive=False,
            )

    # ── Footer ──
    gr.HTML("""
    <div style="text-align:center;padding:20px 0 8px;color:#94a3b8;font-size:12px">
      NLP Pipeline · PhoBERT + SimCSE Vietnamese · BM25 + Semantic Search · Scoring & Ranking
    </div>
    """)

    # ── Event binding ──
    search_btn.click(
        fn=search_laptop,
        inputs=query_input,
        outputs=[ner_box, intent_box, reasoning_box, result_table, explain_box],
    )
    query_input.submit(
        fn=search_laptop,
        inputs=query_input,
        outputs=[ner_box, intent_box, reasoning_box, result_table, explain_box],
    )

if __name__ == "__main__":
    demo.launch(share=True)