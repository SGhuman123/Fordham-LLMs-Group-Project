from pathlib import Path
from datetime import datetime
import hashlib
import io
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from earnings_analyst.engine import AnalystEngine, SupermarketCorpus


st.set_page_config(page_title="AI Earnings Call Analyst", layout="wide")
st.title("AI Earnings Call Analyst (Supermarket Sector)")
st.caption("RAG-style QA for ACI, COST, KR, TGT, WMT with comparison mode and citations.")

for key_name in ["OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GOOGLE_API_KEY", "FRED_API"]:
    if key_name in st.secrets and st.secrets[key_name]:
        os.environ[key_name] = st.secrets[key_name]

data_root = Path("Supermarket Datas")
ticker_options = sorted([d.name for d in data_root.iterdir() if d.is_dir()])

provider_to_models = {
    "openai": ["gpt-4o-mini", "gpt-4o"],
    "anthropic": ["claude-sonnet-4-20250514", "claude-3-5-haiku-latest", "claude-3-5-sonnet-latest"],
    "google": ["gemini-2.0-flash", "gemini-1.5-flash", "gemini-1.5-pro"],
}


@st.cache_data(show_spinner=False, ttl=300)
def get_google_available_models() -> list[str]:
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        return provider_to_models["google"]
    try:
        import google.generativeai as genai  # type: ignore[import-not-found]

        genai.configure(api_key=api_key)
        models: list[str] = []
        for m in genai.list_models():
            methods = set(getattr(m, "supported_generation_methods", []) or [])
            if "generateContent" not in methods:
                continue
            name = getattr(m, "name", "")
            if not name:
                continue
            clean_name = name.replace("models/", "")
            # Skip legacy/deprecated aliases often returned by list_models.
            lowered = clean_name.lower()
            if any(x in lowered for x in ["-lite-001", "deprecated", "vision-preview", "001"]):
                continue
            models.append(clean_name)
        models = sorted(set(models))
        preferred = [m for m in ["gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.0-flash", "gemini-1.5-pro"] if m in models]
        return (preferred + [m for m in models if m not in preferred]) or provider_to_models["google"]
    except Exception:
        return provider_to_models["google"]


@st.cache_data(show_spinner=False, ttl=300)
def get_anthropic_available_models() -> list[str]:
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        return provider_to_models["anthropic"]
    try:
        import anthropic  # type: ignore[import-not-found]

        client = anthropic.Anthropic(api_key=api_key)
        model_names: list[str] = []
        page = client.models.list(limit=100)
        for m in page.data:
            model_id = getattr(m, "id", "")
            if model_id:
                model_names.append(model_id)
        model_names = sorted(set(model_names))
        return model_names or provider_to_models["anthropic"]
    except Exception:
        return provider_to_models["anthropic"]


@st.cache_resource(show_spinner=False)
def get_cached_engine(
    selected_tickers_key: tuple[str, ...],
    doc_types_key: tuple[str, ...],
    max_files_per_doc_type: int,
    upload_paths_key: tuple[str, ...],
) -> AnalystEngine:
    corpus = SupermarketCorpus(data_root=data_root)
    corpus.build(
        tickers=list(selected_tickers_key),
        doc_types=list(doc_types_key),
        max_files_per_doc_type=max_files_per_doc_type,
        extra_pdf_paths=list(upload_paths_key),
    )
    return AnalystEngine(corpus)


def persist_uploaded_files(uploaded_files) -> list[str]:
    upload_dir = Path(".user_uploads")
    upload_dir.mkdir(exist_ok=True)
    stored_paths: list[str] = []
    for f in uploaded_files:
        content = f.getvalue()
        digest = hashlib.sha1(content).hexdigest()[:12]
        out_path = upload_dir / f"{digest}_{f.name.replace('/', '_')}"
        if not out_path.exists():
            out_path.write_bytes(content)
        stored_paths.append(str(out_path))
    return stored_paths


def build_report_markdown(chat_history: list[dict], selected_tickers: list[str], provider: str, model: str) -> str:
    lines: list[str] = []
    lines.append("# AI Earnings Call Analyst Report")
    lines.append("")
    lines.append(f"- Tickers: {', '.join(selected_tickers)}")
    lines.append(f"- Provider: {provider}")
    lines.append(f"- Model: {model}")
    lines.append("")
    for msg in chat_history:
        role = msg.get("role", "unknown").upper()
        content = msg.get("content", "")
        lines.append(f"## {role}")
        lines.append(content)
        lines.append("")
        if role == "ASSISTANT" and msg.get("citations"):
            lines.append("### Citations")
            for c in msg["citations"]:
                lines.append(f"- {c.get('ticker', '')} | {c.get('doc_type', '')} | {c.get('source', '')}")
            lines.append("")
    return "\n".join(lines)


def strip_markdown_tokens(text: str) -> str:
    cleaned = text or ""
    cleaned = cleaned.replace("**", "").replace("__", "")
    cleaned = cleaned.replace("*", "").replace("_", "")
    cleaned = cleaned.replace("`", "")
    cleaned = cleaned.replace("~~", "")
    return cleaned


def infer_effective_tickers(
    question: str,
    selected_tickers: list[str],
    all_tickers: list[str],
    chat_history: list[dict],
) -> list[str]:
    q = question.upper()
    q_lower = question.lower()
    company_name_to_ticker = {
        "WALMART": "WMT",
        "COSTCO": "COST",
        "KROGER": "KR",
        "TARGET": "TGT",
        "ALBERTSONS": "ACI",
    }

    # If the user clearly asks for sector/database-wide comparison,
    # keep full selected scope instead of inheriting last single-ticker context.
    multi_company_terms = [
        "which company",
        "across companies",
        "across the companies",
        "in the database",
        "most at risk",
        "compare across",
        "peer",
        "sector",
        "all companies",
    ]
    if any(term in q_lower for term in multi_company_terms):
        return selected_tickers

    mentioned_symbols = [t for t in all_tickers if t in q]
    mentioned_names = [ticker for name, ticker in company_name_to_ticker.items() if name in q]
    mentioned = sorted(set(mentioned_symbols + mentioned_names))

    if mentioned:
        return [t for t in selected_tickers if t in mentioned] or mentioned

    # For follow-up questions with no explicit ticker mention, keep prior scope.
    if chat_history:
        for msg in reversed(chat_history):
            prior = msg.get("effective_tickers")
            if prior:
                return prior
    return selected_tickers


def filter_by_time_horizon(chart_df: pd.DataFrame, months: int) -> pd.DataFrame:
    if chart_df.empty or "date" not in chart_df.columns or months >= 36:
        return chart_df
    temp = chart_df.copy()
    temp["date"] = pd.to_datetime(temp["date"], errors="coerce")
    temp = temp.dropna(subset=["date"])
    if temp.empty:
        return chart_df
    max_date = temp["date"].max()
    cutoff = max_date - pd.Timedelta(days=30 * months)
    temp = temp[temp["date"] >= cutoff].copy()
    temp["date"] = temp["date"].dt.strftime("%Y-%m-%d")
    return temp if not temp.empty else chart_df


def chart_png_bytes(chart_df: pd.DataFrame, chart_type: str, metric_name: str) -> bytes:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    plot_df = chart_df.copy()
    plot_df["date"] = pd.to_datetime(plot_df["date"], errors="coerce")
    plot_df = plot_df.dropna(subset=["date"]).sort_values("date")
    if plot_df.empty:
        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight", dpi=150)
        plt.close(fig)
        return buf.getvalue()

    if chart_type == "line":
        for ticker, g in plot_df.groupby("ticker"):
            ax.plot(g["date"], g["value"], marker="o", label=ticker)
    elif chart_type == "bar":
        # Avoid pandas PeriodIndex plotting issues by drawing grouped bars manually.
        pivot = (
            plot_df.assign(date_str=plot_df["date"].dt.strftime("%Y-%m-%d"))
            .pivot_table(index="date_str", columns="ticker", values="value", aggfunc="mean")
            .fillna(0)
        )
        x_labels = list(pivot.index)
        x = np.arange(len(x_labels))
        n_series = max(1, len(pivot.columns))
        bar_width = 0.8 / n_series
        for i, ticker in enumerate(pivot.columns):
            ax.bar(x + (i - (n_series - 1) / 2) * bar_width, pivot[ticker].values, width=bar_width, label=str(ticker))
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels, rotation=45, ha="right")
    else:
        latest = plot_df.sort_values("date").groupby("ticker", as_index=False).tail(1)
        ax.pie(latest["value"], labels=latest["ticker"], autopct="%1.1f%%")

    ax.set_title(metric_name)
    ax.legend(loc="best")
    ax.set_xlabel("Date")
    ax.set_ylabel("Value")
    fig.autofmt_xdate()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=150)
    plt.close(fig)
    return buf.getvalue()


def build_word_report_bytes(
    chat_history: list[dict],
    selected_tickers: list[str],
    provider: str,
    model: str,
    chart_payloads: list[tuple[str, pd.DataFrame]],
    chart_type: str,
) -> bytes:
    from docx import Document  # type: ignore[import-not-found]
    from docx.shared import Inches  # type: ignore[import-not-found]

    doc = Document()
    doc.add_heading("AI Earnings Call Analyst Report", level=1)
    doc.add_paragraph(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    doc.add_paragraph(f"Tickers: {', '.join(selected_tickers)}")
    doc.add_paragraph(f"Provider/Model: {provider} / {model}")

    for msg in chat_history:
        role = msg.get("role", "unknown").upper()
        doc.add_heading(role, level=2)
        doc.add_paragraph(strip_markdown_tokens(msg.get("content", "")))
        for c in msg.get("citations", []):
            doc.add_paragraph(
                f"- {c.get('ticker', '')} | {c.get('doc_type', '')} | {c.get('source', '')}",
                style="List Bullet",
            )

    if chart_payloads:
        doc.add_heading("Charts", level=2)
        for metric_name, df in chart_payloads:
            doc.add_heading(metric_name, level=3)
            img_bytes = chart_png_bytes(df, chart_type=chart_type, metric_name=metric_name)
            doc.add_picture(io.BytesIO(img_bytes), width=Inches(6.5))

    out = io.BytesIO()
    doc.save(out)
    return out.getvalue()


def build_pdf_report_bytes(
    chat_history: list[dict],
    selected_tickers: list[str],
    provider: str,
    model: str,
    chart_payloads: list[tuple[str, pd.DataFrame]],
    chart_type: str,
) -> bytes:
    from reportlab.lib.pagesizes import letter  # type: ignore[import-not-found]
    from reportlab.lib.utils import ImageReader  # type: ignore[import-not-found]
    from reportlab.pdfgen import canvas  # type: ignore[import-not-found]

    out = io.BytesIO()
    c = canvas.Canvas(out, pagesize=letter)
    width, height = letter
    y = height - 40

    def line(text: str, step: int = 14):
        nonlocal y
        c.drawString(40, y, text[:130])
        y -= step
        if y < 60:
            c.showPage()
            y = height - 40

    line("AI Earnings Call Analyst Report", 18)
    line(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    line(f"Tickers: {', '.join(selected_tickers)}")
    line(f"Provider/Model: {provider} / {model}", 18)

    for msg in chat_history:
        line(msg.get("role", "unknown").upper(), 16)
        for segment in strip_markdown_tokens(msg.get("content", "") or "").split("\n"):
            line(segment)
        y -= 6

    for metric_name, df in chart_payloads:
        if y < 280:
            c.showPage()
            y = height - 40
        line(f"Chart: {metric_name}", 16)
        img_bytes = chart_png_bytes(df, chart_type=chart_type, metric_name=metric_name)
        c.drawImage(ImageReader(io.BytesIO(img_bytes)), 40, y - 230, width=520, height=220, preserveAspectRatio=True)
        y -= 250

    c.save()
    return out.getvalue()


def build_chart_payloads_for_message(msg: dict, time_horizon_months: int) -> list[tuple[str, pd.DataFrame]]:
    payloads: list[tuple[str, pd.DataFrame]] = []
    if msg.get("metric_charts"):
        for metric_name, rows in msg["metric_charts"].items():
            df = filter_by_time_horizon(pd.DataFrame(rows), time_horizon_months)
            if not df.empty:
                payloads.append((metric_name, df))
    elif msg.get("chart_rows"):
        df = filter_by_time_horizon(pd.DataFrame(msg["chart_rows"]), time_horizon_months)
        if not df.empty:
            payloads.append((str(msg.get("chart_metric", "Metric")), df))
    return payloads


def render_metric_chart(chart_df: pd.DataFrame, chart_type: str, metric_name: str) -> None:
    pie_ok_terms = ["breakdown", "mix", "composition", "share", "segment"]
    safe_chart_type = chart_type
    if chart_type == "pie" and not any(t in metric_name.lower() for t in pie_ok_terms):
        safe_chart_type = "bar"
        st.caption("Pie is not ideal for this metric; showing bar chart instead.")

    if safe_chart_type == "line":
        st.line_chart(chart_df, x="date", y="value", color="ticker")
        return
    if safe_chart_type == "bar":
        st.vega_lite_chart(
            chart_df,
            {
                "mark": {"type": "bar", "tooltip": True},
                "encoding": {
                    "x": {"field": "date", "type": "ordinal", "title": "Date"},
                    "xOffset": {"field": "ticker"},
                    "y": {"field": "value", "type": "quantitative", "title": metric_name},
                    "color": {"field": "ticker", "type": "nominal"},
                },
            },
            use_container_width=True,
        )
        return
    pie_df = chart_df.sort_values("date").groupby("ticker", as_index=False).tail(1)[["ticker", "value"]]
    st.caption("Pie uses latest available value per ticker.")
    st.vega_lite_chart(
        pie_df,
        {
            "mark": {"type": "arc", "tooltip": True},
            "encoding": {
                "theta": {"field": "value", "type": "quantitative"},
                "color": {"field": "ticker", "type": "nominal"},
            },
        },
    )


def render_all_chart_types(chart_df: pd.DataFrame, metric_name: str) -> None:
    st.markdown(f"**Line Chart: {metric_name}**")
    render_metric_chart(chart_df, "line", metric_name)
    st.markdown(f"**Bar Chart: {metric_name}**")
    render_metric_chart(chart_df, "bar", metric_name)
    st.markdown(f"**Pie Chart: {metric_name}**")
    render_metric_chart(chart_df, "pie", metric_name)


with st.sidebar:
    st.header("Configuration")
    defaults = {
        "provider": "anthropic",
        "model": "claude-sonnet-4-20250514",
        "selected_tickers": ["WMT", "KR", "ACI", "COST", "TGT"],
        "doc_types": ["Earnings Call", "Quarterly Report", "Annual Filling"],
        "top_k": 20,
        "max_files_per_doc_type": 8,
        "time_horizon_months": 36,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    provider = st.selectbox("LLM Provider", options=["openai", "anthropic", "google"], key="provider")
    if provider == "google":
        model_options = get_google_available_models()
    elif provider == "anthropic":
        model_options = get_anthropic_available_models()
    else:
        model_options = provider_to_models[provider]
    if st.session_state.get("model") not in model_options:
        st.session_state["model"] = model_options[0]
    model = st.selectbox("Model", options=model_options, key="model")
    selected_tickers = st.multiselect("Tickers", options=ticker_options, key="selected_tickers")
    doc_types = st.multiselect(
        "Document types",
        options=["Annual Filling", "Earnings Call", "Quarterly Report"],
        key="doc_types",
    )
    top_k = st.slider("Top chunks", min_value=3, max_value=20, key="top_k")
    max_files_per_doc_type = st.slider("Recent files per doc type", min_value=1, max_value=8, key="max_files_per_doc_type")
    use_conversation_memory = st.toggle("Conversation memory", value=True)
    include_live_data = st.toggle("Include live data (Yahoo/FRED)", value=True)
    auto_graph_metrics = st.toggle("Auto-chart metric questions", value=True)
    chart_type = st.selectbox("Chart type", options=["line", "bar", "pie"], index=0)
    show_all_chart_types = st.toggle("Show all chart types per metric", value=False)
    time_horizon_months = st.slider("Time horizon (months)", min_value=1, max_value=36, key="time_horizon_months")
    uploaded_docs = st.file_uploader("Upload your own PDFs", type=["pdf"], accept_multiple_files=True)
    build = st.button("Build / Refresh Index")
    reset_chat = st.button("Reset Chat")

if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []
if reset_chat:
    st.session_state["chat_history"] = []

uploaded_paths = persist_uploaded_files(uploaded_docs) if uploaded_docs else []
config_key = (
    tuple(sorted(selected_tickers)),
    tuple(sorted(doc_types)),
    max_files_per_doc_type,
)
upload_key = tuple(sorted(uploaded_paths))
if build:
    get_cached_engine.clear()
    with st.spinner("Building index now..."):
        _ = get_cached_engine(*config_key, upload_key)
    st.success("Index build complete. First prompt should be faster now.")

st.info(
    "Performance tip: first index build can be slow. Keep `Recent files per doc type` low (2-4), "
    "then increase. Uploaded PDFs are indexed as USER docs."
)

for msg_idx, msg in enumerate(st.session_state["chat_history"]):
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("debug"):
            completeness = str(msg["debug"].get("data_completeness", "")).lower()
            if completeness == "partial":
                st.warning("Data coverage: Partial data (some required variables/sections may be missing).")
            elif completeness == "complete":
                st.success("Data coverage: Complete filing context for requested framework.")
        msg_show_all = bool(msg.get("auto_show_all", show_all_chart_types))
        if msg["role"] == "assistant" and "citations" in msg:
            with st.expander("Citations"):
                for idx, c in enumerate(msg["citations"], start=1):
                    st.markdown(f"**[{idx}] {c['ticker']} - {c['doc_type']}**")
                    st.caption(c["source"])
                    st.write(c["excerpt"])
        if msg["role"] == "assistant" and "chart_rows" in msg:
            chart_df = pd.DataFrame(msg["chart_rows"])
            if not chart_df.empty:
                chart_df = filter_by_time_horizon(chart_df, time_horizon_months)
                metric_name = str(msg.get("chart_metric", "Metric"))
                if msg_show_all:
                    render_all_chart_types(chart_df, metric_name)
                else:
                    st.markdown(f"**Chart: {metric_name}**")
                    render_metric_chart(chart_df, chart_type, metric_name)
                st.download_button(
                    label="Download chart data (CSV)",
                    data=chart_df.to_csv(index=False),
                    file_name=f"{msg.get('chart_metric', 'metric').replace(' ', '_').lower()}_chart_data.csv",
                    mime="text/csv",
                    key=f"download_chart_{msg_idx}_{msg.get('chart_metric', 'metric')}",
                )
        if msg["role"] == "assistant" and "metric_charts" in msg:
            for metric_name, chart_rows in msg["metric_charts"].items():
                metric_df = pd.DataFrame(chart_rows)
                if metric_df.empty:
                    continue
                metric_df = filter_by_time_horizon(metric_df, time_horizon_months)
                if msg_show_all:
                    render_all_chart_types(metric_df, metric_name)
                else:
                    st.markdown(f"**Chart: {metric_name}**")
                    render_metric_chart(metric_df, chart_type, metric_name)
                st.download_button(
                    label=f"Download {metric_name} data (CSV)",
                    data=metric_df.to_csv(index=False),
                    file_name=f"{metric_name.replace(' ', '_').replace('%', 'pct').lower()}_data.csv",
                    mime="text/csv",
                    key=f"download_metric_{msg_idx}_{metric_name}",
                )
        if msg["role"] == "assistant" and "breakdown_rows" in msg:
            breakdown_df = pd.DataFrame(msg["breakdown_rows"])
            if not breakdown_df.empty:
                st.markdown(f"**Chart: {msg.get('breakdown_metric', 'Breakdown')}**")
                st.vega_lite_chart(
                    breakdown_df,
                    {
                        "mark": {"type": "bar", "tooltip": True},
                        "encoding": {
                            "x": {"field": "component", "type": "nominal", "sort": "-y"},
                            "y": {"field": "value", "type": "quantitative"},
                            "color": {"field": "component", "type": "nominal"},
                        },
                    },
                    use_container_width=True,
                )
                st.download_button(
                    label="Download breakdown data (CSV)",
                    data=breakdown_df.to_csv(index=False),
                    file_name="financial_breakdown.csv",
                    mime="text/csv",
                    key=f"download_breakdown_{msg_idx}",
                )
        if msg["role"] == "assistant":
            st.download_button(
                label="Download this response (.txt)",
                data=msg.get("content", ""),
                file_name=f"assistant_response_{msg_idx}.txt",
                mime="text/plain",
                key=f"download_response_{msg_idx}",
            )
            per_msg_chart_payloads = build_chart_payloads_for_message(msg, time_horizon_months)
            per_msg_pdf = build_pdf_report_bytes(
                chat_history=[msg],
                selected_tickers=msg.get("effective_tickers", selected_tickers),
                provider=provider,
                model=model,
                chart_payloads=per_msg_chart_payloads,
                chart_type=("bar" if chart_type == "pie" else chart_type),
            )
            st.download_button(
                label="Download this response (.pdf)",
                data=per_msg_pdf,
                file_name=f"assistant_response_{msg_idx}.pdf",
                mime="application/pdf",
                key=f"download_response_pdf_{msg_idx}",
            )
        if msg["role"] == "assistant" and "advanced_tables" in msg:
            for table_name, rows in msg["advanced_tables"].items():
                table_df = pd.DataFrame(rows)
                if table_df.empty:
                    continue
                st.markdown(f"**Analysis Table: {table_name.replace('_', ' ').title()}**")
                st.dataframe(table_df, use_container_width=True)
                st.download_button(
                    label=f"Download {table_name} (CSV)",
                    data=table_df.to_csv(index=False),
                    file_name=f"{table_name}.csv",
                    mime="text/csv",
                    key=f"download_advanced_{msg_idx}_{table_name}",
                )

question = st.chat_input("Ask a follow-up or a new question...")
if question:
    if not selected_tickers:
        st.warning("Select at least one ticker.")
    else:
        with st.spinner("Preparing index / running analysis..."):
            effective_tickers = infer_effective_tickers(
                question,
                selected_tickers,
                ticker_options,
                st.session_state["chat_history"],
            )
            engine = get_cached_engine(*config_key, upload_key)
            history_for_model = st.session_state["chat_history"] if use_conversation_memory else []
            result = engine.answer(
                question=question,
                selected_tickers=effective_tickers,
                top_k=top_k,
                provider=provider,
                model=model,
                conversation_history=history_for_model,
                include_live_data=include_live_data,
            )
            chart_rows = None
            chart_metric = None
            metric_charts = None
            breakdown_rows = None
            breakdown_metric = None
            breakdown_note = None
            advanced_tables = None
            auto_show_all = show_all_chart_types

            if "breakdown" in question.lower() and effective_tickers:
                bdf, bnote = engine.get_breakdown_df(effective_tickers[0], question)
                if bdf is not None and not bdf.empty:
                    breakdown_rows = bdf.to_dict(orient="records")
                    breakdown_metric = str(bdf["metric"].iloc[0])
                breakdown_note = bnote
            if auto_graph_metrics and engine.wants_metric_graph(question):
                metric_frames = engine.get_multi_metric_comparison_dfs(selected_tickers=effective_tickers, question=question)
                if metric_frames:
                    metric_charts = {name: frame.to_dict(orient="records") for name, frame in metric_frames.items()}
                    first_name = next(iter(metric_frames))
                    first_df = metric_frames[first_name]
                    chart_rows = first_df.to_dict(orient="records")
                    chart_metric = first_name
            advanced_tables = engine.get_advanced_analysis(question, effective_tickers)

        st.session_state["chat_history"].append({"role": "user", "content": question})
        assistant_msg = {
            "role": "assistant",
            "content": f"**Workflow mode:** `{result.mode}`\n\n{result.answer}",
            "citations": result.citations,
            "debug": result.debug,
            "effective_tickers": effective_tickers,
            "auto_show_all": auto_show_all,
        }
        if chart_rows:
            assistant_msg["chart_rows"] = chart_rows
            assistant_msg["chart_metric"] = chart_metric or "Metric"
        if metric_charts:
            assistant_msg["metric_charts"] = metric_charts
        if breakdown_rows:
            assistant_msg["breakdown_rows"] = breakdown_rows
            assistant_msg["breakdown_metric"] = breakdown_metric or "Breakdown"
        if breakdown_note:
            assistant_msg["content"] += f"\n\nNote: {breakdown_note}"
        if advanced_tables:
            assistant_msg["advanced_tables"] = advanced_tables
        st.session_state["chat_history"].append(assistant_msg)
        st.rerun()

st.markdown("---")
if st.session_state["chat_history"]:
    report_md = build_report_markdown(
        chat_history=st.session_state["chat_history"],
        selected_tickers=selected_tickers,
        provider=provider,
        model=model,
    )
    st.download_button(
        label="Download full report (.md)",
        data=report_md,
        file_name="earnings_analyst_report.md",
        mime="text/markdown",
        key="download_full_report_md",
    )
    last_assistant = next((m for m in reversed(st.session_state["chat_history"]) if m.get("role") == "assistant"), None)
    if last_assistant:
        st.download_button(
            label="Download latest answer (.txt)",
            data=last_assistant.get("content", ""),
            file_name="latest_analyst_answer.txt",
            mime="text/plain",
            key="download_latest_answer_txt",
        )
        chart_payloads = build_chart_payloads_for_message(last_assistant, time_horizon_months)

        word_bytes = build_word_report_bytes(
            chat_history=st.session_state["chat_history"],
            selected_tickers=selected_tickers,
            provider=provider,
            model=model,
            chart_payloads=chart_payloads,
            chart_type=("bar" if chart_type == "pie" else chart_type),
        )
        pdf_bytes = build_pdf_report_bytes(
            chat_history=st.session_state["chat_history"],
            selected_tickers=selected_tickers,
            provider=provider,
            model=model,
            chart_payloads=chart_payloads,
            chart_type=("bar" if chart_type == "pie" else chart_type),
        )
        st.download_button(
            label="Download report (.docx)",
            data=word_bytes,
            file_name="earnings_analyst_report.docx",
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            key="download_report_docx",
        )
        st.download_button(
            label="Download report (.pdf)",
            data=pdf_bytes,
            file_name="earnings_analyst_report.pdf",
            mime="application/pdf",
            key="download_report_pdf",
        )
st.markdown(
    "**Tip:** keys can come from environment variables or `.streamlit/secrets.toml`; if a selected "
    "provider key is missing, retrieval-only fallback mode is used."
)

