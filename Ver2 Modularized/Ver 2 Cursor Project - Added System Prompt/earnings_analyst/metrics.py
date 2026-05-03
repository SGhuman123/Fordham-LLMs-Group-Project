import re
from datetime import datetime
from typing import Any, Dict, List, Sequence

import numpy as np

from .models import Chunk


def wants_metric_graph(question: str) -> bool:
    q = question.lower()
    graph_terms = ["graph", "plot", "chart", "visual", "trend"]
    metric_terms = [
        "revenue",
        "profit",
        "margin",
        "stock price",
        "growth",
        "net income",
        "roe",
        "return on equity",
        "roi",
        "return on investment",
    ]
    return any(t in q for t in graph_terms) or any(t in q for t in metric_terms)


def _metric_requests(question: str) -> List[str]:
    q = question.lower()
    requests: List[str] = []
    if "revenue" in q:
        requests.append("revenue")
    if "profit" in q or "net income" in q:
        requests.append("net_income")
    if "margin" in q:
        requests.append("margins")
    if "roe" in q or "return on equity" in q:
        requests.append("roe")
    if "roi" in q or "return on investment" in q:
        requests.append("roi")
    if "gross margin" in q:
        requests.append("gross_margin")
    if "operating margin" in q or "ebit margin" in q:
        requests.append("operating_margin")
    if "ebitda margin" in q or "ebitda" in q:
        requests.append("ebitda_margin")
    if "net margin" in q:
        requests.append("net_margin")
    if "roa" in q or "return on assets" in q:
        requests.append("roa")
    if "current ratio" in q:
        requests.append("current_ratio")
    if "quick ratio" in q:
        requests.append("quick_ratio")
    if "debt-to-equity" in q or "debt to equity" in q:
        requests.append("debt_to_equity")
    if "interest coverage" in q:
        requests.append("interest_coverage")
    if "inventory turnover" in q:
        requests.append("inventory_turnover")
    if "accounts receivable turnover" in q or "receivable turnover" in q:
        requests.append("ar_turnover")
    if "asset turnover" in q:
        requests.append("asset_turnover")
    if "operating cash flow" in q or "ocf" in q:
        requests.append("ocf")
    if "eps" in q and "growth" not in q:
        requests.append("eps")
    if "p/e" in q or "pe ratio" in q or "price-to-earnings" in q:
        requests.append("pe")
    if "ev/ebitda" in q or "enterprise value" in q:
        requests.append("ev_ebitda")
    if "free cash flow" in q or "fcf" in q:
        requests.append("fcf")
    if "dividend yield" in q:
        requests.append("dividend_yield")
    if "revenue growth" in q or "yoy" in q:
        requests.append("revenue_growth")
    if "eps growth" in q:
        requests.append("eps_growth")
    if "same-store sales" in q or "sss" in q:
        requests.append("sss")
    if not requests:
        requests.append("stock_close")
    return sorted(set(requests))


def _to_rows(series, ticker: str, metric_name: str):
    import pandas as pd  # type: ignore[import-not-found]

    rows: List[Dict[str, object]] = []
    for dt, val in series.items():
        if pd.isna(val):
            continue
        rows.append(
            {
                "date": str(dt.date()),
                "ticker": ticker,
                "value": float(val),
                "metric": metric_name,
            }
        )
    return rows


def get_multi_metric_comparison_dfs(selected_tickers: Sequence[str], question: str):
    try:
        import pandas as pd  # type: ignore[import-not-found]
        import yfinance as yf  # type: ignore[import-not-found]
    except Exception:
        return {}

    reqs = _metric_requests(question)
    output: Dict[str, "pd.DataFrame"] = {}
    all_rows: List[Dict[str, object]] = []

    for ticker in selected_tickers:
        try:
            tk = yf.Ticker(ticker)
            q_inc = tk.quarterly_income_stmt
            q_bs = tk.quarterly_balance_sheet
            q_cf = tk.quarterly_cashflow
            hist = tk.history(period="6mo")
            info = tk.info or {}
        except Exception:
            continue

        if "revenue" in reqs and q_inc is not None and not q_inc.empty and "Total Revenue" in q_inc.index:
            all_rows += _to_rows(q_inc.loc["Total Revenue"], ticker, "Revenue")

        if "net_income" in reqs and q_inc is not None and not q_inc.empty and "Net Income" in q_inc.index:
            all_rows += _to_rows(q_inc.loc["Net Income"], ticker, "Net Income")

        if "margins" in reqs and q_inc is not None and not q_inc.empty:
            if "Total Revenue" in q_inc.index and "Gross Profit" in q_inc.index:
                gross_margin = (q_inc.loc["Gross Profit"] / q_inc.loc["Total Revenue"].replace(0, np.nan)) * 100.0
                all_rows += _to_rows(gross_margin, ticker, "Gross Margin (%)")
            if "Total Revenue" in q_inc.index and "Operating Income" in q_inc.index:
                op_margin = (q_inc.loc["Operating Income"] / q_inc.loc["Total Revenue"].replace(0, np.nan)) * 100.0
                all_rows += _to_rows(op_margin, ticker, "Operating Margin (%)")
            if "Total Revenue" in q_inc.index and "Net Income" in q_inc.index:
                net_margin = (q_inc.loc["Net Income"] / q_inc.loc["Total Revenue"].replace(0, np.nan)) * 100.0
                all_rows += _to_rows(net_margin, ticker, "Net Margin (%)")

        if "gross_margin" in reqs and q_inc is not None and not q_inc.empty:
            if "Total Revenue" in q_inc.index and "Gross Profit" in q_inc.index:
                v = (q_inc.loc["Gross Profit"] / q_inc.loc["Total Revenue"].replace(0, np.nan)) * 100.0
                all_rows += _to_rows(v, ticker, "Gross Margin (%)")
        if "operating_margin" in reqs and q_inc is not None and not q_inc.empty:
            if "Total Revenue" in q_inc.index and "Operating Income" in q_inc.index:
                v = (q_inc.loc["Operating Income"] / q_inc.loc["Total Revenue"].replace(0, np.nan)) * 100.0
                all_rows += _to_rows(v, ticker, "Operating Margin (%)")
        if "ebitda_margin" in reqs and q_inc is not None and not q_inc.empty:
            if "Total Revenue" in q_inc.index and "EBITDA" in q_inc.index:
                v = (q_inc.loc["EBITDA"] / q_inc.loc["Total Revenue"].replace(0, np.nan)) * 100.0
                all_rows += _to_rows(v, ticker, "EBITDA Margin (%)")
        if "net_margin" in reqs and q_inc is not None and not q_inc.empty:
            if "Total Revenue" in q_inc.index and "Net Income" in q_inc.index:
                v = (q_inc.loc["Net Income"] / q_inc.loc["Total Revenue"].replace(0, np.nan)) * 100.0
                all_rows += _to_rows(v, ticker, "Net Margin (%)")

        if "roe" in reqs and q_inc is not None and q_bs is not None and not q_inc.empty and not q_bs.empty:
            if "Net Income" in q_inc.index and "Stockholders Equity" in q_bs.index:
                roe = (q_inc.loc["Net Income"] / q_bs.loc["Stockholders Equity"].replace(0, np.nan)) * 100.0
                all_rows += _to_rows(roe, ticker, "ROE (%)")

        if "roi" in reqs and q_inc is not None and q_bs is not None and not q_inc.empty and not q_bs.empty:
            # Proxy ROI using Net Income / Total Assets.
            if "Net Income" in q_inc.index and "Total Assets" in q_bs.index:
                roi = (q_inc.loc["Net Income"] / q_bs.loc["Total Assets"].replace(0, np.nan)) * 100.0
                all_rows += _to_rows(roi, ticker, "ROI Proxy (%)")

        if "roa" in reqs and q_inc is not None and q_bs is not None and not q_inc.empty and not q_bs.empty:
            if "Net Income" in q_inc.index and "Total Assets" in q_bs.index:
                roa = (q_inc.loc["Net Income"] / q_bs.loc["Total Assets"].replace(0, np.nan)) * 100.0
                all_rows += _to_rows(roa, ticker, "ROA (%)")

        if "current_ratio" in reqs and q_bs is not None and not q_bs.empty:
            if "Current Assets" in q_bs.index and "Current Liabilities" in q_bs.index:
                current_ratio = q_bs.loc["Current Assets"] / q_bs.loc["Current Liabilities"].replace(0, np.nan)
                all_rows += _to_rows(current_ratio, ticker, "Current Ratio")

        if "quick_ratio" in reqs and q_bs is not None and not q_bs.empty:
            if "Current Assets" in q_bs.index and "Inventory" in q_bs.index and "Current Liabilities" in q_bs.index:
                quick = (q_bs.loc["Current Assets"] - q_bs.loc["Inventory"]) / q_bs.loc["Current Liabilities"].replace(0, np.nan)
                all_rows += _to_rows(quick, ticker, "Quick Ratio")

        if "debt_to_equity" in reqs and q_bs is not None and not q_bs.empty:
            if "Total Debt" in q_bs.index and "Stockholders Equity" in q_bs.index:
                dte = q_bs.loc["Total Debt"] / q_bs.loc["Stockholders Equity"].replace(0, np.nan)
                all_rows += _to_rows(dte, ticker, "Debt-to-Equity")

        if "interest_coverage" in reqs and q_inc is not None and not q_inc.empty:
            if "Operating Income" in q_inc.index and "Interest Expense" in q_inc.index:
                cov = q_inc.loc["Operating Income"] / q_inc.loc["Interest Expense"].replace(0, np.nan).abs()
                all_rows += _to_rows(cov, ticker, "Interest Coverage")

        if "inventory_turnover" in reqs and q_inc is not None and q_bs is not None and not q_inc.empty and not q_bs.empty:
            if "Cost Of Revenue" in q_inc.index and "Inventory" in q_bs.index:
                inv_turn = q_inc.loc["Cost Of Revenue"] / q_bs.loc["Inventory"].replace(0, np.nan)
                all_rows += _to_rows(inv_turn, ticker, "Inventory Turnover")

        if "ar_turnover" in reqs and q_inc is not None and q_bs is not None and not q_inc.empty and not q_bs.empty:
            if "Total Revenue" in q_inc.index and "Accounts Receivable" in q_bs.index:
                ar_turn = q_inc.loc["Total Revenue"] / q_bs.loc["Accounts Receivable"].replace(0, np.nan)
                all_rows += _to_rows(ar_turn, ticker, "Accounts Receivable Turnover")

        if "asset_turnover" in reqs and q_inc is not None and q_bs is not None and not q_inc.empty and not q_bs.empty:
            if "Total Revenue" in q_inc.index and "Total Assets" in q_bs.index:
                asset_turn = q_inc.loc["Total Revenue"] / q_bs.loc["Total Assets"].replace(0, np.nan)
                all_rows += _to_rows(asset_turn, ticker, "Asset Turnover")

        if "ocf" in reqs and q_cf is not None and not q_cf.empty:
            for k in ["Operating Cash Flow", "Net Cash Provided By Operating Activities"]:
                if k in q_cf.index:
                    all_rows += _to_rows(q_cf.loc[k], ticker, "Operating Cash Flow")
                    break

        if "eps" in reqs:
            eps_series = info.get("trailingEps")
            if eps_series is not None:
                all_rows.append({"date": datetime.now().strftime("%Y-%m-%d"), "ticker": ticker, "value": float(eps_series), "metric": "EPS"})

        if "pe" in reqs:
            pe = info.get("trailingPE")
            if pe is not None:
                all_rows.append({"date": datetime.now().strftime("%Y-%m-%d"), "ticker": ticker, "value": float(pe), "metric": "P/E Ratio"})

        if "ev_ebitda" in reqs:
            ev_ebitda = info.get("enterpriseToEbitda")
            if ev_ebitda is not None:
                all_rows.append({"date": datetime.now().strftime("%Y-%m-%d"), "ticker": ticker, "value": float(ev_ebitda), "metric": "EV/EBITDA"})

        if "fcf" in reqs:
            fcf = info.get("freeCashflow")
            if fcf is not None:
                all_rows.append({"date": datetime.now().strftime("%Y-%m-%d"), "ticker": ticker, "value": float(fcf), "metric": "Free Cash Flow"})

        if "dividend_yield" in reqs:
            dy = info.get("dividendYield")
            if dy is not None:
                all_rows.append({"date": datetime.now().strftime("%Y-%m-%d"), "ticker": ticker, "value": float(dy) * 100.0, "metric": "Dividend Yield (%)"})

        if "revenue_growth" in reqs and q_inc is not None and not q_inc.empty and "Total Revenue" in q_inc.index:
            rev = q_inc.loc["Total Revenue"]
            growth = rev.pct_change(-4) * 100.0 if len(rev) >= 5 else rev.pct_change(-1) * 100.0
            all_rows += _to_rows(growth, ticker, "Revenue Growth (%)")

        if "eps_growth" in reqs and q_inc is not None and not q_inc.empty and "Diluted EPS" in q_inc.index:
            eps = q_inc.loc["Diluted EPS"]
            growth = eps.pct_change(-4) * 100.0 if len(eps) >= 5 else eps.pct_change(-1) * 100.0
            all_rows += _to_rows(growth, ticker, "EPS Growth (%)")

        if "sss" in reqs:
            # Same-store-sales is not consistently provided in Yahoo structured fields.
            pass

        if "stock_close" in reqs and hist is not None and not hist.empty:
            all_rows += _to_rows(hist["Close"], ticker, "Stock Close")

    if not all_rows:
        return {}
    df = pd.DataFrame(all_rows).dropna(subset=["value"])
    for metric_name, mdf in df.groupby("metric"):
        output[str(metric_name)] = mdf.sort_values("date").reset_index(drop=True)
    return output


def get_breakdown_df(ticker: str, question: str):
    try:
        import pandas as pd  # type: ignore[import-not-found]
        import yfinance as yf  # type: ignore[import-not-found]
    except Exception:
        return None
    q = question.lower()
    try:
        inc = yf.Ticker(ticker).quarterly_income_stmt
        if inc is None or inc.empty:
            return None, "Breakdown data unavailable from source."
        latest_col = inc.columns[0]
        series = inc[latest_col]
        if "cost breakdown" in q:
            candidates = [k for k in ["Cost Of Revenue", "Operating Expense", "Selling General And Administration", "Research Development"] if k in series.index]
            metric_name = "Cost Breakdown"
        else:
            candidates = [k for k in ["Total Revenue", "Gross Profit", "Operating Income", "Net Income", "EBITDA"] if k in series.index]
            metric_name = "Revenue / Profit Breakdown"
        # Segment-level breakdown is typically not exposed via Yahoo structured APIs.
        segment_terms = ["segment", "business unit", "geography", "category"]
        if any(t in q for t in segment_terms):
            return None, "Segment-level revenue/cost breakdown is not available in the current structured source."
        rows = [{"component": c, "value": float(series[c]), "ticker": ticker, "metric": metric_name} for c in candidates if pd.notna(series[c])]
        if not rows:
            return None, "Breakdown fields were not available for this ticker/period."
        return pd.DataFrame(rows), None
    except Exception:
        return None, "Breakdown extraction failed."


def get_advanced_analysis(question: str, selected_tickers: Sequence[str]) -> Dict[str, List[Dict[str, object]]]:
    q = question.lower()
    output: Dict[str, List[Dict[str, object]]] = {}
    try:
        import yfinance as yf  # type: ignore[import-not-found]
        import pandas as pd  # type: ignore[import-not-found]
    except Exception:
        return output

    wants_structural = any(k in q for k in ["dupont", "vertical", "horizontal", "trend analysis"])
    wants_valuation = any(k in q for k in ["dcf", "comps", "comparable", "valuation", "ev/ebitda", "precedent"])
    wants_risk = any(k in q for k in ["scenario", "sensitivity", "break-even", "breakeven"])
    wants_cash = any(k in q for k in ["working capital", "liquidity", "current ratio", "quick ratio", "fcf"])

    rows_structural: List[Dict[str, object]] = []
    rows_valuation: List[Dict[str, object]] = []
    rows_risk: List[Dict[str, object]] = []
    rows_cash: List[Dict[str, object]] = []

    for ticker in selected_tickers:
        try:
            tk = yf.Ticker(ticker)
            q_inc = tk.quarterly_income_stmt
            q_bs = tk.quarterly_balance_sheet
            info = tk.info or {}
        except Exception:
            continue

        if wants_structural and q_inc is not None and q_bs is not None and not q_inc.empty and not q_bs.empty:
            if "Net Income" in q_inc.index and "Total Revenue" in q_inc.index and "Total Assets" in q_bs.index and "Stockholders Equity" in q_bs.index:
                net_margin = float((q_inc.loc["Net Income"].iloc[0] / q_inc.loc["Total Revenue"].iloc[0]) * 100.0) if q_inc.loc["Total Revenue"].iloc[0] else np.nan
                asset_turnover = float(q_inc.loc["Total Revenue"].iloc[0] / q_bs.loc["Total Assets"].iloc[0]) if q_bs.loc["Total Assets"].iloc[0] else np.nan
                leverage = float(q_bs.loc["Total Assets"].iloc[0] / q_bs.loc["Stockholders Equity"].iloc[0]) if q_bs.loc["Stockholders Equity"].iloc[0] else np.nan
                roe_dupont = (net_margin / 100.0) * asset_turnover * leverage * 100.0 if not np.isnan(net_margin) else np.nan
                rows_structural.append(
                    {
                        "ticker": ticker,
                        "net_margin_pct": net_margin,
                        "asset_turnover": asset_turnover,
                        "financial_leverage": leverage,
                        "dupont_roe_pct": roe_dupont,
                    }
                )

        if wants_valuation:
            fcf = info.get("freeCashflow")
            dcf_value = None
            if fcf:
                try:
                    g, r, tg = 0.03, 0.10, 0.02
                    cfs = [fcf * ((1 + g) ** i) for i in range(1, 6)]
                    pv = sum(cf / ((1 + r) ** i) for i, cf in enumerate(cfs, start=1))
                    terminal = (cfs[-1] * (1 + tg)) / (r - tg)
                    pv_terminal = terminal / ((1 + r) ** 5)
                    dcf_value = pv + pv_terminal
                except Exception:
                    dcf_value = None
            rows_valuation.append(
                {
                    "ticker": ticker,
                    "pe_ratio": info.get("trailingPE"),
                    "ev_ebitda": info.get("enterpriseToEbitda"),
                    "dcf_enterprise_value_proxy": dcf_value,
                    "precedent_transactions_note": "Not available from current free data source.",
                }
            )

        if wants_risk and q_inc is not None and not q_inc.empty and "Operating Expense" in q_inc.index and "Net Income" in q_inc.index:
            opx = float(q_inc.loc["Operating Expense"].iloc[0])
            ni = float(q_inc.loc["Net Income"].iloc[0])
            ni_sens = ni - 0.05 * opx
            rows_risk.append(
                {
                    "ticker": ticker,
                    "base_net_income": ni,
                    "net_income_if_opex_plus_5pct": ni_sens,
                    "scenario_drop_pct": ((ni_sens - ni) / ni * 100.0) if ni else np.nan,
                    "break_even_note": "Detailed break-even requires fixed/variable cost split not available here.",
                }
            )

        if wants_cash and q_bs is not None and not q_bs.empty:
            current_ratio = None
            quick_ratio = None
            if "Current Assets" in q_bs.index and "Current Liabilities" in q_bs.index:
                ca = float(q_bs.loc["Current Assets"].iloc[0])
                cl = float(q_bs.loc["Current Liabilities"].iloc[0])
                current_ratio = ca / cl if cl else None
                inv = float(q_bs.loc["Inventory"].iloc[0]) if "Inventory" in q_bs.index else 0.0
                quick_ratio = (ca - inv) / cl if cl else None
            rows_cash.append(
                {
                    "ticker": ticker,
                    "current_ratio": current_ratio,
                    "quick_ratio": quick_ratio,
                    "free_cashflow": (tk.info or {}).get("freeCashflow"),
                }
            )

    if rows_structural:
        output["structural_efficiency"] = rows_structural
    if rows_valuation:
        output["valuation"] = rows_valuation
    if rows_risk:
        output["scenario_sensitivity"] = rows_risk
    if rows_cash:
        output["cash_liquidity"] = rows_cash
    return output


def get_metric_comparison_df(selected_tickers: Sequence[str], metric: str):
    all_metric_dfs = get_multi_metric_comparison_dfs(selected_tickers=selected_tickers, question=metric)
    if not all_metric_dfs:
        return None
    first_key = next(iter(all_metric_dfs))
    return all_metric_dfs[first_key]
