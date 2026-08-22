import os
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Sequence


def _resolve_yahoo_ticker(ticker: str) -> str:
    # U.S. listed names map directly in Yahoo Finance.
    return ticker.upper()


def _fetch_live_data(selected_tickers: Sequence[str]) -> tuple[str, List[Dict[str, str]]]:
    notes: List[str] = []
    live_citations: List[Dict[str, str]] = []
    try:
        import yfinance as yf  # type: ignore[import-not-found]

        for t in selected_tickers:
            symbol = _resolve_yahoo_ticker(t)
            data = yf.Ticker(symbol).history(period="5d")
            if data.empty:
                continue
            last_close = float(data["Close"].iloc[-1])
            prev_close = float(data["Close"].iloc[-2]) if len(data) > 1 else last_close
            pct = ((last_close - prev_close) / prev_close * 100.0) if prev_close else 0.0
            notes.append(f"{t}: latest close={last_close:.2f}, daily change={pct:.2f}%")
            live_citations.append(
                {
                    "ticker": t,
                    "doc_type": "Yahoo Finance",
                    "source": f"https://finance.yahoo.com/quote/{symbol}",
                    "excerpt": (
                        f"5-day market pull for {symbol}. Latest close={last_close:.2f}; "
                        f"daily change={pct:.2f}%."
                    ),
                }
            )
    except Exception:
        notes.append("Yahoo data unavailable.")

    fred_key = os.getenv("FRED_API")
    if fred_key:
        try:
            from fredapi import Fred  # type: ignore[import-not-found]

            fred = Fred(api_key=fred_key)
            # Macro proxies for consumer/market backdrop.
            series_ids = {
                "CPIAUCSL": "US CPI",
                "UNRATE": "US Unemployment Rate",
                "FEDFUNDS": "Fed Funds Rate",
            }
            for sid, label in series_ids.items():
                series = fred.get_series(sid)
                if series is None or len(series) == 0:
                    continue
                latest = series.dropna().iloc[-1]
                notes.append(f"{label}: {float(latest):.2f}")
                live_citations.append(
                    {
                        "ticker": "US Macro",
                        "doc_type": "FRED",
                        "source": f"https://fred.stlouisfed.org/series/{sid}",
                        "excerpt": f"{label} latest value: {float(latest):.2f}.",
                    }
                )
        except Exception:
            notes.append("FRED data unavailable.")

    if not notes:
        return "Live data unavailable.", live_citations
    now = datetime.now(timezone.utc) - timedelta(hours=4)
    return f"Live snapshot ({now.strftime('%Y-%m-%d %H:%M')} ET): " + " | ".join(notes), live_citations


def is_market_first_query(question: str) -> bool:
    q = question.lower()
    terms = [
        "sentiment",
        "stock price",
        "market",
        "price action",
        "share price",
        "bullish",
        "bearish",
        "optimistic",
        "cautious",
    ]
    return any(t in q for t in terms)
