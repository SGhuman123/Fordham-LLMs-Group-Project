import json
import os
from pathlib import Path
from typing import Dict, List, Sequence

from openai import OpenAI

from .constants import ANALYST_SYSTEM_PROMPT, KEY_PERSONNEL_PATH
from .corpus import SupermarketCorpus
from .live_data import _fetch_live_data, is_market_first_query
from .llm import (
    _apply_inline_citations,
    _fallback_answer,
    _format_history,
    _llm_answer_langchain,
    _normalize_markdown,
    _normalize_units_to_billions,
)
from .metrics import (
    get_advanced_analysis,
    get_breakdown_df,
    get_metric_comparison_df,
    get_multi_metric_comparison_dfs,
    wants_metric_graph,
)
from .models import AnalystAnswer, Chunk


class AnalystEngine:
    def __init__(self, corpus: SupermarketCorpus):
        self.corpus = corpus
        self.openai_client = OpenAI() if os.getenv("OPENAI_API_KEY") else None
        self.anthropic_client = None
        if os.getenv("ANTHROPIC_API_KEY"):
            try:
                import anthropic as anthropic_sdk

                self.anthropic_client = anthropic_sdk.Anthropic()
            except Exception:
                self.anthropic_client = None
        self.genai = None
        if os.getenv("GOOGLE_API_KEY"):
            try:
                import google.generativeai as genai_sdk

                genai_sdk.configure(api_key=os.getenv("GOOGLE_API_KEY"))
                self.genai = genai_sdk
                self.google_enabled = True
            except Exception:
                self.google_enabled = False
        else:
            self.google_enabled = False
        self.key_personnel = self._load_key_personnel()

    @staticmethod
    def _load_key_personnel() -> Dict[str, Dict[str, str]]:
        default = {
            "WMT": {"CEO": "Doug McMillon", "CFO": "John David Rainey"},
            "COST": {"CEO": "Ron Vachris", "CFO": "Gary Millerchip"},
            "KR": {"CEO": "Rodney McMullen", "CFO": "David Kennerley"},
            "TGT": {"CEO": "Brian Cornell", "CFO": "Jim Lee"},
            "ACI": {"CEO": "Vivek Sankaran", "CFO": "Sharon McCollam"},
        }
        try:
            if KEY_PERSONNEL_PATH.exists():
                loaded = json.loads(KEY_PERSONNEL_PATH.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    return loaded
        except Exception:
            pass
        return default

    @staticmethod
    def _route_mode(query: str, selected_tickers: Sequence[str]) -> str:
        compare_terms = ("compare", "versus", "vs", "difference", "relative", "against")
        if len(selected_tickers) > 1:
            return "comparison"
        if any(t in query.lower() for t in compare_terms):
            return "comparison"
        return "single_company"

    @staticmethod
    def _build_citations(chunks: Sequence[Chunk], top_n: int = 4) -> List[Dict[str, str]]:
        citations: List[Dict[str, str]] = []
        for c in chunks[:top_n]:
            citations.append(
                {
                    "ticker": c.ticker,
                    "doc_type": c.doc_type,
                    "source": c.file_path,
                    "excerpt": c.text[:260].strip() + ("..." if len(c.text) > 260 else ""),
                }
            )
        return citations

    @staticmethod
    def _dupont_variables_check(question: str, retrieved_chunks: Sequence[Chunk]) -> Dict[str, any]:
        q = question.lower()
        if "dupont" not in q:
            return {"needed": False, "complete": True, "missing": []}
        combined = " ".join(c.text.lower() for c in retrieved_chunks)
        required = {
            "net_income": ["net income"],
            "sales": ["sales", "total revenue", "revenue"],
            "assets": ["total assets", "assets"],
            "equity": ["stockholders equity", "shareholders equity", "equity"],
        }
        missing = [k for k, aliases in required.items() if not any(a in combined for a in aliases)]
        return {"needed": True, "complete": len(missing) == 0, "missing": missing}

    def _executive_verification_note(self, answer: str, selected_tickers: Sequence[str]) -> str | None:
        lowered = (answer or "").lower()
        if "ceo" not in lowered and "cfo" not in lowered and "coo" not in lowered:
            return None
        notes: List[str] = []
        for t in selected_tickers:
            roles = self.key_personnel.get(t, {})
            if roles:
                role_bits = ", ".join(f"{role}: {name}" for role, name in roles.items())
                notes.append(f"{t} ({role_bits})")
        if not notes:
            return None
        return "Executive reference check (knowledge base): " + " | ".join(notes)

    def _llm_answer(
        self,
        question: str,
        retrieved_chunks: Sequence[Chunk],
        mode: str,
        provider: str,
        model: str,
        conversation_history: Sequence[Dict[str, str]] | None = None,
        live_data_note: str | None = None,
    ) -> str:
        context = "\n\n".join(
            f"[{i+1}] {c.ticker} | {c.doc_type} | {Path(c.file_path).name}\n{c.text[:1400]}"
            for i, c in enumerate(retrieved_chunks)
        )
        history_block = _format_history(conversation_history)
        live_block = live_data_note or "Live data not requested."

        prompt = (
            f"{ANALYST_SYSTEM_PROMPT}\n\n"
            "You are an AI Earnings Call Analyst for U.S. supermarket companies.\n"
            f"Mode: {mode}\n"
            "Instructions:\n"
            "- Use only provided context.\n"
            "- Preserve continuity with conversation history for follow-up questions.\n"
            "- Be concise and business-focused.\n"
            "- Include risks, guidance, and management tone where relevant.\n"
            "- If evidence is weak, say so explicitly.\n"
            "- Add in-text citations like [1], [2] for factual claims using context item numbers.\n"
            "- Include at least one inline citation per bullet.\n\n"
            "- For executive attribution, verify speaker title before labeling someone as CEO/CFO.\n"
            f"Conversation history:\n{history_block}\n\n"
            f"Live data (optional):\n{live_block}\n\n"
            f"Question: {question}\n\nContext:\n{context}\n\n"
            "Return a short answer with 3-6 bullet points."
        )

        langchain_answer = _llm_answer_langchain(
            provider=provider,
            model=model,
            question=question,
            mode=mode,
            context=context,
            history_block=history_block,
            live_block=live_block,
        )
        if langchain_answer:
            return _normalize_markdown(_apply_inline_citations(langchain_answer, retrieved_chunks))

        if provider == "openai" and self.openai_client:
            response = self.openai_client.chat.completions.create(
                model=model,
                temperature=0.1,
                messages=[{"role": "user", "content": prompt}],
            )
            text = response.choices[0].message.content or "No answer produced."
            return _normalize_markdown(_apply_inline_citations(text, retrieved_chunks))

        if provider == "anthropic" and self.anthropic_client:
            try:
                response = self.anthropic_client.messages.create(
                    model=model,
                    max_tokens=700,
                    temperature=0.1,
                    messages=[{"role": "user", "content": prompt}],
                )
                content = response.content[0].text if response.content else ""
                text = content or "No answer produced."
                return _normalize_markdown(_apply_inline_citations(text, retrieved_chunks))
            except Exception as exc:
                return _fallback_answer(
                    question,
                    retrieved_chunks,
                    mode,
                    reason=f"Anthropic model call failed ({exc}). Try another listed Anthropic model.",
                )

        if provider == "google" and self.google_enabled:
            try:
                gemini = self.genai.GenerativeModel(model)
                response = gemini.generate_content(prompt)
                text = getattr(response, "text", "")
                if not text:
                    return "No answer produced."
                return _normalize_markdown(_apply_inline_citations(text, retrieved_chunks))
            except Exception as exc:
                # Auto-retry with newer known models when a selected alias is deprecated/unavailable.
                fallback_models = ["gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.0-flash", "gemini-1.5-pro"]
                for alt_model in fallback_models:
                    if alt_model == model:
                        continue
                    try:
                        gemini = self.genai.GenerativeModel(alt_model)
                        response = gemini.generate_content(prompt)
                        text = getattr(response, "text", "")
                        if text:
                            return _apply_inline_citations(text, retrieved_chunks)
                    except Exception:
                        continue
                return _fallback_answer(
                    question,
                    retrieved_chunks,
                    mode,
                    reason=f"Google model call failed ({exc}). Auto-retry models also unavailable.",
                )

        missing_map = {
            "openai": "OPENAI_API_KEY",
            "anthropic": "ANTHROPIC_API_KEY",
            "google": "GOOGLE_API_KEY",
        }
        missing_key = missing_map.get(provider, "API key")
        if not missing_key:
            return _fallback_answer(question, retrieved_chunks, mode)
        return _fallback_answer(
            question,
            retrieved_chunks,
            mode,
            reason=f"{missing_key} is not set for provider '{provider}'.",
        )

    def answer(
        self,
        question: str,
        selected_tickers: Sequence[str],
        top_k: int = 8,
        provider: str = "openai",
        model: str = "gpt-4o-mini",
        conversation_history: Sequence[Dict[str, str]] | None = None,
        include_live_data: bool = False,
    ) -> AnalystAnswer:
        mode = self._route_mode(question, selected_tickers)
        chunks = self.corpus.retrieve_hybrid(question, k=top_k, tickers=selected_tickers)
        market_first = include_live_data and is_market_first_query(question)
        live_data_note, live_citations = _fetch_live_data(selected_tickers) if include_live_data else (None, [])
        dupont_check = self._dupont_variables_check(question, chunks)
        if market_first and live_data_note:
            live_data_note = (
                "PRIORITIZE THIS LIVE MARKET EVIDENCE FIRST before transcript context. " + live_data_note
            )
        response_text = self._llm_answer(
            question,
            chunks,
            mode,
            provider=provider,
            model=model,
            conversation_history=conversation_history,
            live_data_note=live_data_note,
        )
        response_text = _normalize_units_to_billions(_normalize_markdown(response_text))
        executive_note = self._executive_verification_note(response_text, selected_tickers)
        if executive_note:
            response_text = f"{response_text}\n\nNote: {executive_note}"
        if dupont_check.get("needed") and not dupont_check.get("complete"):
            missing = ", ".join(dupont_check.get("missing", []))
            response_text = (
                f"{response_text}\n\nData Gap: Partial data for DuPont framework; missing variables: {missing}."
            )
        citations = self._build_citations(chunks)
        if live_citations:
            citations = live_citations + citations
        data_completeness = "complete"
        if dupont_check.get("needed") and not dupont_check.get("complete"):
            data_completeness = "partial"
        return AnalystAnswer(
            mode=mode,
            answer=response_text,
            citations=citations,
            debug={
                "selected_tickers": ", ".join(selected_tickers),
                "retrieved_chunks": str(len(chunks)),
                "retrieval_filter": ",".join(selected_tickers),
                "live_data_used": "yes" if include_live_data else "no",
                "market_first_query": "yes" if market_first else "no",
                "dupont_check_needed": "yes" if dupont_check.get("needed") else "no",
                "dupont_check_complete": "yes" if dupont_check.get("complete") else "no",
                "data_completeness": data_completeness,
            },
        )

    def get_multi_metric_comparison_dfs(self, selected_tickers: Sequence[str], question: str):
        return get_multi_metric_comparison_dfs(selected_tickers, question)

    def get_breakdown_df(self, ticker: str, question: str):
        return get_breakdown_df(ticker, question)

    def get_advanced_analysis(self, question: str, selected_tickers: Sequence[str]):
        return get_advanced_analysis(question, selected_tickers)

    def get_metric_comparison_df(self, selected_tickers: Sequence[str], metric: str):
        return get_metric_comparison_df(selected_tickers, metric)

    @staticmethod
    def wants_metric_graph(question: str) -> bool:
        return wants_metric_graph(question)

    @staticmethod
    def is_market_first_query(question: str) -> bool:
        return is_market_first_query(question)
