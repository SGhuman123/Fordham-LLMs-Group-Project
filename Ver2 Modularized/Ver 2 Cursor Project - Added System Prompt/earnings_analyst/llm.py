import re
from pathlib import Path
from typing import Dict, List, Sequence

from .constants import ANALYST_SYSTEM_PROMPT
from .models import Chunk


def _format_history(conversation_history: Sequence[Dict[str, str]] | None, max_turns: int = 6) -> str:
    if not conversation_history:
        return "No prior conversation."
    trimmed = list(conversation_history)[-max_turns:]
    lines: List[str] = []
    for turn in trimmed:
        role = turn.get("role", "user")
        content = turn.get("content", "")
        lines.append(f"{role.upper()}: {content}")
    return "\n".join(lines)


def _apply_inline_citations(answer: str, retrieved_chunks: Sequence[Chunk], max_inline_refs: int = 4) -> str:
    if not answer or not retrieved_chunks:
        return answer
    if re.search(r"\[\d+\]", answer):
        return answer

    max_refs = min(max_inline_refs, len(retrieved_chunks))
    markers = [f"[{i}]" for i in range(1, max_refs + 1)]
    if not markers:
        return answer

    lines = answer.splitlines()
    out_lines: List[str] = []
    marker_idx = 0
    injected_any = False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith(("-", "*")) and stripped and not re.search(r"\[\d+\]\s*$", line):
            marker = markers[marker_idx % len(markers)]
            out_lines.append(f"{line} {marker}")
            marker_idx += 1
            injected_any = True
        else:
            out_lines.append(line)

    if injected_any:
        return "\n".join(out_lines)
    return f"{answer} {markers[0]}"


def _normalize_markdown(answer: str) -> str:
    if not answer:
        return answer
    # Some model outputs wrap bold spans as **[text]**, which renders brackets literally.
    # Normalize that to **text** for cleaner markdown rendering in Streamlit.
    normalized = re.sub(r"\*\*\[([^\]]+)\]\*\*", r"**\1**", answer)
    normalized = re.sub(r"__\[([^\]]+)\]__", r"__\1__", normalized)
    return normalized


def _normalize_units_to_billions(answer: str) -> str:
    if not answer:
        return answer

    def repl(m: re.Match[str]) -> str:
        value = float(m.group(1).replace(",", ""))
        unit = m.group(2).lower()
        if unit.startswith("million"):
            return f"{value / 1000:.2f} billion"
        return f"{value:.2f} billion"

    # Convert explicit million/billion references to standardized billion units.
    normalized = re.sub(r"\b(\d[\d,]*(?:\.\d+)?)\s*(million|millions|billion|billions)\b", repl, answer, flags=re.I)
    return normalized


def _fallback_answer(
    question: str,
    retrieved_chunks: Sequence[Chunk],
    mode: str,
    reason: str = "LLM key/provider is unavailable.",
) -> str:
    if not retrieved_chunks:
        return "No relevant context was retrieved from the selected files."
    bullets = [
        f"- Mode: {mode.replace('_', ' ')}",
        f"- Question: {question}",
        f"- Evidence uses {len(retrieved_chunks)} top chunks from {len({c.ticker for c in retrieved_chunks})} ticker(s).",
    ]
    for c in retrieved_chunks[:3]:
        bullets.append(f"- {c.ticker} ({c.doc_type}): {c.text[:180].strip()}...")
    bullets.append(f"- {reason} Retrieval-only fallback response shown.")
    return "\n".join(bullets)


def _llm_answer_langchain(
    provider: str,
    model: str,
    question: str,
    mode: str,
    context: str,
    history_block: str,
    live_block: str,
) -> str | None:
    try:
        from langchain_core.output_parsers import StrOutputParser  # type: ignore[import-not-found]
        from langchain_core.prompts import PromptTemplate  # type: ignore[import-not-found]
    except Exception:
        return None

    prompt_template = PromptTemplate.from_template(
        "{system_prompt}\n\n"
        "You are an AI Earnings Call Analyst for U.S. supermarket companies.\n"
        "Mode: {mode}\n"
        "Instructions:\n"
        "- Use only provided context.\n"
        "- Preserve continuity with conversation history for follow-up questions.\n"
        "- Be concise and business-focused.\n"
        "- Include risks, guidance, and management tone where relevant.\n"
        "- If evidence is weak, say so explicitly.\n"
        "- Add in-text citations like [1], [2] for factual claims using context item numbers.\n"
        "- Include at least one inline citation per bullet.\n\n"
        "- For executive attribution, verify speaker title before labeling someone as CEO/CFO.\n"
        "Conversation history:\n{history_block}\n\n"
        "Live data (optional):\n{live_block}\n\n"
        "Question: {question}\n\n"
        "Context:\n{context}\n\n"
        "Return a short answer with 3-6 bullet points."
    )

    llm = None
    try:
        if provider == "openai":
            from langchain_openai import ChatOpenAI  # type: ignore[import-not-found]

            llm = ChatOpenAI(model=model, temperature=0.1)
        elif provider == "anthropic":
            from langchain_anthropic import ChatAnthropic  # type: ignore[import-not-found]

            llm = ChatAnthropic(model=model, temperature=0.1, max_tokens=700)
        elif provider == "google":
            from langchain_google_genai import ChatGoogleGenerativeAI  # type: ignore[import-not-found]

            llm = ChatGoogleGenerativeAI(model=model, temperature=0.1)
    except Exception:
        return None

    if llm is None:
        return None

    try:
        chain = prompt_template | llm | StrOutputParser()
        return chain.invoke(
            {
                "mode": mode,
                "system_prompt": ANALYST_SYSTEM_PROMPT,
                "history_block": history_block,
                "live_block": live_block,
                "question": question,
                "context": context,
            }
        )
    except Exception:
        return None
