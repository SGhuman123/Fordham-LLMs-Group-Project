from pathlib import Path

from earnings_analyst.engine import AnalystEngine, SupermarketCorpus


SAMPLE_CASES = [
    {
        "question": "What were the main risks management highlighted this quarter for WMT?",
        "tickers": ["WMT"],
        "expected_keywords": ["risk", "inflation", "margin", "consumer", "cost"],
    },
    {
        "question": "Compare guidance tone between COST and KR this quarter.",
        "tickers": ["COST", "KR"],
        "expected_keywords": ["guidance", "compare", "tone", "outlook", "risk"],
    },
    {
        "question": "Which themes repeated across TGT's last 3 calls?",
        "tickers": ["TGT"],
        "expected_keywords": ["theme", "repeated", "demand", "inventory", "pricing"],
    },
]


def keyword_coverage(answer: str, expected_keywords: list[str]) -> float:
    answer_lower = answer.lower()
    hits = sum(1 for k in expected_keywords if k.lower() in answer_lower)
    return hits / max(1, len(expected_keywords))


def run() -> None:
    corpus = SupermarketCorpus(data_root=Path("Supermarket Datas"))
    corpus.build(
        tickers=["ACI", "COST", "KR", "TGT", "WMT"],
        doc_types=["Earnings Call", "Quarterly Report"],
        max_files_per_doc_type=3,
    )
    engine = AnalystEngine(corpus)

    print("=== Sample Case Evaluation ===")
    total = 0.0
    for i, case in enumerate(SAMPLE_CASES, start=1):
        result = engine.answer(question=case["question"], selected_tickers=case["tickers"], top_k=8)
        coverage = keyword_coverage(result.answer, case["expected_keywords"])
        citation_score = min(1.0, len(result.citations) / 3)
        final_score = 0.65 * coverage + 0.35 * citation_score
        total += final_score

        print(f"\nCase {i}: {case['question']}")
        print(f"Tickers: {', '.join(case['tickers'])}")
        print(f"Mode: {result.mode}")
        print(f"Keyword coverage: {coverage:.2f}")
        print(f"Citation score: {citation_score:.2f} ({len(result.citations)} citations)")
        print(f"Final quality score: {final_score:.2f}")

    avg = total / len(SAMPLE_CASES)
    print(f"\nAverage quality score across sample cases: {avg:.2f}")
    if avg >= 0.75:
        print("Assessment: Good baseline quality for prototype stage.")
    elif avg >= 0.55:
        print("Assessment: Moderate quality; improve prompts and retrieval filtering.")
    else:
        print("Assessment: Low quality; tune chunking and ranking before demo.")


if __name__ == "__main__":
    run()

