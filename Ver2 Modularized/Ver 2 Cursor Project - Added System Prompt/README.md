# AI Earnings Call Analyst (Supermarket Sector)

This project provides a simple, testable prototype for the supermarket-focused earnings call analyst workflow.

## What was added

- Agent workflow with query routing:
  - `single_company` mode
  - `comparison` mode (auto-selected for multi-ticker or "compare/vs" questions)
- Citation output from retrieved PDF chunks
- Streamlit UI for interactive Q&A
- Sample-case quality evaluation script

## Files

- `app.py` - Streamlit UI
- `earnings_analyst/engine.py` - ingestion, retrieval, routing, answer generation, citations
- `evaluate_sample_cases.py` - quality scoring for sample prompts
- `requirements.txt` - dependencies

## Run

1. Install dependencies:
   - `pip install -r requirements.txt`
2. (Optional) add OpenAI key for LLM synthesis:
   - `export OPENAI_API_KEY=...`
3. Start app:
   - `streamlit run app.py`
4. Run evaluation:
   - `python evaluate_sample_cases.py`

If no OpenAI key is configured, the app still works in retrieval-only fallback mode.

