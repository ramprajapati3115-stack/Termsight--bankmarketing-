# TermSight: pre-call term-deposit propensity (Set E, Bank Marketing)

TermSight ranks bank customers by how likely they are to subscribe to a term deposit, **before** anyone calls them. Because of that, it never uses `duration` (how long the call lasted), which is only known after the call.

TermSight has two layers:

| Layer | What it does | Needed for the assessment? |
|---|---|---|
| **Core ML** (`train.py`, `predict.py`) | scikit-learn Pipeline: ColumnTransformer + OneHotEncoder + Logistic Regression / Random Forest, 5-fold stratified CV, tuned threshold, joblib artifact | **Yes**: covers Tasks 1-6 |
| **GenAI add-on** (`--explain`) | RAG over a campaign playbook plus a Claude-written call brief with JSON-schema output; falls back to a template when no LLM is available | No (optional extra) |

## 1. System requirements
- Python 3.10 or later (developed on 3.14), Windows/macOS/Linux, no GPU.
- About 200 MB disk for the dependencies. Training takes under 1 minute on a laptop CPU.

## 2. Install
```bash
python -m venv .venv
.venv\Scripts\activate            # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
# optional GenAI layer:
pip install -r requirements-genai.txt
```

## 3. Get the data
```bash
python download_data.py           # fetches bank-additional.csv (4,119 rows) from UCI
```
Source: UCI Machine Learning Repository, Bank Marketing, https://archive.ics.uci.edu/dataset/222/bank+marketing
(Moro, Cortez & Rita, 2014). The project uses `bank-additional.csv`, which is semicolon-delimited.

## 4. Run
```bash
python eda.py                     # Task 1  -> reports/eda_summary.md + reports/figures/
python train.py                   # Tasks 2-5 -> artifacts/model.joblib, reports/RESULTS.md
python predict.py --json examples/customer_example.json
python predict.py --json examples/customer_unseen_category.json   # unseen job -> warning, no crash
python predict.py --json examples/customer_with_duration.json     # duration ignored, shown in warnings
python -m pytest -q               # input-validation tests (no model needed)
uvicorn api:app --port 8000       # bonus FastAPI: POST /predict, GET /health
```
Example output:
```json
{"prediction": "no", "probability_yes": 0.1832, "threshold": 0.31, "model": "logistic_regression",
 "uses_duration": false, "warnings": []}
```
The numbers above only show the shape of the output. The real values come from your own training run.

### Optional: GenAI call brief
```bash
ant auth login                    # or set ANTHROPIC_API_KEY
python predict.py --json examples/customer_example.json --explain
```
Settings: `LLM_MODEL` (default `claude-opus-5-5`; `claude-haiku-5-5` is the cheapest), `LLM_EFFORT` (default `low`), `LLM_PROVIDER=off` (template only, no cost), `RAG_BACKEND=hf` (Hugging Face embeddings instead of TF-IDF).

## 5. Design decisions (summary; full reasoning in REPORT.md)
| Decision | Why |
|---|---|
| Drop `duration` before the split | Post-call leakage: it doesn't exist at planning time |
| Drop exact duplicate rows before the split | The same row must not appear in both train and test |
| Keep `unknown` as its own category | Not disclosing (for example `default=unknown`) is itself informative |
| `pdays=999` turned into a flag plus NaN, then median-imputed in the pipeline | 999 is a code meaning "never contacted", not a real number of days |
| All transforms inside `Pipeline` / `ColumnTransformer` | CV refits imputers, scalers and encoders on each training fold, so nothing leaks |
| `OneHotEncoder(handle_unknown="ignore")` | Unseen categories at inference don't crash |
| Primary CV metric: average precision | About 11% positives, so accuracy is misleading |
| Selection: best CV average precision, and Logistic Regression wins ties (within 0.01) | Easier to explain to the business and the interviewer |
| Threshold tuned on out-of-fold **train** predictions (max F1) | The test set stays untouched until the final evaluation |

## 6. Results
`train.py` writes the real numbers to `reports/RESULTS.md`, `reports/cv_results.csv`, `reports/threshold_table_test.csv` and `artifacts/model_meta.json`. Copy the final table here after you run it.

## 7. Known limitations
- 4,119 rows, about 450 positives: metric variance is noticeable (see the CV std).
- `campaign` includes the current contact, so there is slight residual leakage. It's documented, not removed.
- Macro-economic features carry the period's economic climate. If they move outside the 2008-2010 range, the model needs monitoring and retraining.
- The playbook used for the call brief is illustrative and was written for this project, not a real bank policy.

## 8. Project layout
```
train.py  predict.py  eda.py  api.py  download_data.py
termsight/      config, data, features, models, evaluation, validation
termsight/genai llm_client (Claude SDK), rag (TF-IDF / HF retriever), call_brief, knowledge/*.md
examples/       3 example customer records
tests/          pytest input-validation tests
reports/        generated EDA, CV, test metrics and figures
```

## 9. AI-assistance disclosure
The assessment requires this. Parts of this project's scaffolding were drafted with an AI assistant (Claude). The candidate has reviewed, run and can explain every step.
