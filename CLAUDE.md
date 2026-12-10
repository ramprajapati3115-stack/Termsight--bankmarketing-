# CLAUDE.md: TermSight (Bank Marketing Subscription Prediction)

## GOAL
Deliver **TermSight**, a complete, reliable and cost-effective AI/ML project for the AI/ML Campus Recruitment 2026 assessment, **Set E: Bank Marketing Subscription Prediction**.

**Success means:**
1. Every required task (1-6) scores full marks (70/70), plus the FastAPI bonus (+5).
2. The core is reproducible and leakage-safe, and needs no network and no paid API.
3. The GenAI layer is optional, grounded, cheap, and never changes the core prediction contract.
4. The candidate can explain every line in the interview (run `predict.py` live, explain a misclassification).

## NON-NEGOTIABLE RULES (from the assessment PDF)
- Python 3.10+, standard open-source libraries, no GPU.
- **80/20 stratified split, `random_state=42`**. The test set is used **once**, for final evaluation only.
- **5-fold `StratifiedKFold(shuffle=True, random_state=42)`** on training data only.
- Every fitted transform (imputer, scaler, encoder) lives **inside a `Pipeline`**.
- Thresholds and model selection are decided on training or out-of-fold data, never on the test set.
- Save the **complete** preprocessing + model pipeline with `joblib`.
- Disclose AI assistance in the README. No private personal or banking data.
- **Never use `duration`** (it is only known after a call ends, so it leaks the outcome).

## TASKS
| Task | Marks | Deliverable | Status |
|---|---|---|---|
| T1 EDA: types, counts, target, unknowns, unusual values, class plot, 2+ rate plots, leakage discussion | 15 | `eda.py` -> `reports/eda_summary.md`, figures | code done |
| T2 Preprocessing: drop `duration`, 80/20 split, `ColumnTransformer` + `OneHotEncoder(handle_unknown="ignore")` | 10 | `termsight/features.py`, `train.py` | code done |
| T3 Models: dummy, Logistic Regression, Random Forest with 5-fold CV; imbalance discussion | 15 | `termsight/models.py`, `reports/cv_results.csv` | code done |
| T4 Evaluation: accuracy, P/R/F1 for "yes", confusion matrix, average precision, "always no" argument, threshold vs workload | 15 | `reports/RESULTS.md`, `threshold_table_test.csv`, `REPORT.md` | code done |
| T5 `predict.py`: full record, yes/no + probability, unseen categories, no `duration` | 10 | `predict.py`, `termsight/validation.py`, `examples/` | code done |
| T6 README: requirements, install, commands, source, CV, metrics, decisions, limitations | 5 | `README.md` | done (fill numbers after training) |
| Bonus FastAPI `/predict` | +5 | `api.py` | code done |
| GenAI: RAG playbook + Claude call brief | - | `termsight/genai/` | code done |

### Remaining steps (run by the candidate; **training was deliberately not run while building**)
1. `pip install -r requirements.txt`
2. `python download_data.py && python eda.py && python train.py`
3. Copy the final metrics table from `reports/RESULTS.md` into the README section "Results".
4. `python -m pytest -q` and run the commands in the README to confirm.

## ARCHITECTURE PRINCIPLES
1. **Core first, GenAI second.** The scikit-learn pipeline is the product. The LLM only explains a prediction. The ML result is always returned, even if the LLM is down.
2. **Reliability:** input validation with clear errors and exit codes; pytest tests; SDK retries and timeouts; typed API error handling; refusal handling with server-side fallback; JSON-schema outputs; template fallback.
3. **Cost-effectiveness:**
   - Free local retrieval (TF-IDF) by default.
   - The LLM is called only when it adds value (an explicit `--explain`).
   - Disk cache, so an identical prompt is never billed twice.
   - `effort=low` and small `max_tokens`.
   - The model can be swapped through `LLM_MODEL` (`claude-haiku-5-5` is the cheapest).
   - Token usage is logged to `.cache/llm/usage.jsonl`.
   - No model training or fine-tuning of LLMs: pre-trained models plus RAG.
4. **Security and privacy:** customer records are treated as untrusted data; no secrets in code (`ant auth login` or `ANTHROPIC_API_KEY`).

## CONVENTIONS FOR CLAUDE WHEN WORKING HERE
- Run scripts from this project's root (where this file lives).
- Constants live in `termsight/config.py`; don't hard-code seeds, paths or thresholds elsewhere.
- Any new fitted step goes inside the Pipeline. Any new metric goes into `train.py` -> `RESULTS.md`.
- Default Claude model: `claude-opus-5-5`, effort `low`. Keep LLM code in `termsight/genai/` only.
- Don't commit `data/`, `artifacts/` or `.cache/`.
- Before saying "done": tests pass, `predict.py` runs on every file in `examples/`, README numbers match `RESULTS.md`.
