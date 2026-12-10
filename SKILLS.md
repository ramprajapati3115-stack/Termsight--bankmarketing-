# SKILLS.md: the Gen AI skill map used to build TermSight

This file follows the roadmap "How to start Gen AI" (Sections 1-4). For every skill it lists **what you must know** and **where it's used** in TermSight, so each one can be shown live in the interview.

---

## Section 1: Fundamentals

### 1.1 Python
- **Know:** functions, modules and packages, classes, dataclasses, type hints, `pathlib`, `argparse`, exceptions, context managers, f-strings, comprehensions, virtual environments, `pip`, `pytest`.
- **Used:** the project is a package (`termsight/`). There is a CLI with `argparse`, a custom exception (`RecordError`), an `asynccontextmanager` (FastAPI lifespan) and a pytest suite.

### 1.2 NumPy
- **Know:** ndarrays, vectorised operations, broadcasting, boolean masks, `argsort`, dot products, random seeds.
- **Used:** threshold sweeps (`np.arange`), per-customer logistic contributions (`row * coef`) in `call_brief.py`.

### 1.3 Pandas
- **Know:** `read_csv` (separators, quoting), `dtypes`, `describe`, `value_counts`, `groupby().agg`, `duplicated` / `drop_duplicates`, `.map`, `.str` methods, missing-value handling, `to_markdown`.
- **Used:** semicolon-delimited CSV and "unknown" category analysis in `eda.py`.

### 1.4 Data visualisation
- **Know:** matplotlib figures and axes, bar charts, histograms, confusion-matrix and PR-curve displays, headless rendering (`Agg`).
- **Used:** class distribution, subscription rate by month/job/poutcome/contact, confusion matrix, PR curve.

### 1.5 Machine learning (basics)
- **Know:**
  - supervised classification; train/test split; stratification
  - cross-validation; data leakage (target leakage, preprocessing leakage)
  - Pipelines and ColumnTransformer; one-hot encoding; scaling; imputation
  - class imbalance; dummy baselines
  - metrics: accuracy, precision, recall, F1, average precision, ROC-AUC, confusion matrix
  - decision thresholds; model persistence; Logistic Regression, Random Forest
- **Used:** everything in `train.py`. Leakage is the special-question theme: `duration` is dropped because it is only known after the call ends.

### 1.6 Deep learning (basics)
- **Know:** neurons, layers, activations, loss functions, gradient descent, backpropagation, overfitting, regularisation, batch and epoch, pre-trained models and transfer learning.
- **Used:** interview discussion only — TermSight's core model is classic ML (Logistic Regression / Random Forest), not a neural network.

## Section 2: Concepts to deep dive

### 2.1 Neural networks
- **Know:** feed-forward networks, why depth helps, embeddings as learned dense representations, softmax outputs as probabilities.
- **Used:** interview discussion (TermSight's tabular features don't need embeddings; this is contrasted with SpamSentinel's text pipeline).

### 2.2 RNN, LSTM
- **Know:** sequence modelling, hidden state, vanishing gradients, how LSTM gates fix them, and why Transformers replaced RNNs for text.
- **Used:** interview discussion only (not applicable to tabular bank-marketing data).

### 2.3 Model training (project)
- **Know:**
  - reproducible training scripts, seeds, CV-based model selection, hyper-parameter choices
  - threshold tuning on out-of-fold predictions; artifacts and metadata
  - experiment reports; tests
- **Used:** `train.py` writes `model.joblib`, `model_meta.json` (selected model, threshold, CV and test metrics, library versions) and `RESULTS.md`.

## Section 3: Core Gen AI

### 3.1 Transformers
- **Know:** tokenisation; token embeddings; positional encoding; self-attention (query, key, value); multi-head attention; encoder vs decoder vs encoder-decoder; pre-training vs fine-tuning; context window.
- **Used:** Decoder: Claude for generating the call-brief explanation.

### 3.2 LLMs
- **Know:**
  - next-token prediction; instruction tuning and RLHF; reasoning ("thinking") and effort levels
  - hallucination and why grounding is needed
  - context limits; latency and cost per token; model tiers (Opus, Sonnet, Haiku)
  - structured output; refusals and fallbacks
- **Used:** `termsight/genai/llm_client.py`:
  - Claude with JSON-schema output, `effort=low`, refusal handling with server-side fallback
  - cost tracking through the usage log
  - model swap through `LLM_MODEL`

### 3.3 Prompt engineering
- **Know:**
  - system prompts and roles; explicit rules
  - XML-tagged context; few-shot (static and dynamic, retrieved)
  - output schemas; citing sources; asking for calibrated confidence
  - prompt-injection defence (untrusted input as data); keeping prompts short to save tokens
- **Used:** `SYSTEM_PROMPT` in `call_brief.py` — grounded, no promises, no `duration`, cites `[doc N]`.

### 3.4 How AI works (end to end)
- **Know:**
  - data, then features, then a model, then probabilities, then a decision threshold, then action
  - where LLMs fit: explanation, reasoning over context
  - evaluation and monitoring; failure modes: leakage, drift, bias, hallucination
- **Used:** the README and REPORT walk the whole chain and list known limitations and drift risks.

## Section 4: Building

### 4.1 LangChain
- **Know:** LCEL runnables, `PromptTemplate`, the `|` pipe composition, retrievers, output parsing, when a framework helps and when plain SDK code is simpler.
- **Used:** not needed for TermSight's single-shot call-brief generation; plain SDK code is simpler here (contrast with SpamSentinel, which does use LangChain for its multi-step chain).

### 4.2 LLM provider APIs (Anthropic)
- **Know:**
  - chat/messages API shape (system + messages); API keys and auth; retries and timeouts; rate limits
  - streaming; tool / function calling; structured outputs
  - token pricing; caching
- **Used:** the project calls Claude through the official `anthropic` Python SDK:
  - `client.beta.messages.create` with `output_config.format` (JSON schema) and `effort`
  - server-side `fallbacks`
  - typed exceptions (`AuthenticationError`, `RateLimitError`, `APIStatusError`, `APIConnectionError`)
  - `stop_reason` checks (`refusal`, `max_tokens`, `tool_use`)

### 4.3 Hugging Face
- **Know:** the Model Hub, `transformers` pipelines, tokenizers, downloading and caching weights, model cards, licences, CPU inference.
- **Used:** not required for TermSight (tabular data); mentioned for interview contrast with SpamSentinel's sentence-embedding retrieval.

### 4.4 Building chatbots and RAG systems
- **Know:**
  - **RAG:** chunking (one section per chunk); sparse retrieval; top-k; context formatting; grounding and citations; evaluating retrieval
  - **Chatbots:** multi-turn history; tool use; loop limits; error results; guardrails
- **Used:** RAG over a campaign playbook and compliance rules, producing a grounded call brief for an uncertain prediction (`termsight/genai/`).

---

## Cross-cutting GenAI concepts
| Concept | Meaning | Where |
|---|---|---|
| Grounding / anti-hallucination | Answer only from retrieved context; cite it | `call_brief.py` |
| Structured output | JSON schema with enums, so the output is always parseable | `llm_client.py` |
| Guardrails | Rules in the system prompt, schema enums | `call_brief.py` |
| Cost optimisation | Cache, low effort, small `max_tokens`, cheap local retrieval, usage log | `genai/` |
| Reliability | Graceful fallback to ML-only output; retries; timeouts; typed errors | `genai/` |
| RAG vs fine-tuning | Retrieval is cheaper, updatable and explainable, so no LLM fine-tuning is used | REPORT |
| Evaluation | CV, held-out test, threshold tables, misclassification analysis | `train.py` |
| Model cards and documentation | State data, strengths, limits and trade-offs | README |

## Interview checklist
- [ ] Explain why `duration` is leakage.
- [ ] Run `predict.py` on each example file, including an invalid input.
- [ ] Open a misclassified example and explain it.
- [ ] Explain how the threshold changes the outreach workload.
- [ ] Explain RAG step by step: chunk, retrieve, format, prompt, structured answer.
