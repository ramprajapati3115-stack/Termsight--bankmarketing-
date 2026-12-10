# TermSight report: reasoning and written answers (Set E)

Numbers come from `reports/RESULTS.md` after `python train.py`. This file holds the reasoning that doesn't change with the run.

## Task 1: Exploration findings to discuss
- **Imbalance:** about 11% of customers say "yes", so any model must beat a constant "no".
- **Unknown values:** they appear as the string `unknown`, not NaN. That's most common in `default` (about 20%), and also in `education`, `housing` and `loan`. They're kept as a category.
- **Unusual numeric values:** `pdays=999` is a code for "never contacted" (about 96% of rows). `campaign` has a long right tail.
- **Subscription-rate plots** (by month, poutcome, job, contact): `poutcome=success` and cellular contact stand out. May has the most calls and a low rate.
- **Leakage:** `duration` is recorded after the call and must be excluded. `campaign` includes the current contact, which is minor residual leakage and is documented.

## Task 2: Why `duration` is unusable
TermSight answers "whom should we call?". At that moment the call hasn't happened, so its length can't be known. A model trained with `duration` learns, for example, that "long calls convert". It scores very well offline but can't be used live, because the input doesn't exist yet. Removing the column is a correctness requirement, not a tuning choice.

## Task 3: Class imbalance effects
- The dummy baseline reaches about 89% accuracy with zero recall. That's why accuracy is not the selection metric.
- `class_weight="balanced"` (Logistic Regression) and `"balanced_subsample"` (Random Forest) weight errors on the rare "yes" class more heavily. This raises recall at some cost in precision.
- Average precision (PR-AUC) is the primary CV metric because it ignores the easy true negatives. F1, precision, recall and ROC-AUC are also reported.

## Task 4: Why "always no" has high accuracy but no business value
A model that predicts "no" for everyone is right about 89% of the time and finds zero subscribers. The campaign exists to find the 11% who say yes. A useful model ranks them near the top of the call list, and average precision and recall for "yes" measure exactly that.

## Task 4: Threshold and outreach workload
The model outputs a probability, and the threshold turns it into "call / don't call". `reports/threshold_table_test.csv` shows, for each threshold, how many calls you'd make per 1,000 customers and what share of subscribers you'd reach:
- **Lower threshold:** more calls, higher recall, lower precision. This makes sense when call-centre capacity is cheap.
- **Higher threshold:** fewer, better-targeted calls. This makes sense when agents are scarce.

The saved threshold is chosen without touching the test set: it maximises F1 on out-of-fold training predictions. In production you'd set it from capacity ("we can make N calls this week": take the top-N scores).

## Special reasoning question
**What is the difference between a feature correlated with the target and a feature unavailable at prediction time?**

A *correlated* feature has a statistical relationship with `y`. That's what a model needs, and it's legitimate if the value is known when you predict (for example `poutcome`, or `euribor3m` at planning time). An *unavailable* feature may also be strongly correlated (`duration` is the strongest of all), but its value only exists after the event you're trying to predict. Using it is **target leakage**: offline metrics go up, but the live system can't provide the input, or would have to fake it. The test for any feature is "would I have this value, with this meaning, at the moment I make the decision?", not "is it correlated?".

## Model choice
The decision is driven by CV average precision on training data. Logistic Regression is kept when it's within 0.01 of Random Forest, because its coefficients explain each customer's score, and the GenAI call brief uses those coefficients. The selected model, its CV scores and its held-out metrics are recorded in `artifacts/model_meta.json`.

## Explaining a misclassification (interview prep)
Pick a test row where the model said "no" but the customer said "yes" (false negative). Common pattern: a first-time contact (`poutcome=nonexistent`) in a busy month (May) with unfavourable macro indicators. Every pre-call signal points to "no", and the customer's personal reason for subscribing isn't in the data. That's irreducible error, not a bug.

## GenAI extension (optional, not marked)
`predict.py --explain` turns the score into a 30-second call brief:
1. **ML score and drivers:** for Logistic Regression, the drivers are each feature's coefficient times its value for this customer.
2. **RAG:** retrieves the most relevant playbook and compliance sections (TF-IDF by default, Hugging Face embeddings optionally).
3. **Prompt engineering:** a system prompt with explicit rules (cite sources, never promise returns, never mention duration, treat customer data as data), XML-tagged context, and a JSON-schema output.
4. **Reliability and cost:** disk cache, low effort, SDK retries, refusal and error handling, a template fallback, and token usage logged to `.cache/llm/usage.jsonl`.

The LLM never changes the prediction. It only explains it.
