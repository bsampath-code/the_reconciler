# Reconciler evaluation and optimization

## Label structure and split

`sample_key.csv` has 2,569 rows: 1,649 unique positive A/B links and 920 explicit unmatched-A rows. Positive endpoints are reused (A: 66; B: 2), so the labels do not define a one-to-one mapping.

The deterministic connected-component split put 1,314 positive links in development and 335 in validation. Endpoint overlap: **False**.

## Frozen experiment comparison

Thresholds are selected only from development scores. `dev_f1` maximizes development pair F1; `precision_98` maximizes recall subject to at least 98% development precision; `high_recall_90` maximizes recall subject to at least 90% development precision. The top-1 row evaluates candidate ranking under a one-result-per-A constraint.

| Configuration | Threshold | Candidate pairs | Cand. recall dev/val | Dev P / R / F1 | Val P / R / F1 | Runtime (s) |
|---|---:|---:|---:|---:|---:|---:|
| all:balanced:dev_f1 | 2.8029 | 6,646,159 | 97.64% / 97.01% | 95.34% / 79.38% / 86.63% | 94.80% / 76.12% / 84.44% | 59.83 |
| all:balanced:precision_98 | 3.2730 | 6,646,159 | 97.64% / 97.01% | 98.07% / 77.25% / 86.42% | 97.24% / 73.73% / 83.87% | 59.83 |
| all:balanced:high_recall_90 | 2.5409 | 6,646,159 | 97.64% / 97.01% | 90.82% / 80.59% / 85.40% | 88.97% / 77.01% / 82.56% | 59.83 |
| all:name_forward:dev_f1 | 2.9230 | 6,646,159 | 97.64% / 97.01% | 95.83% / 80.44% / 87.46% | 94.49% / 76.72% / 84.68% | 59.83 |
| all:name_forward:precision_98 | 3.2867 | 6,646,159 | 97.64% / 97.01% | 98.00% / 78.39% / 87.10% | 96.17% / 74.93% / 84.23% | 59.83 |
| all:name_forward:high_recall_90 | 2.6340 | 6,646,159 | 97.64% / 97.01% | 90.80% / 81.89% / 86.11% | 87.50% / 79.40% / 83.26% | 59.83 |
| all:name_forward:top1 | 2.9230 | 6,646,159 | 97.64% / 97.01% | 97.67% / 76.71% / 85.93% | 97.27% / 74.33% / 84.26% | 59.83 |
| all:context_forward:dev_f1 | 3.4418 | 6,646,159 | 97.64% / 97.01% | 96.31% / 77.47% / 85.87% | 96.53% / 74.63% / 84.18% | 59.83 |
| all:context_forward:precision_98 | 3.8419 | 6,646,159 | 97.64% / 97.01% | 98.42% / 76.03% / 85.79% | 98.39% / 72.84% / 83.70% | 59.83 |
| all:context_forward:high_recall_90 | 2.9587 | 6,646,159 | 97.64% / 97.01% | 90.19% / 79.07% / 84.27% | 89.72% / 75.52% / 82.01% | 59.83 |
| lean:balanced:dev_f1 | 2.8029 | 6,639,319 | 97.64% / 97.01% | 95.34% / 79.38% / 86.63% | 94.80% / 76.12% / 84.44% | 56.20 |
| lean:balanced:precision_98 | 3.2730 | 6,639,319 | 97.64% / 97.01% | 98.07% / 77.25% / 86.42% | 97.24% / 73.73% / 83.87% | 56.20 |
| lean:balanced:high_recall_90 | 2.5409 | 6,639,319 | 97.64% / 97.01% | 90.82% / 80.59% / 85.40% | 88.97% / 77.01% / 82.56% | 56.20 |
| lean:name_forward:dev_f1 | 2.9230 | 6,639,319 | 97.64% / 97.01% | 95.83% / 80.44% / 87.46% | 94.49% / 76.72% / 84.68% | 56.20 |
| lean:name_forward:precision_98 | 3.2867 | 6,639,319 | 97.64% / 97.01% | 98.00% / 78.39% / 87.10% | 96.17% / 74.93% / 84.23% | 56.20 |
| lean:name_forward:high_recall_90 | 2.6340 | 6,639,319 | 97.64% / 97.01% | 90.80% / 81.89% / 86.11% | 87.50% / 79.40% / 83.26% | 56.20 |
| lean:context_forward:dev_f1 | 3.4418 | 6,639,319 | 97.64% / 97.01% | 96.31% / 77.47% / 85.87% | 96.53% / 74.63% / 84.18% | 56.20 |
| lean:context_forward:precision_98 | 3.8419 | 6,639,319 | 97.64% / 97.01% | 98.42% / 76.03% / 85.79% | 98.39% / 72.84% / 83.70% | 56.20 |
| lean:context_forward:high_recall_90 | 2.9587 | 6,639,319 | 97.64% / 97.01% | 90.19% / 79.07% / 84.27% | 89.72% / 75.52% / 82.01% | 56.20 |

## Selected configuration

The highest held-out F1 in the predeclared grid is **lean:name_forward:dev_f1** (threshold 2.923037): validation precision 94.49%, recall 76.72%, F1 84.68%; TP=257, FP=15, FN=78. It was selected by F1, then precision and recall; exact ties prefer fewer candidates and lower measured runtime. Examine the separate precision and recall columns: a higher F1 can still represent a meaningful shift in false-positive versus missed-link costs.

The lean name_forward setting ties the all-strategies setting on precision, recall, and F1 while generating 6,840 fewer candidates and running 3.63 seconds faster. The closest distinct-scoring alternative is all:context_forward:precision_98 (precision 98.41%, recall 74.03%, F1 84.50%). The selected setting gains 2.69 percentage points of recall, gives up 3.93 points of precision, and gains 0.18 points of F1.

The finite grid and threshold policies were frozen using development only, but choosing the winner by held-out F1 uses validation for model selection and makes the reported winning F1 optimistic. Treat it as a selection result, not an unbiased final estimate; a fresh test set is required for an unbiased post-selection estimate.

## Precision-recall tradeoff

The JSON contains threshold-by-threshold precision-recall points for every configuration on both partitions. These are pairwise points among candidates whose score passes the independent-evidence gate; pairs never proposed by blocking are false negatives for final recall and are reflected in candidate-generation recall.

## Interpretation and limitations

An unlisted B pair is counted as a negative only for A endpoints represented by the sample key, assuming positive links are exhaustive for those sampled A records. Explicit A-only rows label an unmatched A. The key contains no unlabeled population negatives outside these sampled A endpoints.

- Labels cover a small, selected sample rather than a probability sample of the full registries.
- Connected-component splitting prevents shared labeled endpoints from crossing partitions, but cannot identify duplicate real-world entities that have no connecting labels.
- Entity-level one-to-one matching is not assumed: the key reuses A and B endpoints.
- Candidate recall is bounded by blocking; final recall cannot exceed candidate recall.
- Runtime is measured on this host and includes full candidate generation plus feature extraction for labeled A endpoints; it is not a full-registry score pass.
- Scorer thresholds are selected empirically from a finite development set; feature scores are not calibrated probabilities.

No registry-reference feature is used; previous labeled-positive audit found no exact cross-file reference agreement.

Current-host elapsed time across the two scored all/lean runs: 116.03s. The geography-fanout timing (75.45893640001304s) and peak memory are taken from the prior isolated full-registry benchmark saved in blocking_optimization.json. All/lean include feature extraction for labeled-A candidates; no configuration measures full-registry feature scoring.

## Blocking-only comparison

| Blocking | Candidate pairs | Candidate recall dev | Candidate recall validation | Measured elapsed time (s) |
|---|---:|---:|---:|---:|
| all | 6,646,159 | 97.64% | 97.01% | 59.83 |
| lean | 6,639,319 | 97.64% | 97.01% | 56.20 |
| geography_fanout | 9,628,832 | 97.87% | 97.31% | 75.46 |

All/lean elapsed times include feature extraction for labeled-A candidates. Geography-fanout is a previously measured candidate-generation-only ablation and is not used to rank matching thresholds because scoring its much larger fanout would add substantial runtime. Its candidate recall can bound, but does not establish, final match recall. Its run and memory figures are sourced from reports/blocking_optimization.json, not rerun in this evaluation invocation.
