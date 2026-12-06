# Evaluation methodology audit and nested results

## Audit of the earlier evaluation

The earlier evaluator fixed a finite grid and tuned each threshold on development data, but then chose the reported winner by the same held-out validation F1 it reported. Therefore the prior 84.68% F1 (P=94.49%, R=76.72%, TP=257, FP=15, FN=78) is an **exploratory validation result**, not an unbiased final estimate. The prior `evaluation_results.json`, `threshold_experiments.csv`, and `evaluation_report.md` are preserved unchanged.

The old sample key has 1,649 positive links and 920 explicit unmatched-A records. Endpoints are reused (66 A and 2 B endpoints have multiple positive links), so one-to-one matching assumptions would be incorrect. Unlisted B pairs are treated as negatives only for sampled A endpoints under the key-exhaustiveness assumption.

## Nested protocol

5-fold outer / 3-fold inner group-aware nested CV; each group is a connected component of the labeled A/B bipartite match graph. Inner OOF results select blocking, fixed weight set, feature subset and threshold. Outer test groups are scored once after choices are frozen.

The run used 5 outer folds and 3 inner folds. It formed 2,498 connected components from positive A/B edges plus singleton unmatched endpoints, assigned whole components deterministically, and checked endpoint disjointness at outer and inner levels.

Inner OOF folds selected between all/lean blocking, three fixed scorer weight sets, three feature sets (`all_features`, `no_dates`, `no_address`), and two threshold policies (`max_f1`, `high_recall_90`). The outer fold was scored only after that choice and threshold were frozen. No outer labels were included in inner scoring.

`FeatureExtractor` prepares the fold's candidate endpoints and training endpoints. Token document frequency and common-name frequency are fitted only from training-fold A/B endpoint IDs. The city vocabulary used to resolve city text embedded in addresses is also fitted from the training-fold endpoints. Name/address normalization is deterministic. Candidate block indexes and fanout checks use the complete unlabeled A/B tables as the inference candidate universe and do not use sample-key labels; this is transductive evaluation of the supplied registry pair.

## Results

### Outer fold metrics

| Fold | Positive links | Candidate recall | Precision | Recall | F1 | Selected config |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 330 | 97.27% | 96.93% | 76.67% | 85.62% | all:name_forward:all_features:max_f1 |
| 2 | 330 | 98.18% | 94.78% | 76.97% | 84.95% | all:name_forward:all_features:max_f1 |
| 3 | 330 | 96.97% | 96.28% | 78.48% | 86.48% | all:name_forward:all_features:max_f1 |
| 4 | 330 | 96.67% | 99.25% | 80.61% | 88.96% | all:name_forward:all_features:max_f1 |
| 5 | 329 | 98.48% | 96.01% | 80.55% | 87.60% | all:name_forward:all_features:max_f1 |

Macro mean across outer folds: precision 96.65%, recall 78.65%, F1 86.72%.

Pooled outer predictions: precision 96.65%, recall 78.65%, F1 86.73% (TP=1,297, FP=45, FN=352). Candidate-generation recall is reported separately in each fold; pooled final recall cannot exceed it.

Mean outer-fold candidate-generation recall: 97.51% (fold range 96.67%–98.48%).
On each fold's inner-selected blocking/weight/feature model, the predeclared `max_f1` versus `high_recall_90` threshold policies produced macro mean P/R/F1 of 96.65%/78.65%/86.72% and 91.23%/80.84%/85.72%, respectively. This paired sensitivity comparison addresses recall/precision tradeoffs without choosing a threshold from the outer labels.

## Runtime

Prior-split candidate reconstruction: 15.23s. Non-city candidate generation for labeled A endpoints: 12.04s. Inner CV total (including fold-fitted city blocking): 367.09s. Outer fold total (including fold-fitted city blocking): 165.35s. Prior-split error analysis: 29.05s. Total measured evaluation runtime: 588.76s.

## Limits

- Only 1,649 positive labeled links and 920 explicit unmatched-A records are available; each outer test fold contains roughly one fifth of this limited, selected sample.
- Connected components prevent known endpoint leakage, but cannot group duplicate real-world entities that have no connecting sample-key edge.
- Pair precision assumes the key exhaustively lists positive B links for every sampled matched A; no labels cover the full unsampled population.
- Weight sets are fixed transparent scorers, not fitted coefficients. Nested selection chooses among them and feature ablations, but uncertainty remains high.
- The outer-fold estimates include candidate generation recall. The full registry is used to build candidates, while matching metrics are calculated only on labeled A endpoints.
- Fold-specific city/address block generation is repeated for each inner and outer split. Runtime is the evaluation workload, not a single production run or a probability-sample population evaluation.

Deterministic name/address normalization and the non-city block index use the full unlabeled registries. The address-to-city vocabulary is rebuilt from each inner/outer training fold. Block construction uses full-universe postings for realistic fanout decisions, but no sample-key labels are used. Thus the estimates are group-safe for labeled entities but transductive with respect to the unlabeled registry contents; they do not estimate performance on a wholly unseen future registry distribution.
