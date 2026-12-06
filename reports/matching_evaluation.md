# Matching model evaluation

## Method

Three fixed, transparent weighted feature sets are compared. Development selects the model and threshold by pairwise F1, then precision, then higher threshold. No fitted coefficients or validation-guided changes are used.

Deterministic connected-component split from reconciler.blocking.split_sample_key; A and B endpoints do not cross partitions.

Each scorer requires at least one independent location, address, or date signal. Exact/core names and blocking provenance alone cannot accept a match. Missing fields have no negative weights. Conflicting jurisdiction and date evidence reduces the score.

## Development comparison

| Approach | Dev threshold | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| balanced | 2.802882 | 1,043 | 51 | 271 | 95.3382% | 79.3760% | 86.6279% |
| name_forward | 2.923037 | 1,057 | 46 | 257 | 95.8296% | 80.4414% | 87.4638% |
| context_forward | 3.441794 | 1,018 | 39 | 296 | 96.3103% | 77.4734% | 85.8709% |

## Held-out validation

Selected on development: **name_forward**, threshold **2.923037**.

Validation pair metrics: **precision 94.4853%**, **recall 76.7164%**, **F1 84.6787%** (TP=257, FP=15, FN=78; 272 pairs predicted from 335 labeled positive pairs).

The model and threshold were fixed using development labels before validation scoring; validation results did not affect selection. The full validation candidate pass scored only candidate pairs whose A endpoint belongs to the held-out labeled sample.

## Scope and limits

Pairwise precision treats an unlisted B pair as negative only for sampled A records classified by sample_key. This is valid only if the positive links are exhaustive for each matched sampled A; unlisted pairs elsewhere in the registries are not treated as negatives.

Excluded: exact nonmissing registry_ref equality was observed in 0 of 1,649 labeled positive pairs.

Full candidate pairs: 6,646,159. Development sample-A candidate pairs scored: 259,563; validation sample-A candidate pairs scored: 67,018.

Measured generation plus sample scoring time: 62.22s; feature extraction for sampled candidate pairs: 17.05s.

The published pair precision/recall/F1 are conditional on complete positive-link labels for the sampled A records. They are not claims about all 50,000 records or about matching decisions outside that labeled scope.
