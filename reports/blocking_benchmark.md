# Problem A candidate-generation benchmark

## Method

Candidate generation uses multiple independent inverted-index blocks. It does not compare the full A×B Cartesian product. The selected base fanout is scaled by strategy: exact/core/address blocks get more room, while noisy n-gram and phonetic blocks get less. Only an oversized block is skipped; other independent blocks remain active. Candidate pairs are deduplicated and retain strategy provenance.

Labeled pairs are split by deterministic SHA-256 assignment of bipartite connected components. A/B endpoints and associated unmatched A labels remain within one partition. Configuration selection uses development recall only; validation is evaluated once for the selected cap.

## Data and split

- Registry A: 50,000 records; registry B: 50,000 records.
- Labeled positive pairs: 1,649; explicit unmatched A records: 920.
- Development: 1,314 positive pairs across 1,961 groups; 705 unmatched A records.
- Validation: 335 positive pairs across 537 groups; 215 unmatched A records.

## Development cap sweep

| Max pairs per block | Candidates | Candidate reduction | Development recall | Runtime (s) |
|---:|---:|---:|---:|---:|
| 250 | 530,523 | 99.45920% | 1,292/1,314 (98.32572%) | 7.319 |
| 500 | 797,249 | 99.18731% | 1,297/1,314 (98.70624%) | 8.284 |
| 1,000 | 1,105,759 | 98.87282% | 1,300/1,314 (98.93455%) | 9.297 |
| 2,000 | 1,447,196 | 98.52477% | 1,301/1,314 (99.01065%) | 13.495 |

## Selected configuration

Selected maximum fanout: **2,000 pairs per block**.

- Candidate pairs: **6,646,159** from a Cartesian space of 2,500,000,000.
- Candidate reduction: **99.73415%** (candidate/pair-space ratio 0.26584636%).
- Development candidate recall: **1,301/1,314 (99.01065%)**.
- Held-out validation candidate recall: **325/335 (97.01493%)**.
- All labeled pairs: 1,608/1,649 (97.51364%); descriptive only, not a held-out estimate.
- Candidate generation runtime: **62.557 seconds**.
- Peak process RSS: **1004.98 MiB**. Peak process resident set for the whole benchmark process, including CSV inputs, dev sweep, and full candidate generation.

## Strategy contributions

Counts are unique pairs first emitted by each strategy; pairs can appear under several strategies.

| Strategy | Unique pairs | Shared blocks | Skipped broad blocks | Potential block pairs |
|---|---:|---:|---:|---:|
| exact_name | 24,819 | 22,064 | 0 | 24,819 |
| core_name | 24,822 | 22,066 | 0 | 24,822 |
| token | 3,722 | 1,029 | 486 | 177,936,276 |
| char_ngram | 6,591 | 1,568 | 865 | 1,710,907,843 |
| prefix | 411,181 | 10,942 | 270 | 20,411,363 |
| phonetic | 2,958 | 559 | 375 | 194,067,974 |
| city_token | 506,769 | 21,102 | 980 | 3,213,935 |
| jurisdiction_token | 531,516 | 5,090 | 572 | 15,358,653 |
| city_jurisdiction_name | 491,787 | 19,901 | 831 | 2,704,960 |
| city_jurisdiction | 189,127 | 110 | 59 | 36,768,229 |
| city_jurisdiction_year | 201,327 | 4,598 | 0 | 201,327 |
| city_year | 240,247 | 4,712 | 0 | 240,247 |
| jurisdiction_year | 1,145,011 | 710 | 0 | 1,145,011 |
| incorporation_year | 0 | 71 | 71 | 13,487,614 |
| year_suffix | 765,914 | 1,066 | 67 | 1,087,234 |
| city_suffix | 347,361 | 537 | 111 | 26,494,113 |
| jurisdiction_suffix | 9,065 | 151 | 20 | 97,527,039 |
| city_jurisdiction_suffix | 2,994,110 | 515 | 38 | 22,271,407 |
| address_exact | 11,056 | 7,462 | 0 | 11,056 |
| address_bigram | 283,706 | 4,494 | 264 | 32,592,431 |
| address_token | 0 | 475 | 475 | 94,969,396 |
| abbreviation_signature | 545,485 | 4,033 | 251 | 1,093,749 |
| first_last_token | 130,796 | 17,105 | 0 | 130,796 |

## Interpretation and caveats

- Candidate recall measures whether labeled matches enter the candidate set. It is not match precision and does not validate whether unlisted pairs are negative.
- The 920 explicitly unmatched A labels are not positive-pair recall cases; they are useful for downstream false-positive checks within that sample.
- Strategy provenance is included in each candidate pair for diagnostics and later scoring.
- Input CSV files were read only.
