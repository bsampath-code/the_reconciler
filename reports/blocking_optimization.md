# Candidate-generation optimization experiments

## Method

All 6 experiment configurations are reported. The original ablation matrix was predeclared from prior per-strategy candidate counts. The geography fanout configuration was added only after inspecting development-label misses. No configuration was changed based on validation results. Validation is reported for comparison only; development recall selects the configuration.

The sample key uses the existing deterministic connected-component split: 1,314 positive pairs for development and 335 for held-out validation. Each full-registry run uses a fresh process, so peak RSS is isolated per experiment. The base block fanout is 2,000; the geography fanout experiment explicitly raises only selected strategy limits.

## Experiment results

| Experiment | Store | Candidates | Reduction | Dev recall | Validation recall | Runtime (s) | Peak RSS (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|
| all_strategies | memory | 6,646,159 | 99.7342% | 1,283/1,314 (97.6408%) | 325/335 (97.0149%) | 35.751 | 1011.73 |
| remove_zero_yield | memory | 6,646,159 | 99.7342% | 1,283/1,314 (97.6408%) | 325/335 (97.0149%) | 33.778 | 1011.07 |
| remove_low_yield_fuzzy | memory | 6,639,319 | 99.7344% | 1,283/1,314 (97.6408%) | 325/335 (97.0149%) | 32.250 | 998.47 |
| lean_complementary | memory | 6,639,319 | 99.7344% | 1,283/1,314 (97.6408%) | 325/335 (97.0149%) | 31.662 | 997.64 |
| sqlite_candidate_store | sqlite | 6,646,159 | 99.7342% | 1,283/1,314 (97.6408%) | 325/335 (97.0149%) | 58.365 | 203.43 |
| geography_fanout | sqlite | 9,628,832 | 99.6148% | 1,286/1,314 (97.8691%) | 326/335 (97.3134%) | 75.459 | 204.27 |

Selected using development only: **geography_fanout** (Highest development candidate recall, then fewer candidate pairs, then shorter full-registry runtime.)

## Per-strategy contribution

Coverage counts labeled pairs emitted by each strategy. Strategies overlap; exclusive coverage counts gold pairs whose candidate provenance names only that strategy. The counts are computed from the all-strategies experiment.

| Strategy | Dev pairs covered | Dev exclusive | Validation pairs covered | Validation exclusive | Unique pairs emitted | Potential block pairs | Skipped blocks |
|---|---:|---:|---:|---:|---:|---:|---:|
| exact_name | 956 | 0 | 244 | 0 | 24,819 | 24,819 | 0 |
| core_name | 956 | 0 | 244 | 0 | 24,822 | 24,822 | 0 |
| token | 0 | 0 | 0 | 0 | 3,722 | 177,936,276 | 486 |
| char_ngram | 0 | 0 | 0 | 0 | 6,591 | 1,710,907,843 | 865 |
| prefix | 1,122 | 2 | 288 | 1 | 411,181 | 20,411,363 | 270 |
| phonetic | 0 | 0 | 0 | 0 | 2,958 | 194,067,974 | 375 |
| city_token | 790 | 4 | 196 | 1 | 506,769 | 3,213,935 | 980 |
| jurisdiction_token | 1,044 | 13 | 259 | 4 | 531,516 | 15,358,653 | 572 |
| city_jurisdiction_name | 689 | 0 | 164 | 0 | 491,787 | 2,704,960 | 831 |
| city_jurisdiction | 5 | 0 | 3 | 0 | 189,127 | 36,768,229 | 59 |
| city_jurisdiction_year | 278 | 0 | 74 | 0 | 201,327 | 201,327 | 0 |
| city_year | 325 | 1 | 88 | 0 | 240,247 | 240,247 | 0 |
| jurisdiction_year | 437 | 2 | 102 | 0 | 1,145,011 | 1,145,011 | 0 |
| incorporation_year | 0 | 0 | 0 | 0 | 0 | 13,487,614 | 71 |
| year_suffix | 374 | 1 | 95 | 1 | 765,914 | 1,087,234 | 67 |
| city_suffix | 57 | 0 | 17 | 0 | 347,361 | 26,494,113 | 111 |
| jurisdiction_suffix | 22 | 0 | 5 | 0 | 9,065 | 97,527,039 | 20 |
| city_jurisdiction_suffix | 287 | 6 | 66 | 2 | 2,994,110 | 22,271,407 | 38 |
| address_exact | 273 | 0 | 47 | 0 | 11,056 | 11,056 | 0 |
| address_bigram | 273 | 0 | 47 | 0 | 283,706 | 32,592,431 | 264 |
| address_token | 0 | 0 | 0 | 0 | 0 | 94,969,396 | 475 |
| abbreviation_signature | 880 | 3 | 221 | 2 | 545,485 | 1,093,749 | 251 |
| first_last_token | 1,070 | 0 | 272 | 0 | 130,796 | 130,796 | 0 |

## Bottleneck and changes

The original implementation rebuilt two indexes per strategy, intersected their keys, and scanned every observed city string for each city/address suffix lookup. For every generated match it also performed a Python dictionary lookup/update in a candidate map containing millions of integer pair codes. It repeatedly formed token/gram sets while constructing blocks. Blocking performs no pairwise edit-distance or other string-similarity computation; it creates prefixes, Soundex keys, and n-grams and joins inverted-index postings.

The implementation now does word-boundary suffix lookup over the input words, builds a single side-aware inverted index per strategy, and accepts an explicit strategy subset for controlled ablations while preserving the default full strategy set, deterministic ordering, and provenance. Pair codes remain compact integers with provenance bit masks. The SQLite experiment tests disk-backed deduplication as a memory/runtime tradeoff.

## Measured tradeoffs

The previous full-registry run took 62.56 seconds and peaked at 1,004.98 MiB. The optimized all-strategy memory run took 35.75 seconds (42.8% faster) with the same 6,646,159 candidates and 97.01% validation recall; its 1,011.73 MiB peak was 6.75 MiB higher, so the index refactor alone did not reduce memory.

The `lean_complementary` in-memory ablation retained the same development and held-out recall as all strategies while dropping 6,840 candidates; it took 31.66 seconds and used 997.64 MiB. The disk-backed all-strategy run reduced peak RSS to 203.43 MiB (about 79.8% below the prior run), but took 58.37 seconds.

The development-driven `geography_fanout` experiment raised full-registry development recall by 0.228 percentage points and validation recall by 0.299 points versus the lean run. It admitted 2,989,513 more candidates and took 75.46 seconds. Recall remains below 99%.

No measured configuration simultaneously reaches 99% held-out candidate recall and leaves a comfortable runtime budget for the not-yet-built scoring stage. The geography run leaves about 14.5 seconds of the 90-second end-to-end budget; the fast in-memory run leaves about 58 seconds but stays near 97% validation recall.

## Interpretation and limits

The earlier report's 99.01% development figure was measured on only the development A endpoints against all B endpoints. The city vocabulary is inferred from the active input population, so that subset run does not exactly represent full-registry generation. This report computes both development and validation recall from each full-registry pass; the all-strategy full-registry development recall is 97.64%.

Candidate recall measures labeled positive pairs admitted to later scoring; it is not matching precision. Unlisted key pairs are not assumed negative. Validation metrics are reported for the predeclared ablation grid and geography follow-up and were not used to select or alter them.

Input register and key CSVs were read only.
