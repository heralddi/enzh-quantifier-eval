# Scoring diagnostics

Computed from `results/scores.csv` and `data/items.jsonl` by
`analysis/diagnostics.py`. Accuracy is the percentage of items where the
model chose the congruent continuation, chance is 50 percent, and p is an
exact two-sided binomial test against 0.5, not corrected for multiple
comparisons.

## Accuracy by cell

Summed log probability, the scoring recorded in `results/scores.csv`.

### Qwen/Qwen2.5-0.5B

| phenomenon | language | n | congruent | accuracy (%) | Wilson 95% interval (%) | p |
|---|---|---|---|---|---|---|
| scalar_implicature | en | 16 | 13 | 81.2 | 57.0 to 93.4 | 0.021 |
| scalar_implicature | zh | 16 | 14 | 87.5 | 64.0 to 96.5 | 0.004 |
| scope | en | 16 | 8 | 50.0 | 28.0 to 72.0 | 1.000 |
| scope | zh | 16 | 12 | 75.0 | 50.5 to 89.8 | 0.077 |
| numeral | en | 16 | 10 | 62.5 | 38.6 to 81.5 | 0.454 |
| numeral | zh | 16 | 13 | 81.2 | 57.0 to 93.4 | 0.021 |
| distributivity | en | 16 | 9 | 56.2 | 33.2 to 76.9 | 0.804 |
| distributivity | zh | 16 | 12 | 75.0 | 50.5 to 89.8 | 0.077 |
| overall |  | 128 | 91 | 71.1 | 62.7 to 78.2 | <0.001 |

### distilgpt2

| phenomenon | language | n | congruent | accuracy (%) | Wilson 95% interval (%) | p |
|---|---|---|---|---|---|---|
| scalar_implicature | en | 16 | 8 | 50.0 | 28.0 to 72.0 | 1.000 |
| scope | en | 16 | 11 | 68.8 | 44.4 to 85.8 | 0.210 |
| numeral | en | 16 | 10 | 62.5 | 38.6 to 81.5 | 0.454 |
| distributivity | en | 16 | 10 | 62.5 | 38.6 to 81.5 | 0.454 |
| overall |  | 64 | 39 | 60.9 | 48.7 to 71.9 | 0.103 |

## Accuracy by forced reading

Number of congruent choices among the n items of each reading type.

### Qwen/Qwen2.5-0.5B

| phenomenon | language | reading | n | sum | mean per token | SLLN-LP |
|---|---|---|---|---|---|---|
| scalar_implicature | en | upper_bounded | 8 | 7 | 5 | 6 |
| scalar_implicature | en | at_least | 8 | 6 | 6 | 6 |
| scalar_implicature | zh | upper_bounded | 8 | 6 | 2 | 4 |
| scalar_implicature | zh | at_least | 8 | 8 | 8 | 8 |
| scope | en | surface | 8 | 8 | 8 | 8 |
| scope | en | inverse | 8 | 0 | 3 | 2 |
| scope | zh | surface | 8 | 6 | 8 | 8 |
| scope | zh | inverse | 8 | 6 | 2 | 3 |
| numeral | en | exact | 8 | 7 | 5 | 7 |
| numeral | en | at_least | 8 | 3 | 4 | 4 |
| numeral | zh | exact | 8 | 6 | 7 | 7 |
| numeral | zh | at_least | 8 | 7 | 7 | 8 |
| distributivity | en | collective | 8 | 4 | 2 | 2 |
| distributivity | en | distributive | 8 | 5 | 6 | 6 |
| distributivity | zh | collective | 8 | 5 | 2 | 4 |
| distributivity | zh | distributive | 8 | 7 | 6 | 6 |

### distilgpt2

| phenomenon | language | reading | n | sum | mean per token | SLLN-LP |
|---|---|---|---|---|---|---|
| scalar_implicature | en | upper_bounded | 8 | 4 | 1 | 2 |
| scalar_implicature | en | at_least | 8 | 4 | 4 | 4 |
| scope | en | surface | 8 | 8 | 3 | 5 |
| scope | en | inverse | 8 | 3 | 7 | 4 |
| numeral | en | exact | 8 | 7 | 6 | 6 |
| numeral | en | at_least | 8 | 3 | 5 | 5 |
| distributivity | en | collective | 8 | 5 | 4 | 5 |
| distributivity | en | distributive | 8 | 5 | 5 | 5 |

## Scoring sensitivity

Accuracy (%) when each continuation is scored by its log probability
divided by n_tokens^alpha: alpha = 0 is the summed score, alpha = 1 the
mean per-token score (`--normalise`), alpha = 0.5 SLLN-LP. p is the
exact binomial test of the same choices against 0.5.

### Qwen/Qwen2.5-0.5B

| phenomenon | language | n | sum | p | mean per token | p | SLLN-LP | p |
|---|---|---|---|---|---|---|---|---|
| scalar_implicature | en | 16 | 81.2 | 0.021 | 68.8 | 0.210 | 75.0 | 0.077 |
| scalar_implicature | zh | 16 | 87.5 | 0.004 | 62.5 | 0.454 | 75.0 | 0.077 |
| scope | en | 16 | 50.0 | 1.000 | 68.8 | 0.210 | 62.5 | 0.454 |
| scope | zh | 16 | 75.0 | 0.077 | 62.5 | 0.454 | 68.8 | 0.210 |
| numeral | en | 16 | 62.5 | 0.454 | 56.2 | 0.804 | 68.8 | 0.210 |
| numeral | zh | 16 | 81.2 | 0.021 | 87.5 | 0.004 | 93.8 | <0.001 |
| distributivity | en | 16 | 56.2 | 0.804 | 50.0 | 1.000 | 50.0 | 1.000 |
| distributivity | zh | 16 | 75.0 | 0.077 | 50.0 | 1.000 | 62.5 | 0.454 |
| scalar_implicature | both | 32 | 84.4 | <0.001 | 65.6 | 0.110 | 75.0 | 0.007 |
| scope | both | 32 | 62.5 | 0.215 | 65.6 | 0.110 | 65.6 | 0.110 |
| numeral | both | 32 | 71.9 | 0.020 | 71.9 | 0.020 | 81.2 | <0.001 |
| distributivity | both | 32 | 65.6 | 0.110 | 50.0 | 1.000 | 56.2 | 0.597 |
| overall |  | 128 | 71.1 | <0.001 | 63.3 | 0.003 | 69.5 | <0.001 |

### distilgpt2

| phenomenon | language | n | sum | p | mean per token | p | SLLN-LP | p |
|---|---|---|---|---|---|---|---|---|
| scalar_implicature | en | 16 | 50.0 | 1.000 | 31.2 | 0.210 | 37.5 | 0.454 |
| scope | en | 16 | 68.8 | 0.210 | 62.5 | 0.454 | 56.2 | 0.804 |
| numeral | en | 16 | 62.5 | 0.454 | 68.8 | 0.210 | 68.8 | 0.210 |
| distributivity | en | 16 | 62.5 | 0.454 | 56.2 | 0.804 | 62.5 | 0.454 |
| overall |  | 64 | 60.9 | 0.103 | 54.7 | 0.532 | 56.2 | 0.382 |

Accuracy of Qwen/Qwen2.5-0.5B for alpha from 0 to 1 in steps of 0.05:

![Accuracy as a function of alpha](scoring_sensitivity.png)

## Continuation length in tokens

Items grouped by whether the forced continuation has fewer, as many or
more tokens than the other one. The pick-shorter rule always chooses the
continuation with fewer tokens and counts ties as half.

### Qwen/Qwen2.5-0.5B

| forced continuation has | n | congruent | accuracy (%) |
|---|---|---|---|
| fewer | 58 | 51 | 87.9 |
| equal | 37 | 26 | 70.3 |
| more | 33 | 14 | 42.4 |

The continuations differ in token count in 91 of 128 items. In 70 of them (76.9%) the model chose the one with fewer tokens. The pick-shorter rule scores 59.8%.

| phenomenon | language | forced fewer | equal | forced more | accuracy (%) | pick-shorter rule (%) |
|---|---|---|---|---|---|---|
| scalar_implicature | en | 7 | 7 | 2 | 81.2 | 65.6 |
| scalar_implicature | zh | 8 | 7 | 1 | 87.5 | 71.9 |
| scope | en | 8 | 2 | 6 | 50.0 | 56.2 |
| scope | zh | 7 | 2 | 7 | 75.0 | 50.0 |
| numeral | en | 3 | 5 | 8 | 62.5 | 34.4 |
| numeral | zh | 8 | 4 | 4 | 81.2 | 62.5 |
| distributivity | en | 6 | 8 | 2 | 56.2 | 62.5 |
| distributivity | zh | 11 | 2 | 3 | 75.0 | 75.0 |

Scope items: token length of the continuation that says the witness is
shared, and how often the model chose the continuation that says the
witnesses differ.

| language | items | shared longer | equal | shared shorter | chose 'differ', surface-forced | chose 'differ', inverse-forced |
|---|---|---|---|---|---|---|
| en | 16 | 14 | 2 | 0 | 8/8 | 8/8 |
| zh | 16 | 0 | 2 | 14 | 6/8 | 2/8 |

### distilgpt2

| forced continuation has | n | congruent | accuracy (%) |
|---|---|---|---|
| fewer | 25 | 21 | 84.0 |
| equal | 22 | 10 | 45.5 |
| more | 17 | 8 | 47.1 |

The continuations differ in token count in 42 of 64 items. In 30 of them (71.4%) the model chose the one with fewer tokens. The pick-shorter rule scores 56.2%.

| phenomenon | language | forced fewer | equal | forced more | accuracy (%) | pick-shorter rule (%) |
|---|---|---|---|---|---|---|
| scalar_implicature | en | 7 | 7 | 2 | 50.0 | 65.6 |
| scope | en | 8 | 2 | 6 | 68.8 | 56.2 |
| numeral | en | 3 | 5 | 8 | 62.5 | 34.4 |
| distributivity | en | 7 | 8 | 1 | 62.5 | 68.8 |

Scope items: token length of the continuation that says the witness is
shared, and how often the model chose the continuation that says the
witnesses differ.

| language | items | shared longer | equal | shared shorter | chose 'differ', surface-forced | chose 'differ', inverse-forced |
|---|---|---|---|---|---|---|
| en | 16 | 14 | 2 | 0 | 8/8 | 5/8 |

## English versus Mandarin

Pairs share a scenario, so the comparison is paired by `pair_id`. EN only
counts pairs where only the English item is congruent, ZH only the
reverse; p is the exact two-sided sign test on these discordant pairs.

### Qwen/Qwen2.5-0.5B

Summed log probability:

| phenomenon | pairs | both | EN only | ZH only | neither | p |
|---|---|---|---|---|---|---|
| scalar_implicature | 16 | 12 | 1 | 2 | 1 | 1.000 |
| scope | 16 | 6 | 2 | 6 | 2 | 0.289 |
| numeral | 16 | 7 | 3 | 6 | 0 | 0.508 |
| distributivity | 16 | 8 | 1 | 4 | 3 | 0.375 |
| pooled | 64 | 33 | 7 | 18 | 6 | 0.043 |

EN only versus ZH only under each scoring:

| phenomenon | pairs | sum | mean per token | SLLN-LP |
|---|---|---|---|---|
| scalar_implicature | 16 | 1 vs 2, p = 1.000 | 4 vs 3, p = 1.000 | 2 vs 2, p = 1.000 |
| scope | 16 | 2 vs 6, p = 0.289 | 2 vs 1, p = 1.000 | 0 vs 1, p = 1.000 |
| numeral | 16 | 3 vs 6, p = 0.508 | 1 vs 6, p = 0.125 | 1 vs 5, p = 0.219 |
| distributivity | 16 | 1 vs 4, p = 0.375 | 2 vs 2, p = 1.000 | 1 vs 3, p = 0.625 |
| pooled | 64 | 7 vs 18, p = 0.043 | 9 vs 12, p = 0.664 | 4 vs 11, p = 0.118 |

## Continuation length in characters

Absolute difference in characters between the two continuations of an
item, from `data/items.jsonl`.

| language | items | mean | max |
|---|---|---|---|
| en | 64 | 3.3 | 9 |
| zh | 64 | 1.6 | 6 |
| all | 128 | 2.5 | 9 |
