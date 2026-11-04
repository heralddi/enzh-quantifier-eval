# enzh-quantifier-eval

[![tests](https://github.com/heralddi/enzh-quantifier-eval/actions/workflows/tests.yml/badge.svg)](https://github.com/heralddi/enzh-quantifier-eval/actions/workflows/tests.yml)

A parallel English and Mandarin test suite for context-forced quantifier and
scalar interpretation, with a language model scoring harness and Bayesian
hierarchical analyses of choice accuracy and length-adjusted surprisal.

## Motivation

Quantified sentences routinely underdetermine their interpretation. "Some of
the students passed" can convey that not all passed or merely that at least
some did. "Every member read a novel" leaves open whether the novels vary
with the members. Bare numerals and plural predication behave the same way.
Human listeners resolve these choices from context. This repository asks a
narrow, measurable question. When a context clearly forces one reading, does
a language model prefer a continuation that is congruent with that reading
over one that is congruent with the rival reading?

The suite is parallel across English and Mandarin, two typologically distant
languages that carve up the same interpretive space with different overt
means. Mandarin marks distributivity with 都 and largely fixes quantifier
scope by word order (Scontras et al., 2017), while English leaves both unmarked
in the test sentences. Comparing the two arms therefore separates context-driven
disambiguation from the tracking of overt morphosyntactic cues. All items
were written natively in each language rather than translated.

## Background

The phenomena are classics of formal semantics and pragmatics. The
some-but-not-all inference is a Horn scalar implicature, and it is expected
to disappear in downward-entailing environments such as conditional
antecedents. Sentences of the form "every X verbed a Y" show quantifier
scope ambiguity between surface scope (the Ys vary) and inverse scope (one
shared Y), which Kamath et al. (2024) and Fang et al. (2026) test in language
models. Bare numerals alternate between exact and at-least readings, most
visibly under lower-bound rules. Plural predication alternates between
collective and distributive construals. Each item pairs a context that
forces one reading with two continuations, one per reading, and records
which continuation the context supports.

## Dataset

`data/items.jsonl` contains 128 rows. There are 4 phenomena, 16 pairs per
phenomenon, and 2 languages per pair. Each row has these fields.

| field | description |
|---|---|
| pair_id | shared id of the EN and ZH versions of a scenario, e.g. `sc05` |
| item_id | unique row id, `pair_id` plus language, e.g. `sc05_zh` |
| language | `en` or `zh` |
| phenomenon | `scalar_implicature`, `scope`, `numeral`, or `distributivity` |
| context | discourse that forces one reading of the target |
| target | the sentence carrying the ambiguous or underspecified expression |
| cont_A | candidate continuation, single sentence |
| cont_B | candidate continuation, single sentence |
| forced | `A` or `B`, the continuation congruent with the forced reading |
| reading | the forced reading, by phenomenon: `upper_bounded` or `at_least`, `surface` or `inverse`, `exact` or `at_least`, `collective` or `distributive` |
| note | short design note for the item |

The congruent continuation sits in slot A for exactly half the pairs within
every phenomenon and language cell, so a scorer with a fixed slot preference
performs at chance. The two continuations of an item are matched in
characters, not tokens (mean absolute difference 3.3 characters in English
and 1.6 in Mandarin). Design decisions, including how
Mandarin scope rigidity and 都 were handled, are documented in
`data/DESIGN.md`. The author reviewed all 128 items in July 2026
(naturalness in both languages, whether the context in fact forces the
labelled reading, label correctness, and EN-ZH parallelism); an independent
native-speaker review is still pending. `data/human/README.md` gives the
schema for a planned human forced-choice baseline.

## Quickstart

Requires Python 3.13 or newer on macOS or Linux. The first scoring run downloads
Qwen2.5-0.5B (about 1 GB) into the Hugging Face cache.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest tests/ -q
.venv/bin/python -m src.score --items data/items.jsonl --out results/scores.csv
.venv/bin/python -m src.summarise --scores results/scores.csv --out results/summary.md
.venv/bin/python analysis/run_analysis.py --scores results/scores.csv --outdir results
.venv/bin/python -m analysis.diagnostics --scores results/scores.csv --items data/items.jsonl --outdir results
.venv/bin/python -m analysis.length_adjusted --scores results/scores.csv --outdir results
```

Scoring takes about two minutes on an Apple Silicon laptop (86 s for
Qwen2.5-0.5B on 128 items, 24 s for distilgpt2 on the 64 English items).
MCMC sampling takes a few seconds for `run_analysis.py` and about half a
minute for `length_adjusted.py`.

## Scoring method

For each item the model receives context plus target as a prefix and the
harness computes the summed log probability of each continuation. The
continuation with the higher score is the model's choice, and the choice is
congruent when it matches `forced`. Scoring uses plain base language model
probabilities with no chat template, which measures the model's preference
directly rather than through a prompted judgement (Hu & Levy, 2023).
`--normalise` switches to mean
per-token log probability. Models: `Qwen/Qwen2.5-0.5B` (primary, covers EN
and ZH) and `distilgpt2` (English-only sanity baseline, ZH rows skipped).

## Results

Chance is 50 percent by design. Accuracy is the percentage of items where
the model chose the context-congruent continuation, and p is an exact
two-sided binomial test against chance (16 items per cell, uncorrected).
`analysis/diagnostics.py` computes these figures from the committed
`results/scores.csv` and writes the full tables to `results/diagnostics.md`.

| phenomenon | language | Qwen2.5-0.5B | p | Qwen, per token | Qwen, SLLN-LP | distilgpt2 |
|---|---|---|---|---|---|---|
| scalar_implicature | en | 81.2 | 0.021 | 68.8 | 75.0 | 50.0 |
| scalar_implicature | zh | 87.5 | 0.004 | 62.5 | 75.0 | not run |
| scope | en | 50.0 | 1.000 | 68.8 | 62.5 | 68.8 |
| scope | zh | 75.0 | 0.077 | 62.5 | 68.8 | not run |
| numeral | en | 62.5 | 0.454 | 56.2 | 68.8 | 62.5 |
| numeral | zh | 81.2 | 0.021 | 87.5 | 93.8 | not run |
| distributivity | en | 56.2 | 0.804 | 50.0 | 50.0 | 62.5 |
| distributivity | zh | 75.0 | 0.077 | 50.0 | 62.5 | not run |
| overall | | 71.1 | <0.001 | 63.3 | 69.5 | 60.9 |

The Qwen2.5-0.5B, p and distilgpt2 columns use the committed summed
scoring. The per-token and SLLN-LP columns divide each log probability by
the token count (`--normalise`) or by its square root, the sub-linear
normalisation of Liu et al. (2026) with exponent 0.5.
`results/scoring_sensitivity.png` covers the exponents in between.

Scalar implicature is the clearest result under summed scoring and holds
for both reading types in both languages (upper-bounded and at-least items:
7 and 6 of 8 in English, 6 and 8 of 8 in Mandarin). It weakens under the
other rules: per token the Mandarin upper-bounded items fall to 2 of 8, and
the length-adjusted estimates for both languages below are positive with
intervals that include zero. On English scope the model picks the
continuation in which the witnesses vary in all 16 items (8 of 8
surface-forced and 0 of 8 inverse-forced congruent), and that continuation
is token-shorter in 14 of the 16 items (the other 2 tied). This is a fixed
preference confounded with length, not chance-level disambiguation.

The Mandarin advantage on scope and distributivity depends on the scoring
rule (per token, Mandarin 62.5 against English 68.8 on scope and 50.0
against 50.0 on distributivity). On the paired sign test no single
phenomenon reaches p below 0.05 under any rule. Over all 64 pairs the test
gives 0.043 under summed scoring but 0.664 per token and 0.118 under
SLLN-LP, so the data do not establish a Mandarin advantage at this sample
size. Against chance, only scalar implicature in both languages and
Mandarin numeral have p below 0.05 under summed scoring (0.021, 0.004 and
0.021), and only Mandarin numeral stays below 0.05 under all three rules.

Summed log probability penalises every extra token, and the continuations
were matched in characters, not tokens. The forced continuation is
token-shorter in 58 of the 91 items with unequal Qwen token counts, and
the model chose the token-shorter one in 70 of the 91. Accuracy is 87.9
percent on the 58, 70.3 for ties (n = 37) and 42.4 when the forced
continuation is longer (n = 33). Always picking the token-shorter
continuation, with ties counted as half, scores 59.8 percent. String
probability reflects length as well as the property of interest (Tjuatja
et al., 2025; Hu et al., 2026), so the main analysis adjusts for token
count.

## Analysis

`analysis/length_adjusted.py` fits a Bayesian model in PyMC to the
surprisal difference delta, the surprisal of the incongruent continuation
minus that of the congruent one in nats: delta ~ StudentT(nu, mu[cell] +
beta * dn + u[pair], sigma), where dn is the congruent minus the
incongruent token count and u a random intercept per scenario pair (dropped
for distilgpt2, whose single item per pair leaves u unidentified apart from
the residual). All r_hat are at most 1.002 and no transitions diverge. For
Qwen2.5-0.5B each extra congruent token lowers delta by 2.20 nats (89
percent interval 1.63 to 2.77). At equal length the congruent continuation
is on average 2.07 nats less surprising (1.03 to 3.13). Every cell's
posterior mean is positive (1.15 to 4.27), but only Mandarin numeral has an
interval excluding zero (4.27, 1.89 to 6.67). The Mandarin minus English
difference averaged over phenomena is 0.93 (-0.40 to 2.26). For
distilgpt2 the average over cells is 0.68 (-0.47 to 1.81). Estimates are in
`results/length_adjusted_summary.csv`.

![Length-adjusted surprisal difference](results/length_adjusted_forest.png)

`analysis/run_analysis.py` fits a Bayesian hierarchical logistic
regression to the binary Qwen choices under summed scoring, congruent ~
phenomenon * language with a random intercept per pair
(`results/posterior_summary.csv`). Its intercept, the English scalar
implicature cell, is credibly positive (1.15 log-odds, 89 percent interval
0.38 to 2.0). With treatment coding and interactions, beta[lang[zh]]
(0.96, -0.03 to 2.0) is the Mandarin-English difference within scalar
implicature, not a Mandarin main effect. The interaction terms (sd 0.85
to 0.89 against a Normal(0, 1.5) prior) stay wide at 16 items per cell.

![Fixed effects forest plot](results/forest_fixed_effects.png)

## Limitations

- The scored models are small base models. Results say nothing about
  instruction-tuned or frontier models.
- Items are author-curated and await an independent native-speaker review in
  both languages.
- There is no human baseline yet. The schema for one is in `data/human/`.
- Accuracy depends on length normalisation, and continuations are matched
  in characters, not tokens. The length-adjusted model has a single linear
  term for token count.
- The English scope targets and the Mandarin surface-forced ones have the
  form every X ... a Y, where the inverse reading (one shared Y) entails the
  surface reading (each X has some Y). Only the continuation saying the Ys
  all differ is truth-conditionally diagnostic, so the inverse-forced cells
  cannot show inverse-scope computation; the arm tests context-driven
  inference about whether the witnesses vary.
- In the Mandarin scope and distributivity items the forced reading is
  overtly marked, because that is how Mandarin naturally expresses it. Those
  cells partly measure cue tracking rather than pure ambiguity resolution.
  See `data/DESIGN.md`.
- Prefix and continuation are tokenised separately, and Mandarin
  continuations get no separator, so their first tokens may differ from a
  joint tokenisation; Oh & Schuler (2024) describe a related
  leading-whitespace confound.

## Layout

```
data/       items.jsonl, DESIGN.md, human/ (planned human baseline schema)
src/        score.py (LM scoring harness), summarise.py (accuracy tables)
analysis/   run_analysis.py, length_adjusted.py (PyMC models), diagnostics.py
            (exact tests, scoring and length checks), stats.py (helpers)
results/    scores.csv, summary.md, diagnostics.md, posterior summaries, figures
tests/      dataset validation, statistics and scoring math tests
```

## References

- Fang, S., Li, Y. & Cong, Y. (2026). Semantic capacity in language learners and LLMs: A case study of quantifier scope. In Proceedings of LREC 2026 (ACL Anthology 2026.lrec-1.755).
- Hu, J. & Levy, R. (2023). Prompting is not a substitute for probability measurements in large language models. In Proceedings of EMNLP 2023.
- Hu, J., Wilcox, E. G., Song, S., Mahowald, K. & Levy, R. P. (2026). What can string probability tell us about grammaticality? Transactions of the ACL 14.
- Kamath, G., Schuster, S., Vajjala, S. & Reddy, S. (2024). Scope ambiguities in large language models. Transactions of the ACL 12, 738-754.
- Liu, Y. et al. (2026). A systematic assessment of language models with linguistic minimal pairs in Chinese. Transactions of the ACL 14, 755-771.
- Oh, B.-D. & Schuler, W. (2024). Leading whitespaces of language models' subword vocabulary pose a confound for calculating word probabilities. In Proceedings of EMNLP 2024, 3464-3472.
- Scontras, G., Polinsky, M., Tsai, C.-Y. E. & Mai, K. (2017). Cross-linguistic scope ambiguity: When two systems meet. Glossa: a journal of general linguistics 2(1), 36.
- Tjuatja, L., Neubig, G., Linzen, T. & Hao, S. (2025). What goes into a LM acceptability judgment? Rethinking the impact of frequency and length. In Proceedings of NAACL 2025.

## License

Code is released under the MIT license. The dataset under `data/` is
released under CC-BY-4.0. Copyright (c) 2026 Herald Bao Di.
