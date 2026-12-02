# Results in detail

The numbers behind the short summary in the README, for Qwen2.5-0.5B and
distilgpt2 on the 128 items. Everything here is computed from the committed
`results/scores.csv`.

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

## Accuracy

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

## Models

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

## References

- Fang, S., Li, Y. & Cong, Y. (2026). Semantic capacity in language learners and LLMs: A case study of quantifier scope. In Proceedings of LREC 2026 (ACL Anthology 2026.lrec-1.755).
- Hu, J. & Levy, R. (2023). Prompting is not a substitute for probability measurements in large language models. In Proceedings of EMNLP 2023.
- Hu, J., Wilcox, E. G., Song, S., Mahowald, K. & Levy, R. P. (2026). What can string probability tell us about grammaticality? Transactions of the ACL 14.
- Kamath, G., Schuster, S., Vajjala, S. & Reddy, S. (2024). Scope ambiguities in large language models. Transactions of the ACL 12, 738-754.
- Liu, Y. et al. (2026). A systematic assessment of language models with linguistic minimal pairs in Chinese. Transactions of the ACL 14, 755-771.
- Oh, B.-D. & Schuler, W. (2024). Leading whitespaces of language models' subword vocabulary pose a confound for calculating word probabilities. In Proceedings of EMNLP 2024, 3464-3472.
- Scontras, G., Polinsky, M., Tsai, C.-Y. E. & Mai, K. (2017). Cross-linguistic scope ambiguity: When two systems meet. Glossa: a journal of general linguistics 2(1), 36.
- Tjuatja, L., Neubig, G., Linzen, T. & Hao, S. (2025). What goes into a LM acceptability judgment? Rethinking the impact of frequency and length. In Proceedings of NAACL 2025.
