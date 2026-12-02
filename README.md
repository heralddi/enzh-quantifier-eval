# enzh-quantifier-eval

Quantified sentences often leave their reading open. "Some of the students
passed" may or may not convey that not all did, and "Every member read a
novel" does not say whether the novels differ. People settle this from
context. I wanted to see whether a small language model does too, and whether
it behaves alike in English and in Mandarin, where some of these readings are
marked overtly (都 for distributivity, word order for scope; Scontras et al.,
2017).

So I wrote 64 scenarios, each in an English and a Mandarin version (written
in each language, not translated), for four phenomena: scalar implicature,
quantifier scope, bare numerals, and collective against distributive
predication. An item has a context that forces one reading, a target
sentence, and two one-sentence continuations, one per reading. The model
"chooses" the continuation it gives the higher probability after context and
target. These are plain base-model probabilities, with no prompt (Hu & Levy,
2023).

## Data

`data/items.jsonl` has 128 rows: 4 phenomena x 16 pairs x 2 languages.

| field | |
|---|---|
| pair_id | id shared by the English and the Mandarin version of a scenario, e.g. `sc05` |
| item_id | row id, e.g. `sc05_zh` |
| language | `en` or `zh` |
| phenomenon | `scalar_implicature`, `scope`, `numeral` or `distributivity` |
| context | the discourse that forces one reading |
| target | the sentence with the ambiguous expression |
| cont_A, cont_B | the two continuations |
| forced | `A` or `B`: the continuation that fits the forced reading |
| reading | the forced reading: `upper_bounded` or `at_least`, `surface` or `inverse`, `exact` or `at_least`, `collective` or `distributive` |
| note | a short design note |

The congruent continuation is in slot A for exactly half the pairs of every
phenomenon and language, so a fixed slot preference scores at chance. The two
continuations of an item are matched in characters, which turned out not to
be enough (see the results). How the Mandarin items deal with scope rigidity
and 都 is in [data/DESIGN.md](data/DESIGN.md). I checked all 128 items myself
in July 2026; nobody else has reviewed them yet.

## Running it

Python 3.13 or newer, on macOS or Linux. The first scoring run downloads
Qwen2.5-0.5B (about 1 GB).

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

Scoring takes about two minutes on an Apple Silicon laptop, and the two PyMC
models well under a minute.

## Results

Qwen2.5-0.5B, percentage of items where it chose the continuation that fits
the context. There are 16 items per cell and chance is 50.

| phenomenon | language | summed log probability | per token |
|---|---|---|---|
| scalar implicature | en | 81.2 | 68.8 |
| scalar implicature | zh | 87.5 | 62.5 |
| scope | en | 50.0 | 68.8 |
| scope | zh | 75.0 | 62.5 |
| numeral | en | 62.5 | 56.2 |
| numeral | zh | 81.2 | 87.5 |
| distributivity | en | 56.2 | 50.0 |
| distributivity | zh | 75.0 | 50.0 |
| overall | | 71.1 | 63.3 |

At first sight the model does this fairly well, and scalar implicature best.
Most of that does not hold up:

- Summed log probability favours shorter continuations, and I had matched the
  two continuations in characters, not in tokens. In the 91 items where they
  differ in token count, the model picked the shorter one 70 times. Always
  picking the shorter one (ties counted as half) would score 59.8.
- On English scope the model picked the "different for everyone" continuation
  in all 16 items. It was shorter in tokens in 14 of them. Eight items
  supported each reading, so the repeated choice scored 8 out of 16.
- With the difference in token count in the model (a Bayesian regression on
  the surprisal difference), the estimate of every cell is still positive, but
  only Mandarin numerals have an interval that excludes zero.
- The Mandarin advantage on scope and distributivity comes and goes with the
  scoring rule. Over all 64 pairs a paired sign test gives p = 0.043 with
  summed scoring and 0.664 per token.

The full tables, a third scoring rule, distilgpt2 as an English-only check,
the two models and the figures are in [RESULTS.md](RESULTS.md).

## Caveats

- Two small base models. Nothing here says anything about larger or
  instruction-tuned ones.
- I wrote the items and reviewed them myself. There is no second
  native-speaker review and no human baseline yet (`data/human/` has the
  schema I plan to use).
- The scope items cannot show inverse scope as such. For "every X ... a Y" the
  inverse reading (one shared Y) entails the surface reading, so only the
  continuation saying that the Ys all differ is diagnostic.
- In the Mandarin scope and distributivity items the forced reading is marked
  overtly, because that is how Mandarin says it. Those cells partly measure
  whether the model tracks the cue.

## References

- Hu, J. & Levy, R. (2023). Prompting is not a substitute for probability measurements in large language models. In Proceedings of EMNLP 2023.
- Scontras, G., Polinsky, M., Tsai, C.-Y. E. & Mai, K. (2017). Cross-linguistic scope ambiguity: When two systems meet. Glossa: a journal of general linguistics 2(1), 36.

The related work on scope and on length effects in language-model scores is
cited in [RESULTS.md](RESULTS.md).

## License

Code: MIT. The dataset under `data/`: CC-BY-4.0.
