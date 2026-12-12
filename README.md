# Quantifiers in English and Mandarin

“Every member read a novel” leaves open whether they all read the same one. I wanted to see whether a language model favours the reading supported by the preceding context, and whether it behaves similarly in English and Mandarin.

I wrote 64 scenarios, each with a separately written English and Mandarin version. They cover scalar implicature, quantifier scope, bare numerals, and collective and distributive readings. For each item, I compare a base model’s log probabilities for two continuations after the same context and target sentence.

## One hill or several?

In [one item](data/items.jsonl#L57) the village has just one hill.
The next sentence is *Every visitor climbed a hill that morning.*
Here are [Qwen2.5-0.5B’s scores](results/scores.csv#L58) for the two continuations.

| Continuation | Tokens | Log probability | Mean per token |
| --- | ---: | ---: | ---: |
| The hill they climbed was the same one for everybody. | 11 | −27.68 | −2.52 |
| The hills they climbed were all different ones. | 9 | −26.56 | −2.95 |

The second continuation wins if I add up the log probabilities. It’s two
tokens shorter. If I take the average, the first one wins.

Across the 16 English scope items, the sum favoured “all different” every
time, even in the eight contexts that favoured a single shared object.
That continuation was shorter in 14 items. Taking the mean changed three
choices (`sc06_en`, `sc13_en` and `sc16_en`), bringing agreement with the
context from 8/16 to 11/16.

## Data

[`data/items.jsonl`](data/items.jsonl) contains 128 items, with 16 paired scenarios per phenomenon. The [design notes](data/DESIGN.md#item-fields) list the fields and explain how I balanced which slot contains the context-supported continuation.

## Running it

To compare the scoring rules without downloading either model, run the
`analysis.diagnostics` command below on the [saved scores](results/scores.csv).
It computes all three choices from the sums and token counts.

Use Python 3.13 or newer on macOS or Linux. The first scoring run
downloads Qwen2.5-0.5B and distilgpt2.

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

## Results across all 128 items

Qwen2.5-0.5B picked the continuation supported by the context on 71.1% of the items with summed log probability, and 63.3% with mean log probability per token.

After adjusting for token count, Mandarin numerals were the only individual group with a credible interval excluding zero. The apparent Mandarin advantage varied with the scoring rule. The [results page](RESULTS.md) gives the full tables, a third scoring rule, the English-only distilgpt2 check, and the length diagnostics.

I reviewed the items myself, and they still need an independent native-speaker review and a human baseline. In the English scope items, only the continuation in which everyone has a different one distinguishes the readings, and the Mandarin scope and distributivity items use overt cues.

## License

The code is under the MIT licence and the dataset in `data/` under CC BY 4.0.
