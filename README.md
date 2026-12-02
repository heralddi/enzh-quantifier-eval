# enzh-quantifier-eval

“Every member read a novel” leaves open whether they all read the same one. I wanted to see whether a language model favours the reading supported by the preceding context, and whether it behaves similarly in English and Mandarin.

I wrote 64 scenarios, each with a separately written English and Mandarin version. They cover scalar implicature, quantifier scope, bare numerals, and collective and distributive readings. For each item, I compare a base model’s log probabilities for two continuations after the same context and target sentence.

## Data

[`data/items.jsonl`](data/items.jsonl) contains 128 items, with 16 paired scenarios per phenomenon. The [design notes](data/DESIGN.md#item-fields) list the fields and explain how I balanced which slot contains the context-supported continuation.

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

Qwen2.5-0.5B picked the continuation supported by the context on 71.1% of the items with summed log probability, and 63.3% with mean log probability per token. On all 16 English scope items, summed scoring picked the “different for everyone” continuation. That continuation was shorter in tokens in 14 of those items.

After adjusting for token count, Mandarin numerals were the only individual group with a credible interval excluding zero. The apparent Mandarin advantage varied with the scoring rule. The [results page](RESULTS.md) gives the full tables, a third scoring rule, the English-only distilgpt2 check, and the length diagnostics.

I reviewed the items myself, and they still need an independent native-speaker review and a human baseline. In the English scope items, only the continuation in which everyone has a different one distinguishes the readings, and the Mandarin scope and distributivity items use overt cues.

## License

Code: MIT. The dataset under `data/`: CC-BY-4.0.
