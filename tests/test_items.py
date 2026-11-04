import collections
import json
import pathlib
import re

import pytest

ITEMS = pathlib.Path(__file__).resolve().parents[1] / "data" / "items.jsonl"

REQUIRED_FIELDS = {
    "pair_id",
    "item_id",
    "language",
    "phenomenon",
    "context",
    "target",
    "cont_A",
    "cont_B",
    "forced",
    "reading",
    "note",
}
PHENOMENA = {"scalar_implicature", "scope", "numeral", "distributivity"}
READINGS = {
    "scalar_implicature": {"upper_bounded", "at_least"},
    "scope": {"surface", "inverse"},
    "numeral": {"exact", "at_least"},
    "distributivity": {"collective", "distributive"},
}


@pytest.fixture(scope="module")
def rows():
    with open(ITEMS, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def test_schema_and_counts(rows):
    assert len(rows) == 128
    assert len({r["item_id"] for r in rows}) == 128
    for r in rows:
        assert REQUIRED_FIELDS <= set(r), r["item_id"]
        assert r["language"] in {"en", "zh"}
        assert r["phenomenon"] in PHENOMENA
        assert r["forced"] in {"A", "B"}
        for field in ("context", "target", "cont_A", "cont_B"):
            assert isinstance(r[field], str) and r[field].strip()
        assert r["cont_A"] != r["cont_B"]


def test_pairing(rows):
    by_pair = collections.defaultdict(list)
    for r in rows:
        by_pair[r["pair_id"]].append(r)
    assert len(by_pair) == 64
    for pid, members in by_pair.items():
        langs = sorted(m["language"] for m in members)
        assert langs == ["en", "zh"], pid
        assert len({m["phenomenon"] for m in members}) == 1, pid
        assert len({m["forced"] for m in members}) == 1, pid
        assert len({m["reading"] for m in members}) == 1, pid
    per_phen = collections.Counter(r["phenomenon"] for r in rows)
    assert all(v == 32 for v in per_phen.values())


def test_forced_balance(rows):
    counts = collections.Counter(
        (r["phenomenon"], r["language"], r["forced"]) for r in rows
    )
    for ph in PHENOMENA:
        for lang in ("en", "zh"):
            a, b = counts[(ph, lang, "A")], counts[(ph, lang, "B")]
            assert (a, b) == (8, 8), (ph, lang, a, b)
    # The slot is also balanced within each reading type.
    by_reading = collections.Counter(
        (r["phenomenon"], r["language"], r["reading"], r["forced"]) for r in rows
    )
    for key, n in by_reading.items():
        assert n == 4, (key, n)


def test_reading_field(rows):
    counts = collections.Counter(
        (r["phenomenon"], r["language"], r["reading"]) for r in rows
    )
    for ph, readings in READINGS.items():
        assert {r["reading"] for r in rows if r["phenomenon"] == ph} == readings
        for lang in ("en", "zh"):
            for reading in readings:
                assert counts[(ph, lang, reading)] == 8, (ph, lang, reading)
    for r in rows:
        prefix = f"forced reading: {r['reading']};"
        assert r["note"].startswith(prefix), r["item_id"]


def test_continuation_length_matching(rows):
    # Summed log probability favours the shorter continuation, so pairs
    # must stay close in length for the comparison to be fair.
    diffs = [abs(len(r["cont_A"]) - len(r["cont_B"])) for r in rows]
    assert max(diffs) <= 10, max(diffs)
    assert sum(diffs) / len(diffs) <= 4.0


def test_target_wording_constraints(rows):
    for r in rows:
        ph, lang, tgt = r["phenomenon"], r["language"], r["target"]
        if ph == "distributivity" and lang == "en":
            low = tgt.lower()
            assert "together" not in low and "each" not in low, r["item_id"]
        if ph == "scalar_implicature":
            if lang == "en":
                assert "some" in tgt.lower(), r["item_id"]
            else:
                assert ("有些" in tgt) or ("一些" in tgt), r["item_id"]
        if ph == "numeral":
            assert ("three" in tgt.lower()) if lang == "en" else ("三" in tgt)
        if ph == "scope":
            # EN targets are "Every N ... a N". ZH surface-forced targets keep
            # the indefinite after 每...都, inverse-forced ones front 有一.
            if lang == "en":
                assert re.match(r"Every \w+ .*\ban? \w+", tgt), r["item_id"]
            else:
                head, _, tail = tgt.partition("都")
                assert "每" in head and tail, r["item_id"]
                if r["reading"] == "inverse":
                    assert tgt.startswith("有一") and "一" not in tail, r["item_id"]
                else:
                    assert not tgt.startswith("有") and "一" in tail, r["item_id"]


def test_scope_continuations(rows):
    # The congruent continuation says that the witnesses differ under the
    # surface reading and that one witness is shared under the inverse one.
    for r in rows:
        if r["phenomenon"] != "scope":
            continue
        other = "B" if r["forced"] == "A" else "A"
        cong, incong = r["cont_" + r["forced"]], r["cont_" + other]
        same, differ = (cong, incong) if r["reading"] == "inverse" else (incong, cong)
        if r["language"] == "en":
            assert "same" in same and "different" in differ, r["item_id"]
        else:
            assert "同一" in same and "各不相同" in differ, r["item_id"]
