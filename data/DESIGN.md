# Dataset design notes

Status: author review, July 2026. The author checked every pair for naturalness, context force, congruence-label correctness, and EN-ZH parallelism; no items required changes. No independent native-speaker review has taken place yet.

## Task logic

Every row pairs a context and a target sentence with two single-sentence
continuations. The target sentence contains an expression that is ambiguous
or underspecified between two readings. The context is written to force one
of the readings. One continuation is congruent with the forced reading, the
other with the rival reading. The field `forced` records which continuation
slot (A or B) holds the congruent one. A model that resolves the
interpretation from context should assign higher probability to the
congruent continuation given context plus target. The field `reading` names
the forced reading.

The congruent continuation is placed in slot A for odd-numbered pairs and
in slot B for even-numbered pairs. Within every phenomenon by language cell
the forced label is therefore exactly 8 A and 8 B, so a scorer with a fixed
slot bias performs at chance. Reading types alternate in blocks of four
(pairs 1 to 4 and 9 to 12 carry one reading, pairs 5 to 8 and 13 to 16 the
other; for scalar_implicature, pairs 1 to 8 and 9 to 16), so the forced
slot is also balanced within each reading type.

## Item fields

[`items.jsonl`](items.jsonl) has one JSON object per line, with 128 items in total.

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

## Phenomena

### scalar_implicature (si01 to si16)

English `some`, Mandarin 有些 or 一些. Pairs si01 to si08 force the
upper-bounded reading (some but not all) with episodic contexts in which the
speaker has exhaustively inspected the domain, so the choice of `some` over
`all` is maximally informative. Pairs si09 to si16 cancel the implicature:
`some` sits in a downward-entailing or sufficiency environment (conditional
antecedents, restrictors of rule statements), and the context states an
explicit lower-bound rule, so the at-least reading is forced.

### scope (sc01 to sc16)

English targets all have the form `Every N ... a N` and are genuinely
ambiguous. Half the contexts force surface scope (every > a, witnesses vary),
half force inverse scope (a > every, one shared witness). Mandarin surface
scope is rigid in the standard description (Scontras et al., 2017), which
the items follow without modelling variation between speakers: a
postverbal indefinite under 每...都 only has the
distributive-wide reading, and inverse scope in situ is unavailable. The
Mandarin items therefore express the forced reading with word order that is
natural in the language: surface-scope items use 每...都 with a postverbal
indefinite (每位成员都读了一本小说), and inverse-scope items front a 有一
existential (有一首歌，每位选手都唱了). As a consequence the Mandarin scope
arm tests whether a model tracks overtly marked scope, while the English arm
tests context-driven disambiguation of a string that stays ambiguous. Direct
EN versus ZH comparison for this phenomenon must keep that asymmetry in mind.

The two readings are not mutually exclusive. The inverse reading (one shared
witness) entails the surface reading (each N has some witness), so the
continuation saying that the witness was the same for everyone is
compatible with both readings. Only the continuation saying that the
witnesses all differ tells them apart, because it is false under the
inverse reading. This holds for every English target and for the Mandarin
surface-forced targets, while the Mandarin inverse-forced targets state the
shared witness outright. The inverse-forced cells therefore cannot show
that a model computes inverse scope, and the arm is best read as a test of
context-driven inference about whether the witnesses vary.

### numeral (nu01 to nu16)

Bare `three` and Mandarin 三 plus classifier. Exact-forced contexts describe
exhaustive counting or registration (an inspector counts extinguishers one by
one), so `three` reports the full tally. At-least-forced contexts state an
explicit lower-bound rule (three signatures make a petition valid and more
are welcome), so the numeral is read as a satisfied threshold.

### distributivity (di01 to di16)

English targets are plural-subject sentences with an indefinite object and
contain neither `together` nor `each`, so the collective versus distributive
ambiguity lives in the target itself. Contexts force a collective reading
(one shared artefact, joint action) or a distributive one (individual
entries, sharing forbidden). Mandarin uses the overt marker: distributive
targets carry 都 (三个学徒都做了一个书架), collective targets are bare
(这三个学生搭了一个木筏). 都 marks the distributive reading overtly, so as
with scope the Mandarin arm is partly a test of marker tracking rather than
pure ambiguity resolution. This is the natural way to say these things in
Mandarin, and translationese was avoided on purpose.

## Parallelism and naturalness

EN and ZH rows of a pair share scenario, forced reading, and continuation
logic, but each language was written to be natural rather than literal.
Proper names are localised (Maria versus 小李). Classifiers, aspect marking,
and discourse particles follow ordinary usage. The two continuations of an
item are kept close in length in characters (mean absolute difference 3.3
in English and 1.6 in Mandarin) because the scorer compares summed log
probabilities. They are not matched in tokens; see Known limitations.

## Known limitations

- Items are author-curated and have not yet had an independent native-speaker
  review pass in either language.
- The forced reading is only as strong as the context. Some contexts are
  entailing (the village has one hill), some are strongly biasing rather than
  strictly entailing.
- 16 pairs per phenomenon is small. The size was chosen so that every item
  could be hand-checked.
- Continuations are matched in characters, not tokens. Under the
  Qwen2.5-0.5B tokeniser the forced continuation has fewer tokens in 58 of
  the 91 items whose continuations differ in token count, and in the
  English scope items the shared-witness continuation is the longer one in
  14 of 16 items. Summed log probability penalises each extra token; see
  `results/diagnostics.md`.

## References

- Scontras, G., Polinsky, M., Tsai, C.-Y. E. & Mai, K. (2017). Cross-linguistic scope ambiguity: When two systems meet. Glossa: a journal of general linguistics 2(1), 36.
