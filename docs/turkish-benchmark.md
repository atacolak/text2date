# Turkish held-out benchmark

This benchmark was authored for the Turkish-support contribution before any candidate model was scored. It is a synthetic, independently authored challenge set, not a sample of private conversations or a representative estimate of all Turkish-language use.

## Frozen manifest

- File: `data/test_tr.jsonl`
- SHA-256: `bad1d99679e27d0011bf04d2a791fae74c4d1a0f24a292fbccbf9876d71caa6a`
- Upstream base: `c7ef5b8f422348e62ff02012ad997b57cbb68d0b`
- Rows: **360**
- Semantic groups: **310** independently authored original questions
- Robustness variants: **40 ASCII transliterations and 10 Turkish uppercase variants** of selected original questions
- No-date rows: **86**
- Longest input: **84 UTF-8 bytes**, within the model's 256-byte input window
- Reference timezone: **UTC**, hence Northern Hemisphere seasons
- Label validation: all codes resolved to nonempty ranges except explicit `none`; 12 independent calendar arithmetic spot checks passed

The benchmark author had not read the new Turkish training generator, training rows, or development set. Its text must not be used for training, threshold selection, checkpoint selection, hard-example mining, or post-hoc training fixes. Freeze this file and its hash before fitting. Any later correction to a disputed label needs a new version and an explanation independent of model output.

## Schema and compatibility

Every row has the existing evaluator's `q`, `code`, `kind`, `lang`, `anchor`, and `ranges` fields. Additional `id`, `group`, `style`, and `variant` fields support auditing and subgroup metrics. The existing `training.eval.score.load_lang_set("tr")` loads this file without a runtime or evaluator change.

```sh
python -m training.eval.score text2date --lang tr
sha256sum data/test_tr.jsonl
```

The model under evaluation must be identified separately by checkpoint hash and confidence threshold. Run the frozen set on the released model and the final development-selected model with identical parser settings. Do not select a model from these results.

## Annotation contract

Gold meaning codes were authored from the Turkish question, and calendar ranges were materialized by the existing language-independent resolver. This separates language annotation from calendar arithmetic; it does not constitute an independent reimplementation of the resolver. The 12 separate date checks cover week boundaries, a rolling interval, leap day, month-end clamping, open bounds, half-years, winter across a year boundary, and an explicit cross-month range.

The set follows upstream conventions:

- Whole days only. A week is Monday–Sunday.
- A question about the month or week N periods ago denotes that whole calendar period; rolling windows explicitly say “son N” or “bugünden geriye.”
- Inclusive period bounds are used for `..`; `before` and `after` exclude the named period.
- “early”, “mid”, and “late” mean thirds. Questions in that subgroup say “üçte bir” explicitly to avoid an arbitrary interpretation of “ayın başı.”
- Explicit-year seasons use the Northern Hemisphere. A winter labeled 2024 starts in December 2024 and ends in February 2025.
- Turkish numeric dates use day-month-year. Explicit textual dates and 29th–31st dates test month ends and leap years.
- Holiday ranges follow the resolver's calendar and duration, not a claim about local legal public-holiday schedules. No ambiguous bare “bayram” is assigned a date.
- No-date cases include personal events without a known date, unanchored durations, names/products/numbers resembling dates, word-meaning questions, and non-temporal uses of Turkish calendar words.
- Bare “öbür cuma”, fuzzy “bir ara”, underspecified clock times, and personal-event anchoring are deliberately excluded from positive labels.

## Reporting

Report at least:

1. Exact equality of all date ranges, overall and by category.
2. False-date rate on the **86** no-date rows.
3. Exact results on the **310 original questions**, separately from the 50 robustness variants.
4. Native, code-switch, ASCII, and uppercase subgroups.
5. Paired changes from the same baseline/candidate inputs.
6. English and existing-language regressions from the untouched upstream evaluation sets.

The 360 rows are **not 360 independent semantic observations**: variants share a `group`. If confidence intervals or paired significance tests are used, resample or test at the group level. The primary language-generalization number should use original questions; the combined 360-row result is a robustness-inclusive score.

## Coverage counts

| Category | Rows |
|---|---:|
| none | 86 |
| day | 27 |
| week | 14 |
| month | 15 |
| year | 12 |
| last_n | 23 |
| next_n | 10 |
| weekday | 17 |
| month_name | 14 |
| date | 27 |
| year_abs | 10 |
| sameday | 15 |
| modifier | 14 |
| quarter | 12 |
| season | 10 |
| range | 12 |
| open_range | 12 |
| multi | 12 |
| holiday | 8 |
| boundary | 10 |

| Style | Rows |
|---|---:|
| native | 296 |
| code_switch | 14 |
| ascii | 40 |
| uppercase | 10 |

## Limitations

The questions are agent-authored and linguistically reviewed, not independently annotated by a panel of human Turkish speakers. This relatively small set measures the documented parser contract and selected Turkish constructions. It does not establish full Turkish support, dialect coverage, robustness to speech recognition, arbitrary long text, or locale-specific legal-calendar behavior. Training-set leakage checks should include exact normalized question overlap, and evaluation should report any overlap separately rather than silently deleting held-out rows.
