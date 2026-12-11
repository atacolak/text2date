# Turkish support: reproducible before/after results

On the frozen **310 original Turkish questions**, exact date-range accuracy changed from **28.06% to 73.23%** (+45.16 percentage points). Positive-date exact accuracy changed from **5.22% to 70.00%**. The confidence threshold remains **0.5**.

**Turkish false dates increased:** on the 80 original no-date questions, the model returned an invented date in **5/80 (6.25%)** before and **14/80 (17.50%)** after. The adaptation improves date extraction but does not establish a drop-in, regression-free replacement.

**The strict per-set regression gate did not pass.** Across 58 original-language/Hindsight sets or views, 35 have a raw/undisputed exact decrease or false-date increase. A small macro-average change does not override a per-set regression.

This agent-authored synthetic challenge set is not a representative sample of all Turkish use. Original questions were authored independently of the Turkish training generator. ASCII/uppercase variants share semantic groups. The frozen Turkish holdout was not used for checkpoint selection, weight interpolation, or confidence-threshold tuning.

## Turkish evaluation

| Subset | n | Before exact | After exact | Change (pp) |
|---|---|---|---|---|
| Original questions (primary) | 310 | 87/310 (28.06%) | 227/310 (73.23%) | +45.16 |
| ASCII variants | 40 | 3/40 (7.50%) | 26/40 (65.00%) | +57.50 |
| Turkish uppercase variants | 10 | 3/10 (30.00%) | 6/10 (60.00%) | +30.00 |
| All rows including correlated variants | 360 | 93/360 (25.83%) | 259/360 (71.94%) | +46.11 |

| Primary metric | Before | After |
|---|---|---|
| Exact on positive-date questions | 12/230 (5.22%) | 161/230 (70.00%) |
| First range on positive-date questions | 12/230 (5.22%) | 162/230 (70.43%) |
| False date on no-date questions | 5/80 (6.25%) | 14/80 (17.50%) |

Paired original questions: **150 improved**, **10 regressed**, **77 correct under both**, **73 wrong under both**. No IID significance claim is made for correlated variants.

### Turkish styles

| Style | n | Before exact | After exact | Before false-date | After false-date |
|---|---|---|---|---|---|
| ascii | 40 | 7.50% | 65.00% | 0/2 (0.00%) | 1/2 (50.00%) |
| code_switch | 14 | 42.86% | 92.86% | 0/5 (0.00%) | 1/5 (20.00%) |
| native | 296 | 27.36% | 72.30% | 5/75 (6.67%) | 13/75 (17.33%) |
| uppercase | 10 | 30.00% | 60.00% | 1/4 (25.00%) | 0/4 (0.00%) |

### Turkish categories

These category scores cover all **360 rows**, including correlated ASCII and uppercase variants.

| Category | n | Before exact | After exact | Change (pp) |
|---|---|---|---|---|
| boundary | 10 | 0.00% | 30.00% | +30.00 |
| date | 27 | 14.81% | 100.00% | +85.19 |
| day | 27 | 0.00% | 85.19% | +85.19 |
| holiday | 8 | 0.00% | 37.50% | +37.50 |
| last_n | 23 | 0.00% | 73.91% | +73.91 |
| modifier | 14 | 0.00% | 64.29% | +64.29 |
| month | 15 | 0.00% | 73.33% | +73.33 |
| month_name | 14 | 0.00% | 100.00% | +100.00 |
| multi | 12 | 0.00% | 16.67% | +16.67 |
| next_n | 10 | 0.00% | 90.00% | +90.00 |
| none | 86 | 93.02% | 82.56% | -10.47 |
| open_range | 12 | 0.00% | 50.00% | +50.00 |
| quarter | 12 | 0.00% | 25.00% | +25.00 |
| range | 12 | 0.00% | 25.00% | +25.00 |
| sameday | 15 | 0.00% | 86.67% | +86.67 |
| season | 10 | 0.00% | 30.00% | +30.00 |
| week | 14 | 0.00% | 57.14% | +57.14 |
| weekday | 17 | 0.00% | 94.12% | +94.12 |
| year | 12 | 0.00% | 66.67% | +66.67 |
| year_abs | 10 | 90.00% | 100.00% | +10.00 |

## Existing-language main sets

These are upstream big-language sets with annotations unchanged, with simplified/traditional Chinese treated as separate language/script varieties. Tables use raw accuracy on all rows, including upstream-disputed annotations. Undisputed-only scores remain in the JSON. Existing-language suites were reused as public regression gates: intermediate epoch-2 results informed the retention experiment. Their final scores are regression measurements on reused public suites, not an untouched independent validation set. The new Turkish holdout stayed closed until final model selection.

| Language | Set | n | Before exact | After exact | Change (pp) | Before false-date | After false-date |
|---|---|---|---|---|---|---|---|
| English | big-en | 3135 | 97.86% | 98.18% | +0.32 | 1.35% | 0.75% |
| Chinese (simplified) | big-zh | 3024 | 97.69% | 97.29% | -0.40 | 1.80% | 1.89% |
| Chinese (traditional) | big-zh-hant | 2847 | 96.91% | 97.05% | +0.14 | 0.77% | 0.86% |
| Spanish | big-es | 3151 | 97.33% | 96.86% | -0.48 | 1.22% | 1.68% |
| German | big-de | 3137 | 96.94% | 96.53% | -0.41 | 1.87% | 3.01% |
| Arabic | big-ar | 3036 | 95.69% | 95.92% | +0.23 | 1.84% | 1.84% |
| Japanese | big-ja | 2877 | 95.97% | 95.79% | -0.17 | 2.25% | 2.83% |
| Korean | big-ko | 2867 | 97.31% | 97.04% | -0.28 | 2.28% | 2.04% |
| Italian | big-it | 3052 | 96.30% | 96.20% | -0.10 | 1.54% | 1.70% |
| Portuguese | big-pt | 2972 | 96.60% | 96.40% | -0.20 | 1.03% | 0.95% |
| French | big-fr | 3052 | 95.58% | 95.61% | +0.03 | 1.06% | 1.29% |
| Vietnamese | big-vi | 3104 | 94.88% | 94.49% | -0.39 | 1.83% | 1.83% |
| Indonesian | big-id | 2959 | 95.37% | 95.00% | -0.37 | 2.14% | 2.23% |
| Thai | big-th | 2848 | 95.40% | 95.51% | +0.11 | 1.72% | 1.31% |
| Hindi | big-hi | 2878 | 95.07% | 94.89% | -0.17 | 1.65% | 1.65% |
| Russian | big-ru | 3120 | 95.29% | 94.81% | -0.48 | 1.43% | 1.59% |

Unweighted macro exact across **16 main sets**: **96.26% → 96.10%** (-0.16 pp). Undisputed-only macro: **96.41% → 96.22%**.

### Hindsight query-analyzer/golden corpus

| Language | Set | n | Before exact | After exact | Change (pp) | Before false-date | After false-date |
|---|---|---|---|---|---|---|---|
| Hindsight | hindsight | 834 | 98.68% | 98.20% | -0.48 | 1.49% | 0.75% |

## Every observed per-set regression

| Language | Set | n | Exact change (pp) | Clean exact change (pp) | False-date change (pp) | Clean false-date change (pp) |
|---|---|---|---|---|---|---|
| en | gen | 2787 | -0.04 | -0.04 | -0.45 | -0.48 |
| en | counts-en | 135 | -0.74 | -0.74 | +0.00 | +0.00 |
| zh | big-zh | 3024 | -0.40 | -0.40 | +0.08 | +0.09 |
| zh-hant | big-zh-hant | 2847 | +0.14 | +0.18 | +0.10 | +0.00 |
| es | big-es | 3151 | -0.48 | -0.46 | +0.46 | +0.41 |
| de | gen-de | 639 | -1.10 | -1.12 | +0.38 | +0.40 |
| de | big-de | 3137 | -0.41 | -0.32 | +1.14 | +0.93 |
| de | days-de | 190 | -0.53 | -0.53 | +0.00 | +0.00 |
| de | counts-de | 152 | -0.66 | -0.66 | +0.00 | +0.00 |
| ar | gen-ar | 641 | -0.16 | -0.17 | +0.34 | +0.38 |
| ar | big-ar | 3036 | +0.23 | +0.17 | +0.00 | +0.16 |
| ar | days-ar | 168 | -1.79 | -1.79 | +0.00 | +0.00 |
| ar | counts-ar | 127 | -2.36 | -2.36 | +0.00 | +0.00 |
| ja | big-ja | 2877 | -0.17 | -0.11 | +0.58 | +0.43 |
| ko | big-ko | 2867 | -0.28 | -0.39 | -0.24 | +0.00 |
| ko | counts-ko | 140 | -0.71 | -0.71 | +0.00 | +0.00 |
| it | big-it | 3052 | -0.10 | -0.13 | +0.15 | +0.24 |
| it | days-it | 165 | -0.61 | -0.61 | +0.00 | +0.00 |
| it | counts-it | 116 | -0.86 | -0.86 | +0.00 | +0.00 |
| pt | big-pt | 2972 | -0.20 | -0.20 | -0.08 | -0.08 |
| pt | days-pt | 166 | -1.20 | -1.20 | +0.00 | +0.00 |
| pt | counts-pt | 135 | -0.74 | -0.74 | +0.00 | +0.00 |
| fr | big-fr | 3052 | +0.03 | +0.00 | +0.23 | +0.32 |
| fr | counts-fr | 125 | -0.80 | -0.80 | +0.00 | +0.00 |
| vi | big-vi | 3104 | -0.39 | -0.49 | +0.00 | +0.25 |
| vi | days-vi | 171 | -0.58 | -0.58 | +0.00 | +0.00 |
| id | big-id | 2959 | -0.37 | -0.45 | +0.09 | +0.27 |
| th | days-th | 148 | -2.03 | -2.03 | +0.00 | +0.00 |
| th | counts-th | 113 | -0.88 | -0.88 | +0.00 | +0.00 |
| hi | big-hi | 2878 | -0.17 | -0.21 | +0.00 | +0.08 |
| hi | days-hi | 163 | -1.84 | -1.84 | +0.00 | +0.00 |
| hi | counts-hi | 143 | -1.40 | -1.40 | +0.00 | +0.00 |
| ru | big-ru | 3120 | -0.48 | -0.39 | +0.16 | -0.08 |
| ru | counts-ru | 150 | -2.00 | -2.00 | +0.00 | +0.00 |
| hindsight | hindsight | 834 | -0.48 | -0.48 | -0.75 | -0.75 |

The appendix includes all improvements and ties too. English all-gen overlaps other English sets; do not sum these views as independent or unique examples.

## Checkpoint selection and training

**Final model recipe:** Full-parameter continuation from the pinned hs-date-1 unpruned checkpoint: phase 1 trained three epochs at 3e-4 and selected epoch 2; phase 2 resumed that FP32 checkpoint for one epoch at 3e-5 with data-seed 2 on the same isolated weighted corpus and explicit multilingual development split. The final candidate is the phase-2 checkpoint, without weight interpolation.

The phase-specific sequence accuracies below are development checkpoint-selection measurements, not held-out Turkish date-range results. The record distinguishes continuation, rejected experiments, and any weight averaging; it does not label a composed model as an ordinary epoch checkpoint.

| Phase | Epoch | Loss | Development sequence exact | Cumulative phase seconds |
|---|---|---|---|---|
| initial adaptation | 1 | 0.6151 | 94.32% | 325 |
| initial adaptation | 2 | 0.5947 | 95.26% | 633 |
| initial adaptation | 3 | 0.5869 | 95.15% | 950 |
| bounded retention continuation | 1 | 0.5868 | 95.15% | 316 |

| Phase | Weighted training rows | Dev rows | Loop seconds | Guard wall seconds | Peak accounted MB |
|---|---|---|---|---|---|
| initial adaptation | 1391935 | 3491 | 950 | 968 | 3015 |
| bounded retention continuation | 1391935 | 3491 | 316 | 340 | 2762 |

The exported model has **4,867,918 parameters**. Phase durations and resource usage are run-specific measurements. Rejected phases remain in the provenance and are not counted as the final recipe automatically.

Turkish source: **60,000 rows**. Isolation removed **18 normalized question overlaps** across sources, including **0** from the Turkish source. Normalization: NFKC + casefold + collapsed whitespace. Exact-normalized checks do not exclude all semantic/template similarity.

### Development experiments, including rejected interpolation

The full selection record retains rejected experiments. They used development data, not the frozen Turkish benchmark.

```json
{
  "confidence": 0.5,
  "test_sha256": "bad1d99679e27d0011bf04d2a791fae74c4d1a0f24a292fbccbf9876d71caa6a",
  "release": {
    "url": "https://github.com/atacolak/text2date/releases/tag/hs-date-1-tr-20261211",
    "verified": true,
    "release_id": 477999337,
    "tag": "hs-date-1-tr-20261211",
    "published_at": "2026-12-11T10:15:46Z"
  },
  "interpolation_trials": [
    {
      "candidate_weight": 0.9,
      "base_weight": 0.1,
      "dev_tr_exact": 0.89453125,
      "dev_de_exact": 0.9357142857142857,
      "status": "rejected",
      "reason": "Turkish development accuracy drops while German does not recover"
    },
    {
      "candidate_weight": 0.8,
      "base_weight": 0.2,
      "dev_tr_exact": 0.82421875,
      "dev_de_exact": 0.9357142857142857,
      "status": "rejected",
      "reason": "Turkish development accuracy drops while German does not recover"
    },
    {
      "name": "equal epoch1/epoch2 soup",
      "candidate_weights": [
        0.5,
        0.5
      ],
      "epoch1_precision": "recovered from FP16 runtime export; exact export round-trip verified",
      "dev_tr_exact": 0.890625,
      "dev_de_exact": 0.9357142857142857,
      "dev_en_exact": 0.9630573248407643,
      "dev_tr_false_dates": "6/76",
      "runtime_passed": 222,
      "status": "rejected",
      "reason": "The bounded continuation also passes runtime tests and retains higher Turkish development accuracy with fewer false dates."
    }
  ],
  "source": "text2date/weights/turkish3.npz",
  "source_sha256": "d66313527def1c6f407c5c210e145d63f3c88a238823ea2767f942e9618e89a6",
  "selected_epoch": 1,
  "selected_phase": "retention continuation",
  "dev_sequence_exact": 0.9515,
  "training_epoch_selected": 1,
  "development_report": "data/dev-continuation.json",
  "model_recipe": "Full-parameter continuation from the pinned hs-date-1 unpruned checkpoint: phase 1 trained three epochs at 3e-4 and selected epoch 2; phase 2 resumed that FP32 checkpoint for one epoch at 3e-5 with data-seed 2 on the same isolated weighted corpus and explicit multilingual development split. The final candidate is the phase-2 checkpoint, without weight interpolation.",
  "criterion": "Require the existing public runtime suite to pass, then compare Turkish and existing-language development performance. The bounded continuation fixes the public README month-offset regression and retains 91.796875% Turkish development exact accuracy with 3/76 false dates, versus 89.0625% and 6/76 for the runtime-passing equal-epoch soup. English development is 95.8598726% versus the baseline 96.1146497%; this small remaining regression is disclosed.",
  "selection_basis": "Development metrics and existing public regression gates only; the new Turkish frozen test has not been evaluated on any trained candidate.",
  "training_phases": [
    {
      "name": "initial adaptation",
      "manifest": "data/train2-manifest.json",
      "log": "data/train2.log",
      "selected_epoch": 2,
      "selected": false,
      "role": "checkpoint used to initialize continuation"
    },
    {
      "name": "bounded retention continuation",
      "manifest": "data/train3-manifest.json",
      "log": "data/train3.log",
      "selected_epoch": 1,
      "selected": true
    }
  ],
  "initial_epoch2_rejection": "One existing README case returned an incorrect month offset; failed runtime gate before and after pruning.",
  "legacy_evaluation_policy": "Initial epoch-2 legacy benchmark results were inspected as public regression gates; the new Turkish test stayed closed until final selection.",
  "pruned": "text2date/weights/turkish3p.npz",
  "pruning_development_regressions": [],
  "pruned_runtime_failure": null,
  "deployment_input": "text2date/weights/turkish3p.npz",
  "deployment_input_sha256": "7744f870aab93ffb80bf301abd861a3f17c7bff5593f27b10d5f7e29b6aea6b9",
  "frozen_utc": "2026-12-11T10:06:41Z",
  "model_sha256": "52bc8478c953d32030205c09451689e095567f2436fa961022b96f9041813a23"
}
```

See [the recipe](turkish-support.md), [annotation contract](turkish-benchmark.md), and [complete metrics/provenance](turkish-metrics.json).

## Code regression tests

| Run | Exit | Passed | Failed | Skipped | Errors |
|---|---|---|---|---|---|
| default_model | 0 | 838 | 0 | 3 | 0 |
| candidate_epoch2 | 1 | 221 | 1 | 3 | 0 |
| candidate_soup | 0 | 222 | 0 | 3 | 0 |
| candidate_continuation | 0 | 222 | 0 | 3 | 0 |
| candidate_runtime | 0 | 222 | 0 | 3 | 0 |

Exact test commands/results are preserved in JSON. The final code gate uses default_model and candidate_runtime, whose recorded weights SHA must match the final export. Other rows are historical trials; their failures remain visible but do not turn a passing final candidate into a failed one. Code failures and model-quality regressions are separate gates.

## Provenance and artifacts

| Artifact | Pinned identity |
|---|---|
| Upstream source commit | c7ef5b8f422348e62ff02012ad997b57cbb68d0b |
| Pretrained model revision | b883f475cf69018c9d8594b34a1697058c4f7764 |
| Training-data revision | e26c873825787e8f9a38a25d4f4fa13c5acf8adc |
| Released weights SHA-256 | bd61e6805f3e41a7a0b4800d847123d013b29b02f45852cdf07a2acf997c1147 |
| Final exported weights SHA-256 | 52bc8478c953d32030205c09451689e095567f2436fa961022b96f9041813a23 |
| Final artifact size (bytes) | 9743892 |
| Final parameters | 4867918 |
| Turkish holdout SHA-256 | bad1d99679e27d0011bf04d2a791fae74c4d1a0f24a292fbccbf9876d71caa6a |
| Turkish training SHA-256 | 6ecf0b9097536bb0f92acd18f6256933b02567be4ba43fc4580e61b855625d23 |
| Turkish development SHA-256 | 98da3cfda31e4242f8d709202671548ed2f1b64ec69da57e9e3b778323139579 |

- [Pretrained model](https://huggingface.co/hindsight-ai/hs-date-1/tree/b883f475cf69018c9d8594b34a1697058c4f7764)
- [Training-data source](https://huggingface.co/datasets/hindsight-ai/hs-date-1-data/tree/e26c873825787e8f9a38a25d4f4fa13c5acf8adc)
- [Published release](https://github.com/atacolak/text2date/releases/tag/hs-date-1-tr-20261211)
- [Machine-readable metrics and individual Turkish predictions](turkish-metrics.json)

The report does not assert upstream acceptance or production deployment. Publication status is independent of model quality. The resolver and inference API remain existing ones, with the same threshold and calendar semantics.

## Limits

Questions are agent-authored, not panel-annotated by human Turkish speakers. Coverage emphasizes explicit parser-contract constructions. Dialect/ASR errors, fuzzy expressions, long conversations, and unanchored personal events are not established. Existing-language main sets and the Turkish challenge set differ in distribution, so absolute accuracies are not directly comparable. A small mean change does not establish preservation of every previous behavior. All per-set regressions and Turkish predictions are retained.

## Appendix: every existing-language set

| Language | Set | n | Before exact | After exact | Change (pp) | Before false-date | After false-date |
|---|---|---|---|---|---|---|---|
| en | gen | 2787 | 98.67% | 98.64% | -0.04 | 1.25% | 0.81% |
| en | gen-kinds | 755 | 94.97% | 96.03% | +1.06 | 0.00% | 0.00% |
| en | hand | 130 | 98.46% | 98.46% | +0.00 | 4.00% | 4.00% |
| en | big-en | 3135 | 97.86% | 98.18% | +0.32 | 1.35% | 0.75% |
| en | days-en | 180 | 95.56% | 97.22% | +1.67 | 0.00% | 0.00% |
| en | counts-en | 135 | 83.70% | 82.96% | -0.74 | 0.00% | 0.00% |
| en | golden-none | 70 | 98.57% | 98.57% | +0.00 | 1.43% | 1.43% |
| en | all-gen (per kind) | 3542 | 97.88% | 98.08% | +0.20 | 1.25% | 0.81% |
| zh | gen-zh | 633 | 97.47% | 98.26% | +0.79 | 1.09% | 0.73% |
| zh | big-zh | 3024 | 97.69% | 97.29% | -0.40 | 1.80% | 1.89% |
| zh | days-zh | 176 | 96.02% | 96.02% | +0.00 | 0.00% | 0.00% |
| zh | counts-zh | 132 | 81.06% | 81.82% | +0.76 | 0.00% | 0.00% |
| zh-hant | big-zh-hant | 2847 | 96.91% | 97.05% | +0.14 | 0.77% | 0.86% |
| zh-hant | days-zh-hant | 173 | 93.06% | 94.22% | +1.16 | 0.00% | 0.00% |
| zh-hant | counts-zh-hant | 159 | 82.39% | 82.39% | +0.00 | 0.00% | 0.00% |
| es | gen-es | 642 | 96.26% | 96.57% | +0.31 | 0.71% | 0.71% |
| es | big-es | 3151 | 97.33% | 96.86% | -0.48 | 1.22% | 1.68% |
| es | days-es | 158 | 98.73% | 98.73% | +0.00 | 0.00% | 0.00% |
| es | counts-es | 144 | 79.17% | 79.86% | +0.69 | 0.00% | 0.00% |
| de | gen-de | 639 | 97.81% | 96.71% | -1.10 | 1.14% | 1.52% |
| de | big-de | 3137 | 96.94% | 96.53% | -0.41 | 1.87% | 3.01% |
| de | days-de | 190 | 93.68% | 93.16% | -0.53 | 0.00% | 0.00% |
| de | counts-de | 152 | 78.95% | 78.29% | -0.66 | 0.00% | 0.00% |
| ar | gen-ar | 641 | 94.70% | 94.54% | -0.16 | 1.34% | 1.68% |
| ar | big-ar | 3036 | 95.69% | 95.92% | +0.23 | 1.84% | 1.84% |
| ar | days-ar | 168 | 95.24% | 93.45% | -1.79 | 0.00% | 0.00% |
| ar | counts-ar | 127 | 83.46% | 81.10% | -2.36 | 0.00% | 0.00% |
| ja | big-ja | 2877 | 95.97% | 95.79% | -0.17 | 2.25% | 2.83% |
| ja | days-ja | 145 | 93.79% | 94.48% | +0.69 | 0.00% | 0.00% |
| ja | counts-ja | 121 | 81.82% | 81.82% | +0.00 | 0.00% | 0.00% |
| ko | big-ko | 2867 | 97.31% | 97.04% | -0.28 | 2.28% | 2.04% |
| ko | days-ko | 173 | 91.91% | 92.49% | +0.58 | 0.00% | 0.00% |
| ko | counts-ko | 140 | 87.14% | 86.43% | -0.71 | 0.00% | 0.00% |
| it | big-it | 3052 | 96.30% | 96.20% | -0.10 | 1.54% | 1.70% |
| it | days-it | 165 | 94.55% | 93.94% | -0.61 | 0.00% | 0.00% |
| it | counts-it | 116 | 79.31% | 78.45% | -0.86 | 0.00% | 0.00% |
| pt | big-pt | 2972 | 96.60% | 96.40% | -0.20 | 1.03% | 0.95% |
| pt | days-pt | 166 | 98.80% | 97.59% | -1.20 | 0.00% | 0.00% |
| pt | counts-pt | 135 | 84.44% | 83.70% | -0.74 | 0.00% | 0.00% |
| fr | big-fr | 3052 | 95.58% | 95.61% | +0.03 | 1.06% | 1.29% |
| fr | days-fr | 171 | 96.49% | 96.49% | +0.00 | 0.00% | 0.00% |
| fr | counts-fr | 125 | 87.20% | 86.40% | -0.80 | 0.00% | 0.00% |
| vi | big-vi | 3104 | 94.88% | 94.49% | -0.39 | 1.83% | 1.83% |
| vi | days-vi | 171 | 94.74% | 94.15% | -0.58 | 0.00% | 0.00% |
| vi | counts-vi | 152 | 82.24% | 82.24% | +0.00 | 0.00% | 0.00% |
| id | big-id | 2959 | 95.37% | 95.00% | -0.37 | 2.14% | 2.23% |
| id | days-id | 167 | 91.62% | 91.62% | +0.00 | 0.00% | 0.00% |
| id | counts-id | 130 | 81.54% | 82.31% | +0.77 | 0.00% | 0.00% |
| th | big-th | 2848 | 95.40% | 95.51% | +0.11 | 1.72% | 1.31% |
| th | days-th | 148 | 94.59% | 92.57% | -2.03 | 0.00% | 0.00% |
| th | counts-th | 113 | 74.34% | 73.45% | -0.88 | 0.00% | 0.00% |
| hi | big-hi | 2878 | 95.07% | 94.89% | -0.17 | 1.65% | 1.65% |
| hi | days-hi | 163 | 95.71% | 93.87% | -1.84 | 0.00% | 0.00% |
| hi | counts-hi | 143 | 82.52% | 81.12% | -1.40 | 0.00% | 0.00% |
| ru | big-ru | 3120 | 95.29% | 94.81% | -0.48 | 1.43% | 1.59% |
| ru | days-ru | 166 | 91.57% | 92.17% | +0.60 | 0.00% | 0.00% |
| ru | counts-ru | 150 | 81.33% | 79.33% | -2.00 | 0.00% | 0.00% |
| hindsight | hindsight | 834 | 98.68% | 98.20% | -0.48 | 1.49% | 0.75% |
