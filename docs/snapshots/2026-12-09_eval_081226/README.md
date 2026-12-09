# Snapshot 2026-12-09 — 081226 fine-tune evaluation

Frozen baseline of the four evaluation runs used to decide whether
`ruen_081226` (the ru→fa SFT build) replaces `100826` (the en→fa specialist)
for the combined product. Taken before any reference-repair work: the numbers
here are what we must be able to reproduce after the fixes land.

- code state: commit `4bcf182` (branch `feat/hybrid-adapter-serving`)
- eval image: `translategemma:cu128-fa3-py312`,
  `sha256:3c3ce6bb9237c63e7fb816e6a1c4bb7acdf8539dfa74f715df8cf58be6cd03ae`
- MetricX: `google/metricx-24-hybrid-xl-v2p6-bfloat16` + `google/mt5-xl`
  tokenizer, max 1536, lower is better
- COMET: `Unbabel/wmt22-comet-da`
- adapters: `ruen` = `/workspace/tg_12b_ru_en_20261205/sft_final` (best ckpt,
  eval_loss 0.2376027), `100826` =
  `/workspace/translategemma-farsi-science_100826/sft/checkpoint-23500`
- every run scores the stock 12b `base` beside the adapter, same segments

Full run dirs (CSVs, reports, caches) stay on the GPU host:
`~/projects/code/evaluation_081226_{en2fa,ru2fa}_{ruen,100826}/`.
This directory holds the derived tables, the eval sets and the run configs.

## Results (`metrics.csv`)

| direction | system | n | MetricX ↓ | COMET ↑ | BLEU | chrF | clean |
|---|---|---|---|---|---|---|---|
| en→fa | base | 203 | 3.2562 | 0.6739 | 33.84 | 58.44 | 91.6% |
| en→fa | ruen | 203 | 2.9387 | 0.7152 | 76.57 | 86.60 | 94.6% |
| en→fa | 100826 | 203 | 3.0755 | 0.7083 | 75.38 | 86.00 | 94.1% |
| ru→fa | base | 1000 | 3.2759 | 0.6994 | 26.60 | 54.13 | 94.9% |
| ru→fa | ruen | 1000 | 3.4170 | 0.7217 | 52.45 | 71.58 | 95.5% |
| ru→fa | 100826 | 1000 | 3.8116 | 0.6945 | 44.26 | 66.34 | 95.2% |

Preservation (ru→fa): number 0.868→0.902, acronym 0.704→0.804,
formula 0.708→0.781 (base→ruen). `100826` on ru→fa: 0.951/0.800/0.826.

## Paired bootstrap (`bootstrap.txt`)

deltas are "new − old", sign flipped so positive = new system better;
10,000 resamples, 95% percentile CI.

| pair | direction | COMET | MetricX |
|---|---|---|---|
| base → ruen | en→fa | +0.0413 SIG | +0.3174 SIG |
| base → 100826 | en→fa | +0.0344 SIG | +0.1806 ns |
| 100826 → ruen | en→fa | +0.0069 ns | +0.1368 SIG |
| base → ruen | ru→fa | +0.0222 SIG | **−0.1410 SIG** |
| base → 100826 | ru→fa | −0.0049 ns | −0.5357 SIG |
| 100826 → ruen | ru→fa | +0.0271 SIG | +0.3947 SIG |

The one open conflict: on ru→fa MetricX prefers `base` while COMET, chrF, BLEU
and the preservation metrics prefer `ruen`. Analysis of that conflict (per-row
deltas, reference-completeness probes, exact-reference sanity runs) is in
`per_row_deltas_ru2fa.csv` and `ref_quality_*.csv`; conclusion was that the
ru→fa references are partially incomplete and MetricX-hybrid is trained to
punish a candidate that omits source material the reference also omits. Fix
plan: audit/repair references, then re-score; until then COMET is the gate.

## Files

- `metrics.csv` — one row per (direction, system), all summary metrics
- `bootstrap.txt` — paired bootstrap table above
- `per_row_deltas_{en2fa,ru2fa}.csv` — per-segment base vs adapter scores and
  deltas (`d_mx` positive = adapter worse), joinable on `sample_id`
- `ref_quality_{en2fa,ru2fa}.csv` — reference-completeness audit inputs:
  `n_src_sent`, `n_ref_sent`, `sent_ratio`, `char_ratio`, `ref_terminal`
- `data/{ru2fa_031226,en2fa_080826}/` — the exact eval sets (`data.jsonl`) plus
  their `evaluation_set.json` / `export.json` provenance
- `config/config_eval_*.yaml` — the four run configs
- `environment.json` — image id, model ids, adapter paths, dataset/config sha256

## Reference audit, as measured

| set | n | ref has final punct | sent_ratio < 0.9 | sent_ratio p05/p50/p95 | char_ratio p50 |
|---|---|---|---|---|---|
| ru2fa_031226 | 1000 | 88.7% | 18.7% | 0.50 / 1.00 / 2.00 | 0.88 |
| en2fa_080826 | 203 | 61.1% | 17.2% | 0.71 / 1.00 / 1.50 | 0.91 |

Final punctuation is a weak signal (en→fa has many legitimately unpunctuated
short segments), so the repair scripts must use several flags, not one.

## MetricX sanity reference points (2026-12-09, XL bf16)

- candidate = reference, hybrid mode: en→fa mean 2.03 (median 1.67, 40% > 2),
  ru→fa mean 2.15 (median 1.61, 37.5% > 2, max 12.9)
- worst ru→fa case `18067711`: adapter 9.625; same text + the source sentence
  the reference omits 1.953; base 1.680; reference-as-candidate 9.438 hybrid
  vs 0.574 with the reference-only format
- 120-row sample, candidate = reference: 10.8% > 5, 29% > 3; score correlates
  0.83 with reference token length
- MetricX-XL and XXL agree on direction (ru→fa adapter delta +0.07 / +0.31,
  corr 0.57)

So absolute MetricX values are not portable on this corpus. Only same-set
deltas and the paired bootstrap above are meaningful.

## Reproduce

```bash
cd ~/projects/code
docker run --rm --pull never --gpus all \
  -v "$PWD":/workspace -v /home/hrms/projects/offline_assets/models:/models \
  -e HF_HOME=/models -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  -w /workspace --entrypoint python3 \
  translategemma:cu128-fa3-py312 evaluate_translations.py --config config_eval_ru2fa_ruen.yaml
```

`report_evaluation.py --config config_eval_<run>.yaml --eval-dir <dir>` rebuilds
the HTML review report for any run dir.
