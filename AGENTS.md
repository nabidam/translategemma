# TranslateGemma — working notes for agents

## Machine roles

- **This machine is development-only.** No GPU, no vLLM, no heavy ML
  dependencies (do not install torch/vllm here). Python work uses the test
  venv at `/tmp/opencode/tgvenv`.
- **The serving stack (vLLM + gateway) runs on a separate GPU host**
  (the API/gateway may run on yet another machine). The vLLM server is
  reachable from this machine through an **SSH port forward on
  `localhost:50003`** and serves a single model named **`translategemma`**:
  - `TG_VLLM_BASE_URL=http://localhost:50003/v1`
  - `TG_VLLM_MODEL=translategemma`
  - vLLM container on the GPU host: `translategemma` (`vllm serve /merged
    --served-model-name translategemma --trust-remote-code ...`); model root
    inside it: `/merged` (the SFT-merged checkpoint). Probe with
    `curl localhost:50003/v1/models`.
  - Prod compose on the GPU host: `/home/dev/projects/ai/prompt/serve/docker-compose.yml`
    (6-GPU machine; `translategemma` = /merged on GPU 1, host port 7074; the
    `qwen38` image runs two *other* workloads there — Qwen3.8 and gemma4).
    `translategemma-hybrid` (base 12b + `--enable-lora --lora-modules
    tg-fa=/adapter`, same GPU, host port 7075) is the hybrid candidate,
    side-by-side with /merged for the pre-cutover gate.
  - The checkpoint family is **12B**: the adapter's `adapter_config.json`
    records `base_model_name_or_path = google/translategemma-12b-it`
    (checked 2026-09-17). Any hybrid/second deployment must use that exact
    base.
  - The GPU host also has `vllm/vllm-openai:qwen38`. Do NOT use it for this
    stack: private build (label `inferactinc/dev:wtn-3a09141`, CUDA 13.0.1,
    commit absent from the public vllm repo → unauditable), no benefit for
    Gemma3. The deployed v0.13 image already supports what the hybrid needs:
    `Gemma3ForConditionalGeneration` implements `SupportsLoRA` in v0.13.0
    source, with a packed-module mapping covering the adapter's all-linear
    targets.
  - **Hybrid serving (LIVE since 2026-09-18, branch
    `feat/hybrid-adapter-serving`)**:
    one instance, stock base + `--enable-lora --max-loras 1 --max-lora-rank
    16 --lora-modules tg-fa=<adapter-dir>`; `/v1/models` lists `translategemma`
    (base) and `tg-fa` (base+adapter). Gateway routes per direction behind
    `TG_VLLM_MODEL_ADAPTER` (unset = today's single-model behaviour):
    en→fa → adapter, everything else (incl. fa→en, which the adapter CANNOT
    do — it echoes Persian) → base. Details + pre-cutover gate:
    `docs/2026-09-17_finetune_direction_forgetting_analysis.md` §Option C.
    Gate tooling: `scripts/probe_direction_matrix.py` (directions, per
    endpoint) and `scripts/check_adapter_fidelity.py` (adapter ≈ merged on
    en→fa; default bar 80% — lowered 2026-09-18, see below).
  - **Known behaviour (measured 2026-09-18): bf16 greedy serving is not
    bit-stable.** vLLM 0.13 on this stack has a small run-to-run logit
    jitter; when a sample's top-2 logits are within ~0.06, the argmax flips
    run-to-run (preposition/word-order level, quality-neutral, chrF vs gold
    at parity). Not hybrid- or LoRA-specific: today's `/merged` flips on
    10/100 of this same test set. Fidelity gate bar is therefore
    80% string + inspected diffs, not 90%. Full evidence:
    `docs/2026-09-18_hybrid_adapter_serving_runbook.md` §"Step 2 results".
  - **Gotcha (hit 2026-09-18): the raw base in the HF cache does not boot
    under vLLM 0.13.** The Google-published config.json fails
    `ModelConfig` validation — `text_config.rope_parameters` lacks the
    `rope_type` key — while `/merged`'s config passes because the merge
    re-saves it through transformers, which fills it in. Serve a *prepped*
    base dir (copy of the cache snapshot + `rope_parameters.rope_type="linear"`)
    from `/home/hrms/projects/code/merged/translategemma-12b-it-base`;
    recipe + full procedure in
    `docs/2026-09-18_hybrid_adapter_serving_runbook.md`.
  - The chat template lives in a **standalone `/merged/chat_template.jinja`**
    file — `tokenizer_config.json` carries no `chat_template` key. Any local
    tokenizer copy for the gateway must include that jinja file, or
    `apply_chat_template` fails.
  - **Model capability limit (verified 2026-09-17 against the live
    `/merged`; routed around 2026-09-18)**: the SFT-merged checkpoint
    follows the template's language instruction only when the source is
    English (en→fa, en→ru, ... work). With a non-English source it ignores
    `target_lang_code` and reproduces the source language (fa→en, fa→ru,
    ru→en, zh→en all echo the input); Persian output works from any source
    (ru→fa, zh→fa). "Always translates to Persian" from Persian input is
    this model limit, not an API bug — but users no longer hit it: the live
    hybrid gateway routes only en→fa to the adapter and every other pair to
    the stock 12b base (all 55 languages both ways). The SFT checkpoint
    itself is unchanged. Root cause, mechanism, and fix options (merge-scale
    scan, mirror-data retrain + replay, hybrid serving, release gate):
    `docs/2026-09-17_finetune_direction_forgetting_analysis.md`.
- The gateway (`api/`) is a **light** service — it holds only the tokenizer
  and renders prompts, no weights — so it can run on this machine against the
  forwarded vLLM (see `api/.env.example`; set the two `TG_VLLM_*` values above
  and point `TG_TOKENIZER_PATH`/`TG_BASE_MODEL_ID` at a local copy of the
  checkpoint's tokenizer files, e.g. copied from the GPU host's model dir).
- The checkpoint files (weights, tokenizer) live on the GPU host (mounted as
  `/merged` in the vLLM container, `MODELS_DIR` for the gateway). To render
  prompts locally you only need the tokenizer files: `tokenizer.json`,
  `tokenizer_config.json`, **`chat_template.jinja` (standalone — the
  template is NOT in tokenizer_config.json)**,
  `special_tokens_map.json`, `preprocessor_config.json`,
  `generation_config.json`. A local copy without the jinja file cannot
  render prompts.

## Tests

```
/tmp/opencode/tgvenv/bin/python -m pytest tests/ -q \
  --ignore=tests/test_translation_benchmark.py \
  --ignore=tests/test_lora_configuration.py
```

(`test_translation_benchmark.py` needs pandas/torch;
`test_lora_configuration.py::test_every_lora_constructor_uses_configured_exclusions`
fails on a clean tree — pre-existing.)

The venv lives under `/tmp` and is not persistent. If it was cleared, the full
suite cannot run on this dev box (torch/transformers/datasets are deliberately
not installed here). Light modules — `language_pairs`, `split_dataset`,
`tests/test_language_pairs.py`, `tests/test_split_dataset.py`, and the
OpenWebUI core/deployable tests — run under the system `python3` + pytest.

## Multi-direction / mixed-language SFT data

- **Supported per row.** Every SFT/DPO row may carry `src_lang`/`tgt_lang`
  (names from `data.source_lang_column` / `data.target_lang_column`), so one
  JSONL can mix directions such as en→fa and ru→fa. Resolution is centralised
  in `language_pairs.resolve_language_pair` and used by
  `train.py` (`tokenize_sft_dataset`, `format_dpo`),
  `evaluate_translations.py`, `scripts/analyze_token_lengths.py`, and
  `split_dataset.py`. Contract/user-facing summary: `README.md` §Data
  contract.
- **One file per split.** `train.py` takes a single
  `data.train_sft_dataset_path` (same for validation/test); two corpora must
  be concatenated into one JSONL first. A YAML list is not supported:
  `_prepared_cache_path` calls `Path(path)`.
- **Mixing is size-proportional by default.** A 10:1 en:ru row mix trains at
  roughly 10:1. `scripts/balance_directions.py` equalizes or reweights before
  splitting (`--ratios "en->fa=2,ru->fa=1"`, `--target-rows`,
  `--allow-upsample`). Sampling is row-level, so balance before document
  splitting if partial documents matter.
- **Dedup keys on the pair.** `split_dataset.py` dedupes on
  `(src_lang, tgt_lang, source_text)`, so the same sentence in two directions
  survives (see `test_create_splits_does_not_deduplicate_across_language_pairs`).
  Document grouping uses only the part of `id` before the delimiter, not the
  language: independent corpora should use distinct id namespaces, otherwise
  same-numbered rows are treated as one document. `prepare_data.py --id-prefix`
  stamps one.
- **Fallback is on by default but never silent.** A missing or blank
  `src_lang`/`tgt_lang` uses `data.source_lang`/`data.target_lang`; the audit
  logs a WARNING with counts, the fallback pair, and the first file lines.
  `data.allow_config_language_fallback: false` makes any missing code a hard
  `path:line` error before tokenization, in training, DPO, evaluation, and
  `split_dataset.py`. Mixed corpora should use strict mode and
  `scripts/validate_sft_data.py --fail-on-fallback`.
- **Pair acceptance is checked against the template.** Before tokenizing,
  training renders one dummy message per distinct pair; the template (not a
  hard-coded list) decides whether a code is valid, and a rejection names the
  pair instead of surfacing inside a `dataset.map` worker.
- **`prepare_data.py` emits both codes.** Defaults match `config.yaml`
  (`source_text`/`target_text` + `src_lang`/`tgt_lang`); `--source-column`,
  `--target-column`, `--source-lang`, `--target-lang` convert another
  direction, `--id-prefix` avoids id collisions, and `--legacy-column-names`
  reproduces old `english`/`farsi` output.
- **Evaluation reports per direction.** `summary.json` keeps the blended
  corpus score and adds a `per_direction` block keyed `src->tgt`;
  `<prefix>_summary_by_direction.json` holds the same block alone.
  `detailed_scores.csv` gains `resolved_src_lang`/`resolved_tgt_lang` (the
  raw columns may be absent when the fallback supplied the pair) beside the
  hard-coded `generated_farsi`. `split_manifest.json` now records
  `directions` per split and `language_fallback_rows`.
- **Verified on this dev box (2026-12-03, no HF/torch):**
  `tests/test_language_pairs.py`, `tests/test_split_dataset.py`,
  `tests/test_data_scripts.py` — 18 passed. `split_dataset.create_splits` on a
  synthetic 60 en→fa / 40 ru→fa corpus keeps both pairs in every split;
  `prepare_data.py` + `scripts/validate_sft_data.py` + `scripts/balance_directions.py`
  were exercised end-to-end on temp CSVs/JSONL. `train.py --dry-run` is
  **not** runnable here: it calls `AutoProcessor.from_pretrained` before
  tokenization, so it needs transformers.

## OpenWebUI integration (scripts/)

- `scripts/translation_core.py` is the canonical shared core;
  `scripts/openwebui_tool.front` / `scripts/openwebui_pipe.front` are the front
  ends. `scripts/build_deployables.py` generates `scripts/openwebui_tool.py` /
  `scripts/openwebui_pipe.py` **and** re-splices the two code blocks in
  `docs/OPENWEBUI_INTEGRATION.md`. `tests/test_deployables.py` pins all three
  identities. Edit the core or a `.front`, run the builder, never hand-edit
  the generated `.py` files or the doc code blocks.
- The doc's §1 ASCII box is fixed width (75 chars) — preserve line length when
  editing it.
- The vLLM OpenAI endpoint (`/v1/chat/completions`) **cannot** carry the
  TranslateGemma `source_lang_code`/`target_lang_code` content-part fields
  (its OpenAI layer strips unknown part keys and the template's schema
  assertion then 400s). Translation prompts must go through
  `/v1/completions` with locally rendered token ids — exactly what the gateway
  does. For quick probes of the live model, render the user message with the
  checkpoint's own `chat_template.jinja` (it turns the codes into an English
  instruction: "You are a professional X (x) to Y (y) translator...") and
  tokenize the rendering with the server's `/tokenize` endpoint.
