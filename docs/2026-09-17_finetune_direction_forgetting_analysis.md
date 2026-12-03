# 2026-09-17 — Fine-tune direction forgetting: why the merged model ignores `target_lang`

Companion to `2026-08-10_adapter_degeneration_analysis.md` (rendering/stop-token
degeneration). This document covers the second serving bug class found on
2026-09-17: the SFT-merged checkpoint at `/merged` produces the wrong
language for most non-English sources, and why. It also documents the
pipeline steps that caused it, the steps that failed to catch it, and the
fix options (merge-scale scan, retraining recipe, hybrid serving, release
gate).

## 1. Observed behavior (verified live, 2026-09-17)

Probed the live vLLM (container `translategemma`, model `translategemma`,
root `/merged`) with the checkpoint's **own** `chat_template.jinja`, rendered
locally, tokenized via the server's `/tokenize`, generated via
`/v1/completions` (greedy, stops `[1, 106]` — the gateway's exact path).
Full 12-cell matrix over en/fa/ru/zh (`scripts/probe_direction_matrix.py`):

| requested | output | verdict |
|---|---|---|
| en → fa | Persian | ✓ |
| en → ru | Russian (slightly rough) | ✓ |
| en → zh | Chinese | ✓ |
| ru → fa | Persian | ✓ |
| zh → fa | Persian | ✓ |
| zh → ru | Russian (rough) | ✓ (unexpected) |
| fa → en | **Persian — near-verbatim echo of the input** | ✗ |
| fa → ru | **Persian — echo** | ✗ |
| fa → zh | **Persian — echo** | ✗ |
| ru → en | **Russian — echo** | ✗ |
| ru → zh | **Persian — wrong third language** | ✗ |
| zh → en | **Chinese — echo** | ✗ |

The reliable pattern (greedy, reproducible):

- **target = fa** → always correct, from any source;
- **source = en** → target honored for any active language;
- **source = fa** → *always* Persian, whatever the target (echo);
- **source ∈ {ru, zh} and target ≠ fa** → **unreliable**: zh→ru happened to
  work, but ru→en and zh→en echo the source and ru→zh answers in Persian.
  Treat every such cell as unsupported — the serving matrix
  (`_pair_supported`) deliberately keeps only the reliable cells.

Two phrasings to retire:

- It is **not** "the model completely ignores `source_lang`/`target_lang`".
  The codes reach the model as the template's English instruction ("You are
  a professional X (x) to Y (y) translator … translate the following X text
  into Y") — rendered differently per pair, and obeyed in the two rows above.
  The instruction is disobeyed **only** in the (source≠en ∧ target≠fa) cell.
- The gateway is correct: it renders a different, valid prompt per pair and
  the model's *responses differ per pair* (en→ru returns Russian). The
  failure lives in the merged weights.

Why this was the right probe: vLLM's `/v1/chat/completions` cannot carry the
`source_lang_code`/`target_lang_code` content-part fields (its OpenAI layer
strips unknown keys; the template's schema assertion then 400s). Translation
prompts must go through locally rendered token ids on `/v1/completions`.

## 2. Pipeline audit — where the direction constraint comes from

### 2.1 Data curation — the root cause

`prepare_data.py` converts the raw corpus CSV (columns `id, en, fa, domain`)
into `data/sft_farsi_science.jsonl` with keys `id, domain, english, farsi`.
**All 66,808 rows are English source → Persian target.** No other direction
exists in the file.

`config.yaml` hardcodes the pair:

```yaml
data:
  source_lang: "en"
  target_lang: "fa"
```

The per-row override columns (`source_lang_column: src_lang`,
`target_lang_column: tgt_lang`, resolved by `language_pairs.py:
resolve_language_pair`) exist in the pipeline but are **never emitted** by
`prepare_data.py`/`split_dataset.py`, so every training row is rendered as
en→fa.

> **Update 2026-12-03.** This gap is closed: `prepare_data.py` stamps
> `src_lang`/`tgt_lang` (canonical columns, per-direction flags,
> `--id-prefix`, `--legacy-column-names`), and every consumer audits the rows
> before tokenization. The config fallback is still enabled by default but is
> logged with counts and `path:line`; `allow_config_language_fallback: false`
> makes a missing code fatal. The splitter dedups on
> `(src_lang, tgt_lang, source)`, records `directions` in the manifest, and
> evaluation writes per-direction metrics. The observations below describe
> the 2026-09 corpus and remain historically accurate.

Training: LoRA r=16 / alpha=32 / dropout 0.05 on all linear projections
(q/k/v/o/gate/up/down), 3 epochs, lr 2e-4, bf16, BFD packing, on top of
`google/translategemma-12b-it` (the deployed merged checkpoint is the 27b
line; same pipeline). DPO disabled.

### 2.2 No system prompt, no explicit capability cut — correction

Two things are **not** what happened:

- **No system prompt is used.** `train.py:197 format_translategemma_message`
  builds `[{role: user, content: [{type: text, source_lang_code, target_lang_code, text}]}]`
  and renders it through the checkpoint's own chat template. The template
  supports only user/model roles (it raises on anything else), so there is
  no system-message channel at all — nothing injects "always translate to
  Persian".
- **No step deletes other language pairs.** There is no masking, no
  unlearning, no template restriction (the template's language table lists
  all 55 languages incl. regional variants — fa→en would render perfectly
  fine). The other directions are lost **emergently**: three epochs of
  single-direction domain SFT move the shared multilingual weights so that
  the base model's cross-lingual routing no longer wins for non-English
  sources. That is catastrophic forgetting, not a configured constraint.

So the answer to "do we enforce en→fa?": **the data enforces it, implicitly,
completely, and the eval never looked anywhere else.**

### 2.3 Evaluation design — why it was invisible

Every evaluation surface in the repo is a slice of the *same en→fa corpus*:

- Train-time val/test: `data/splits/test.jsonl` (from `sft_farsi_science.jsonl`);
- Degeneration audit + `max_degeneration_rate: 0.15` gate: same set;
- Standalone benchmark: `benchmark_config.yaml` — title: *"English →
  Persian Translation Benchmark"*, dataset `data/splits/test.jsonl`,
  `source_lang: en, target_lang: fa`;
- Testsets: `data/testsets/flores200_devtest_en_fa.csv`,
  `data/testsets/ntrex_en_fa.csv` — both en→fa.

The repo even contains a `source_copy` transparent metric (exactly the
failure we shipped) and an `empty_output` metric — all pointed at en→fa,
where they can never fire. `run_baseline: true` compares base vs adapter,
but on en→fa only, so it proves the intended win and is silent about the
other 55×54 pairs. **The directional breakage was structurally
unmeasurable in this pipeline.**

### 2.4 Merge step — clean

`scripts/merge_lora_adapter.py` does a faithful bf16 merge
(`W ← W + (alpha/r)·BA`, never into 4-bit), writes the processor
(tokenizer + chat template) and a `generation_config.json` whose stop set
includes `<end_of_turn>` (106). A merge cannot *create* a directional prior;
it bakes in exactly what the adapter learned. The one merge-adjacent trap —
training/inference rendering mismatch (the 8-space marker) — is documented
and fixed in `2026-08-10_adapter_degeneration_analysis.md`.

### 2.5 Serving assumption — the silent failure mode

The gateway and the OpenWebUI front ends advertised all pairs and routed
every request to the one model, so an unsupported pair returned a
near-verbatim echo of the input with HTTP 200. Fixed 2026-09-17:
`scripts/translation_core.py` `resolve_direction` now encodes the supported
matrix (`en → any active`, `ru/zh → fa` only, `fa → nothing to translate`)
and returns a localized `unsupported_pair` / same-language guide instead of
calling the model (tool v2.7.0 / pipe v1.2.0). The serving matrix is
hand-maintained for now — it should be derived from the release gate below.

## 3. Why the model *echoes* (mechanism), with external corroboration

The rendered prompt for fa→en is well-formed and in-distribution in *form*
(same template, same instruction structure as the training rows — only the
language names differ). What 66.8k × 3 epochs of en→fa changed:

1. **Task-inference skew.** Language models infer the task from the prompt's
   surface form. Fine-tuning skews that inference toward the fine-tuning
   distribution (Kotha et al., ICLR 2024, arXiv:2309.10105). After en→fa-only
   SFT, "translation frame + non-English input" is inferred as
   *continue/paraphrase this text* (the strongest learned continuation),
   not as *map cross-lingually to the named target*. English inputs are
   anchored by the base model's much stronger English-side alignment, which
   is why en→ru still works (roughly) — the skew, not the capability, is
   gone.
2. **Catastrophic forgetting of the other directions.** Fine-tuning
   multilingual models on specific languages degrades languages unseen in
   fine-tuning; the model/data scale ratio is a primary determinant, and
   **instruction-following ability — not architecture — is what retains
   multilingual knowledge** (Liu & Niehues, MRL Workshop 2025,
   arXiv:2510.19546). Note their finding that **PEFT offers no clear
   advantage over full fine-tuning in mitigating this forgetting** in
   multilingual MT — the LoRA choice softened the forgetting (Biderman et
   al., TMLR 2024, arXiv:2405.09673: LoRA "forgets less" than full FT,
   consistent with our *partial* breakage) but did not prevent it.
3. **Target-language prior.** The model's only trained target is Persian, so
   "produce a translation of this text" resolves to Persian whenever the
   source-language anchor is strong enough (Persian/Russian/Chinese
   inputs), and to a source-language continuation when the target instruction
   loses the competition.

Net: a single-direction SFT corpus does not teach "translate to Y"; it
teaches "in this frame, the output is Persian, and non-English text
continues as itself."

## 4. Fix options, ranked

### Option A — Merge-scale scan (no retraining; measure before believing)

The merge is a linear interpolation in weight space:

```
W(λ) = W_base + λ · (alpha/r) · B·A ,   λ ∈ [0, 1]
```

`λ=1` is the current `/merged` (best en→fa domain quality, broken
directions); `λ→0` is exactly the base model (all 55 languages both ways,
no domain gain). This is task-vector scaling (Ilharco et al., ICLR 2023,
arXiv:2212.04089 — scaling/negating a task vector steers behavior in the
predicted direction). Because domain gain and the directional prior live in
the **same** low-rank delta, one global λ cannot separate them — but it can
trade them, and the trade may be acceptable:

**Experiment (GPU host, cheap) — tooling exists, two commands per λ:**
1. `python scripts/merge_lora_adapter.py <adapter> <out-lambda> \
   --merge-scale <λ>` (damps `LoraLayer.scaling` before
   `merge_and_unload`; records `merge_scale` in `merge_metadata.json`).
2. Serve each merge (e.g. `vllm serve <out-lambda> --served-model-name
   translategemma-lambda`) and probe it:
   `python scripts/probe_direction_matrix.py --vllm-url <…>/v1 \
   --model <name> --tokenizer-dir <dir with chat_template.jinja>` —
   judges every (src, tgt) cell by Unicode script (PASS / ECHO / WRONG /
   MIXED) and exits 0 iff every *supported* cell (en → any, <non-en> → fa)
   lands in the target script.
3. Also track a small en→fa domain sample from `data/splits/test.jsonl`
   (MetricX or COMET) against λ, to see the domain gain side of the trade.
4. Pick the largest λ whose direction matrix is clean, *if* its en→fa
   domain score is still meaningfully above base.

Expectation-setting: the current breakage is strong (full echoes), so the λ
that restores directions may cost a large share of the domain gain. If the
frontier disappoints, Options B/C.

Caveats: vLLM's `--enable-lora` serving is the same math as merging —
serving the adapter unmerged buys nothing directionally. Per-layer/per-module
λ (e.g. scale only attention, keep MLP at λ=1) widens the search space and
is worth trying if a single λ is unsatisfactory, but it is a heuristic
search, not a fix.

### Option B — Retrain with contract-covering data (the real fix)

1. **Cover the serving contract.** Every (src, tgt) pair the deployment
   will serve must appear in the SFT mix. The fa→en mirror is *free*: flip
   the columns of the same corpus (`source_text=fa`, `target_text=en`,
   `src_lang=fa`, `tgt_lang=en`) — `resolve_language_pair` already supports
   per-row codes, so only `prepare_data.py`/`split_dataset.py` need to emit
   the lang columns. Dedup must key on (source, target) pairs, not source
   alone, once mirrors exist. *(Implemented 2026-12-03: converter stamps the
   codes; the splitter dedups on the pair and records the direction mix.)*
2. **Cross-lingual replay / alignment mix.** Mix a slice (commonly 10–30%)
   of the base model's native pairs — e.g. a WMT24++-style or FLORES-200
   sample across the active languages, rendered through the same template —
   into the SFT batches. Liu & Niehues (2025) show cross-lingual alignment
   *mitigates* forgetting and can even transfer positively to unseen target
   languages. This is the standard answer to "fine-tune improved pair X but
   broke pair Y".
3. **Softer adapter (secondary lever, only if replay is insufficient):**
   fewer epochs (3 → 1–2; the run already early-stops on val loss), lower
   r/alpha, or restrict `target_modules` (MLP-only, or last-N layers) so the
   base attention routing survives.
4. **Gate the release** (Section 5) before any merge ships.

### Option C — Hybrid serving (no retraining, keeps the best of both) — **chosen (2026-09-17), deployed 2026-09-18**

Operational runbook (paths, bring-up, gate, cutover, rollback):
`docs/2026-09-18_hybrid_adapter_serving_runbook.md`.

The adapter (or its merge) answers where it is good; the **stock base model**
answers everything else. The base is `google/translategemma-12b-it` —
confirmed by the adapter's `adapter_config.json:base_model_name_or_path`
(this section originally said 27b; that was wrong) — and it supports all 55
languages in both directions (the model card's own example is a non-English
source, cs→de-DE). So every pair the merged model breaks simply goes to the
base.

One routing fact dominates the design: **the adapter cannot do fa→en** (§1:
it echoes Persian). "Bidirectional EN-FA" therefore only works *through the
routing itself*, not through the specialized endpoint:

```
en → fa            → adapter   (the one trained pair; the domain gain lives here)
everything else    → base      (fa → en, en → ru, ru → zh, ...)
```

The base must be exactly the one the adapter trained on (12b-it here); a
mismatched base + adapter loads without error and answers in garbage.

**Serving variant B (chosen): one instance — stock base + `--enable-lora`.**

```
vllm serve <base-12b-it-dir> \
    --served-model-name translategemma \
    --enable-lora --max-loras 1 --max-lora-rank 16 \
    --lora-modules tg-fa=<adapter-dir> \
    --trust-remote-code ...
```

`/v1/models` then lists both `translategemma` (base only) and `tg-fa`
(base + adapter); the gateway picks the `model` name per direction
(behind `TG_VLLM_MODEL_ADAPTER` in `api/`; unset = today's single-model
behaviour, so cutover is a config change and rollback is unsetting it).
Memory ≈ one 12B deployment plus a few hundred MB of adapter — today's
single-instance footprint. Variant A (two instances, merged + stock base)
remains the fallback if vLLM's LoRA path misbehaves on this model; it costs
a second weight copy, and the repo's `quantizer` compose service exists
precisely to make two 12B models fit one GPU via FP8.

**vLLM image (verified 2026-09-17 from source, `v0.13.0` tag):**
`Gemma3ForConditionalGeneration` — the architecture TranslateGemma's
config.json declares — implements `SupportsLoRA` in vLLM v0.13.0, and its
`packed_modules_mapping` (`qkv_proj`, `gate_up_proj`) plus the plain
`o_proj` / `down_proj` cover the adapter's all-linear target modules. The
current v0.13 image can serve this hybrid; no image change is required.
The `vllm/vllm-openai:qwen38` image also present on the GPU host is **not**
used for it: it is a private build (image label
`inferactinc/dev:wtn-3a09141-x86_64-cu13.0.1`, CUDA 13.0.1, built from
commit 3a09141… which is absent from the public vllm repository), so its
vLLM version and diff cannot be audited here, and it buys nothing for
Gemma3. If the v0.13 LoRA path fails at runtime, trying qwen38 is the
fallback test, not the plan.

**Base config gotcha (hit 2026-09-18 on the GPU host):** the stock base
served straight from the HF cache snapshot dies at startup — vLLM 0.13's
`ModelConfig` validation rejects the Google-published config.json:
`text_config.rope_parameters should have a 'rope_type' key` (it carries
`{"factor": 8.0}` only). The merged checkpoint's config passes the same
validation because the merge re-saves it through transformers, which fills
in `"rope_type": "linear"` (plus `rope_scaling`/`rope_theta` siblings). So
the hybrid serves a **prepped base dir**: a copy of the cache snapshot with
that one key added to `text_config.rope_parameters`
(`/home/hrms/projects/code/merged/translategemma-12b-it-base`; prep recipe
and the full bring-up/gate/cutover procedure:
`docs/2026-09-18_hybrid_adapter_serving_runbook.md`). The raw cache
snapshot stays untouched.

**Pre-cutover gate (extends §5):**
1. `scripts/probe_direction_matrix.py --model tg-fa` → en→fa (and every
   →fa cell kept on the adapter) PASS; `--model translategemma` → all 12
   cells PASS — this also proves the stock base is fully bidirectional on
   *this* vLLM build.
2. Adapter fidelity: `scripts/check_adapter_fidelity.py` measures greedy
   en→fa agreement between the reference (today's `/merged`) and the
   candidate (`tg-fa` on the hybrid server) — same gateway rendering on
   both sides, so the only variable is the weights; judged exactly and
   whitespace-normalised over a sample (default: the committed
   `data/testsets/flores200_devtest_en_fa.csv`) (gate check 3, now reading
   "adapter ≈ merge" instead of "merge ≈ base+adapter").
3. fa→en via the base: probe verdict plus an eyeball of ~10 samples.
4. p50/p99 latency: adapter path vs merged path (the per-request LoRA
   overhead), base path vs today.

### Option D — Accept and guard (done)

v2.7.0/v1.2.0: the front ends encode the validated matrix, Persian input and
out-of-matrix pairs get localized guides instead of echoed "translations",
and the limit is documented here, in AGENTS.md, and in
`docs/OPENWEBUI_INTEGRATION.md` §8. This is necessary *regardless* of A–C:
serving should never promise more than the release gate proved.

## 5. Release gate — "so it never happens in serving again"

Freeze a multi-directional regression suite (per-row `src_lang`/`tgt_lang`
are already supported by `resolve_language_pair` and the eval path). The
suite = the serving contract (en→fa domain set, fa→en mirror sample, ru→fa,
zh→fa, en→ru, …) + a small all-language sample for drift watching.

A merge may ship only if **all three** hold:

1. **Domain win** — en→fa beats the base model (MetricX/COMET on the domain
   test set; that is the point of the fine-tune).
2. **No regression** — every direction in the serving contract is within a
   threshold of the *base model* (e.g. COMET drop < 0.02–0.05;
   degeneration/`source_copy` rate ≤ base; the existing
   `degeneration_audit` machinery runs unchanged, just on more pairs).
3. **Merge fidelity** — merged checkpoint ≈ base+PEFT-adapter on the same
   suite (guards the 8-space-rendering class of bugs).

Then the serving matrix (today: `_pair_supported` in
`scripts/translation_core.py`) is *derived from the pairs that passed*, not
hand-assumed, and `/model-info` can expose it.

## 6. Small data-hygiene asserts (while touching the pipeline)

- No rows with `src == tgt` (still not asserted; add it to the validator).
- Non-blank lang codes per row — done 2026-12-03 (`language_pairs` audit +
  `scripts/validate_sft_data.py`); the fallback is logged, and strict mode
  makes missing codes fatal.
- Dedup on (source, target) text pair once mirror rows exist — done
  2026-12-03 (`split_dataset.py` keys on `(src_lang, tgt_lang, source)`).
- Record the direction mix of the corpus in `split_manifest.json` so a
  future single-direction corpus is visible at a glance — done 2026-12-03
  (`directions` per split + `language_fallback_rows`).

## 7. Corrections to earlier statements in this session

- "LoRA is why it broke / LoRA preserves base behavior": LoRA *reduced* the
  forgetting (en→ru survives) but multilingual-MT-specific evidence shows
  PEFT offers no clear mitigation advantage (arXiv:2510.19546). The root
  cause is the single-direction corpus, not the adaptation method.
- "The model ignores the language codes": false — it obeys them in
  (source=en) ∨ (target=fa); see the matrix in §1.
- Option C's "stock `translategemma-27b-it`": false — the adapter's
  `adapter_config.json` records `base_model_name_or_path` as
  `google/translategemma-12b-it`. The hybrid base must be that exact model.

## References

- Liu, D., Niehues, J. (2025). *Conditions for Catastrophic Forgetting in
  Multilingual Translation.* MRL Workshop 2025. arXiv:2510.19546.
- Biderman, D. et al. (2024). *LoRA Learns Less and Forgets Less.* TMLR
  2024. arXiv:2405.09673.
- Kotha, S., Mitchell Springer, J., Raghunathan, A. (2024). *Understanding
  Catastrophic Forgetting in Language Models via Implicit Inference.* ICLR
  2024. arXiv:2309.10105.
- Ilharco, G. et al. (2023). *Editing Models with Task Arithmetic.* ICLR
  2023. arXiv:2212.04089.
- Google. *TranslateGemma model card* (`google/translategemma-27b-it`): 55
  languages; template schema (content part requires `source_lang_code` /
  `target_lang_code`); official example uses a non-English source (cs→de).
- Repo: `docs/2026-08-10_adapter_degeneration_analysis.md` (rendering and
  stop-token failure class, already fixed).
