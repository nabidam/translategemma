# Hybrid adapter serving — runbook (2026-09-18)

Deployment procedure for the chosen fix (Option C, variant B) from
`docs/2026-09-17_finetune_direction_forgetting_analysis.md`: one vLLM
instance serving the **stock 12b base** with the **SFT adapter as a LoRA
module**; the gateway routes **en→fa → adapter** and **every other
direction (incl. fa→en, which the adapter cannot do) → base**. The stock
base does all 55 languages both ways, so the pairs the SFT checkpoint
breaks simply never touch it.

Code behind this: branch `feat/hybrid-adapter-serving` (`api/` router +
`scripts/probe_direction_matrix.py` + `scripts/check_adapter_fidelity.py`).

**Status (2026-09-18): cutover performed and verified.** The gateway (WSL
box, :8888) fronts 7075 with `adapter_model=tg-fa`: en→fa → adapter, every
other direction → base. fa→en now answers English — the original
"always translates to Persian" bug is gone for users. One catch hit and
fixed along the way: the adapter env var was silently ignored at first
(design bug — see Step 3 verification).

## Layout (GPU host)

Prod compose: `/home/dev/projects/ai/prompt/serve/docker-compose.yml`
(6-GPU machine).

| Service | Weights | GPU | Host port | Role |
|---|---|---|---|---|
| `translategemma` | `/merged` (SFT-merged) | 1 | 7074 | Current production + fidelity reference (runs at **0.45** during the gate window — see memory note) |
| `translategemma-hybrid` | stock base + `tg-fa` LoRA module | 1 | 7075 | Candidate at **0.5** |

**GPU 1 memory arithmetic (measured 2026-09-18, H200 NVL 143.8 GiB):**
each vLLM instance carries ~2 GiB of overhead (CUDA context, NCCL, CUDA
graphs, allocator) *on top of* its `util × total` reservation — the hybrid
at 0.5 actually holds 73.6 GiB. Two 0.5 instances on one GPU claim
100% + 4 GiB and can never coexist; the second one to start dies with
`ValueError: Free memory on device ... less than desired GPU memory
utilization`. So the gate window runs the reference at **0.45** next to
the hybrid's 0.5. After cutover the hybrid takes the whole GPU and goes to
**0.85**.

`/v1/models` on 7075 lists both `translategemma` (base only) and `tg-fa`
(base + adapter). The gateway runs on a separate machine and reaches the
host over the existing SSH forwards (`50003 → 7074` today; add
`50004 → 7075` for the gate).

## Step 0 — Prepped base dir (GPU host, one-time)

The stock base must be served from a **prepped dir**, not the raw HF cache
snapshot. The Google-published `config.json` in the snapshot fails vLLM
0.13's `ModelConfig` validation — `text_config.rope_parameters` lacks a
top-level `rope_type` key. `/merged`'s config passes the same validation
because the merge re-saves it through transformers, which fills
`"rope_type": "linear"` in. Prepping = copy of the snapshot + that one key;
the cache stays untouched:

```
DEST=/home/hrms/projects/code/merged/translategemma-12b-it-base
mkdir -p $DEST
cp -rL /home/hrms/projects/offline_assets/models/hub/models--google--translategemma-12b-it/snapshots/d1b225e1caa17f1ddc7e62065d8637d0923f34e2/. $DEST/
python3 -c "import json; p='$DEST/config.json'; c=json.load(open(p)); print('before:', c['text_config']['rope_parameters']); c['text_config']['rope_parameters'].setdefault('rope_type','linear'); json.dump(c, open(p,'w'), indent=2); print('after:', c['text_config']['rope_parameters'])"
```

`cp -rL` dereferences the cache's blob symlinks, so the result is a
standalone directory. The `print` before/after must show `rope_type`
appearing and `factor` untouched. If the before/after differs from that
(e.g. a different `factor`), stop and check the source snapshot before
serving.

The snapshot's `text_config.rope_parameters` is in the **transformers-v5
nested form** (`full_attention`/`sliding_attention` sub-dicts, no top-level
`rope_type`). The recipe adds only the top-level key; the nested structure
stays. That is exactly what vLLM 0.13.0 consumes: `gemma3.py` picks
`rope_parameters[layer_type]` when the layer type is a key (the v5 form)
and falls back to the flat dict otherwise (the v4 form that `/merged`
carries). Both forms are supported — no flattening needed.

**The prepped dir must be bind-mounted into the hybrid service.** A host
path in the service `command` is not visible inside the container; vLLM's
`get_model_path` then treats it as a Hub repo id and dies with
`HFValidationError: Repo id must be in the form 'repo_name'`. Mount it
next to the adapter volume and point the model argument at the in-container
path:

```yaml
    volumes:
      - /home/hrms/projects/code/merged/translategemma-12b-it-base:/base:ro
    command:
      - "/base"
```

## Step 1 — Bring up the hybrid (GPU host)

```
cd /home/dev/projects/ai/prompt/serve
docker compose up -d translategemma-hybrid
docker compose logs -f translategemma-hybrid
```

Load takes minutes (12B + CUDA graph capture). Success looks like
`/v1/models` answering with both model names:

```
curl -s localhost:7075/v1/models | grep '"id"'
# expect: "translategemma" and "tg-fa"
```

Failure signals, in the order they appear in that startup:

| Signal in the log | Meaning | Action |
|---|---|---|
| `rope_parameters should have a 'rope_type' key` | Prepped dir missing or unpached | Redo Step 0 |
| LoRA module load error naming a module | vLLM's LoRA path doesn't cover that module on this model | Fallback: variant A (two instances, `quantizer` compose service can FP8 them) or the qwen38-image test |
 | KV-cache budget error at 131k context | 0.5 GPU budget too small for the full context | Add `--max-model-len` `8192` to the service command |
 | `ValueError: Free memory on device ... less than desired GPU memory utilization` | Two instances over-reserve the shared GPU (see memory note) | Drop the service that starts second to 0.45 for the gate window, restart it |

Expected, harmless log noise (per vision layer, seen 2026-09-18):
`model_manager.py ... Regarding multimodal models, vLLM currently only
supports adding LoRA to language model, vision_tower... will be ignored`.
The SFT adapter targets text-model linears only, so no LoRA weights exist
for the vision tower — nothing is dropped. Same noise:
`The tokenizer you are loading from ... with an incorrect regex pattern:
.../Mistral-Small-3.1-24B-Instruct-2503/discussions/84 ...` — a vLLM
false positive that fires on Gemma tokenizers (their pre-tokenization regex
matches the Mistral pattern); tokenization is correct, and `/merged` has
carried this warning since it was first deployed.

## Step 2 — Pre-cutover gate (dev machine)

Add the second forward next to the existing one, then run the checks in
order; each has a hard pass bar. `--tokenizer-dir` is any local copy of
the base's tokenizer files **including the standalone `chat_template.jinja`**
(the template is not inside `tokenizer_config.json` — see `AGENTS.md`).

```
ssh -N -f -L 50004:localhost:7075 <gpu-host>
```

**2a — adapter side: en→fa must PASS** (other cells are informational):

```
/tmp/opencode/tgvenv/bin/python scripts/probe_direction_matrix.py \
  --vllm-url http://localhost:50004/v1 --model tg-fa \
  --tokenizer-dir <tokenizer dir>
```

**2b — base side: ALL 12 cells must PASS.** This proves the stock base is
fully bidirectional on *this* vLLM build — the hybrid's whole premise. Any
non-PASS cell here means that pair is not actually fixed; escalate before
cutover.

```
/tmp/opencode/tgvenv/bin/python scripts/probe_direction_matrix.py \
  --vllm-url http://localhost:50004/v1 --model translategemma \
  --tokenizer-dir <tokenizer dir>
```

**2c — fidelity: `tg-fa` ≈ today's `/merged`** (reference 50003, candidate
50004). Same gateway rendering on both sides, so the only variable is the
weights. Pass (revised 2026-09-18, see below): normalised agreement ≥ 80%,
**and** every diff sample inspected as semantically equivalent, **and**
quality vs the gold Persian (chrF) at parity. The original 90% bar was
unattainable: both engines have a ~10% run-to-run self-consistency noise
floor (bf16 near-tie flips — see "Nondeterminism" below).

```
/tmp/opencode/tgvenv/bin/python scripts/check_adapter_fidelity.py \
  --ref-url http://localhost:50003/v1 --ref-model translategemma \
  --cand-url http://localhost:50004/v1 --cand-model tg-fa \
  --tokenizer-dir <tokenizer dir> --max-samples 25
```

**2d — latency:** a few timed en→fa requests against 7075/`tg-fa` vs 7074;
the per-request LoRA overhead should keep the adapter path within ~10–20%.
Base-pair latency should match today's.

## Step 2 results + nondeterminism investigation (2026-09-18)

Gate run on the 6-GPU host (hybrid 7075 @ 0.5, reference 7074 @ 0.45,
H200 NVL 143.8 GiB, vLLM v0.13.0):

| Check | Result | Bar | Verdict |
|---|---|---|---|
| 2a adapter en→fa | PASS (echo cells match the known adapter profile) | PASS | pass |
| 2b base, all 12 cells | 12/12 PASS | all PASS | pass |
| 2c fidelity | 84% string agreement | ≥80% + inspected diffs + chrF parity | pass (revised bar) |
| 2d latency | en→fa 0.52s → 0.63s (+10–20%); base pair +13% while GPU 1 is shared | ~10–20% | pass |

**2c evidence.** 21/25 exact. The 4 string-diffs, inspected: one
preposition (`از`), one object-marker (`را`) position, one local verb
reorder, one non-reproducible. Quality vs the human gold Persian is at
parity: chrF 0.6235 (`/merged`) vs 0.6219 (`tg-fa`).

**Nondeterminism.** `tg-fa` was not bit-stable run-to-run (22–24/25
self-consistency). Investigation, in order:

1. **Not the LoRA path.** Base-only (no adapter) on the *same* hybrid
   engine also flips on the same samples.
2. **Near-tie argmax shuffles.** At a flip token the top-2 logprob gap is
   ≤ ~0.06 (one observed case: an exact bf16-level tie, both −0.6987).
   The flip re-routes the rest of the sentence but stays
   preposition/word-order level.
3. **Pre-existing in production.** `/merged` — today's deployment, judged
   "100% stable" on the 25 gate samples — flips on **10/100** samples
   when tested at 100. The 25-sample record was luck, not stability.

Conclusion: vLLM 0.13 bf16 serving has a small run-to-run logit jitter;
whether it surfaces as a visible flip depends on the weights' near-ties, so
the *current* production already exhibits it (~10% of this test set).
Hybrid serving introduces no new class of behaviour. If bit-stable greedy
output ever matters, that is a vLLM/GPU-stack question (`--enforce-eager`
is the first thing to test), not a hybrid-serving question.

## Step 3 — Cutover (gateway machine, its `.env`)

```
TG_VLLM_BASE_URL=http://<gpu-host>:7075/v1
TG_VLLM_MODEL=translategemma        # unchanged
TG_VLLM_MODEL_ADAPTER=tg-fa         # NEW — en→fa goes here
TG_SERVED_SYSTEM=base               # was: adapter
TG_ADAPTER_PATH=<adapter dir>       # provenance only
```

`TG_BASE_MODEL_ID`/`TG_TOKENIZER_PATH` keep pointing at the base's
tokenizer files (same family as `/merged`'s). Restart the gateway, then
verify:

```
curl -s localhost:8000/model-info | grep -E 'served_system|adapter_model'   # "base" + "tg-fa"
# en→fa   → "system":"adapter", Persian output (domain path preserved)
# fa→en   → "system":"base", ENGLISH output — the echo is fixed
# en→ru / ru→en → "system":"base"
```

`adapter_model` must be **non-null**. If it is `null`, the adapter env var
was not picked up and the gateway silently serves *everything* from the
base — en→fa still translates (the base can do it), so nothing errors. The
first cutover hit exactly this: the `vllm_adapter_model` field derived the
env name `TG_VLLM_ADAPTER_MODEL` while the env said `TG_VLLM_MODEL_ADAPTER`,
and `extra="ignore"` dropped it without complaint. Fixed by an alias in
`api/config.py` (commit `38a527f`) + an env-level regression test.

**Rollback** (no redeploy anywhere): point `TG_VLLM_BASE_URL` back at 7074,
unset `TG_VLLM_MODEL_ADAPTER`, `TG_SERVED_SYSTEM=adapter`. Unset
`TG_VLLM_MODEL_ADAPTER` is exactly today's single-model behaviour by
construction.

## After the cutover soaks

- Front ends v2.8.0: relax the guard matrix (`_pair_supported` in
  `scripts/translation_core.py`) — fa→en and the other pairs are now
  actually served — and update `docs/OPENWEBUI_INTEGRATION.md` §8 and the
  "model capability limit" note in `AGENTS.md`.
- Optionally stop the `translategemma` (`/merged`) service to reclaim
  GPU 1; keep it around a week as the fidelity reference. Once it is down,
  raise the hybrid's `--gpu-memory-utilization` from 0.5 to **0.85** and
  recreate the service (the 0.5/0.45 split was only for the side-by-side
  gate window — see memory note).
