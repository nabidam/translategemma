#!/usr/bin/env python3
"""Compare two served TranslateGemma checkpoints on greedy en→fa output.

The hybrid pre-cutover gate (docs/2026-09-17_finetune_direction_forgetting_analysis.md,
Option C, check 2) asks: does the SFT adapter, served unmerged as a LoRA module
on the stock base, produce the same en→fa translations as the merged checkpoint
it came from? The merge folds in `scaling * B@A`; vLLM's LoRA path applies the
same math per request. They should agree on greedy output up to bf16 tie-breaks;
this script measures that agreement instead of assuming it.

For each sample:

  1. renders the user message the way the gateway renders the adapter side —
     after the SFT training prompt (prompting.render_training_prompt), NOT
     add_generation_prompt=True, so both endpoints answer the identical prefix
     and the only variable is the weights;
  2. tokenizes the rendering through each server's /tokenize endpoint (the real
     server tokenizer, as the gateway's ids would be);
  3. generates greedily through /v1/completions with the gateway's stop set;
  4. compares the two outputs exactly and after whitespace normalisation
     (Persian word-joining characters are not whitespace and survive it).

The reference (A) is the deployment being replaced (today's merged
checkpoint); the candidate (B) is the LoRA module on the new base. Both must
use the same tokenizer directory for the local rendering.

Usage (against the SSH-forwarded dev vLLM as reference):

    python scripts/check_adapter_fidelity.py \
        --ref-url http://localhost:50003/v1 --ref-model translategemma \
        --cand-url http://localhost:8001/v1 --cand-model tg-fa \
        --tokenizer-dir /path/to/base-12b-it-dir

Needs transformers (tokenizer only, no torch load — the vLLM image and the
test venv both have it). Exit code 0 iff the normalised agreement is at least
--min-agreement.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
for path in (str(PROJECT_ROOT), str(SCRIPTS_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

from prompting import render_training_prompt  # noqa: E402

# The serving-path HTTP helpers are the probe's: same /tokenize + /v1/completions
# calls, same stop set, so a fidelity difference cannot come from the transport.
from probe_direction_matrix import generate, tokenize_prompt  # noqa: E402

# (source key, target key) pairs the sample loader accepts, in priority order.
JSONL_KEY_PAIRS = (
    ("en", "fa"),
    ("english", "farsi"),
    ("source_text", "target_text"),
)
CSV_COLUMNS = ("en", "fa")
DEFAULT_SAMPLES = PROJECT_ROOT / "data" / "testsets" / "flores200_devtest_en_fa.csv"


def load_samples(path: Path, limit: int, offset: int = 0) -> list[str]:
    """Source-language texts from a jsonl (en/fa-ish keys) or csv (en,fa).

    Only the source side is returned: both endpoints translate the same en
    text to fa, so the target column is not needed.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"No sample file: {path}")
    texts: list[str] = []
    if path.suffix == ".csv":
        with open(path, newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None or CSV_COLUMNS[0] not in reader.fieldnames:
                raise ValueError(
                    f"{path} is not a csv with an {CSV_COLUMNS[0]!r} column: {reader.fieldnames}"
                )
            for row in reader:
                text = (row.get(CSV_COLUMNS[0]) or "").strip()
                if text:
                    texts.append(text)
    else:
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                for source_key, target_key in JSONL_KEY_PAIRS:
                    if source_key in row and target_key in row:
                        text = str(row[source_key]).strip()
                        if text:
                            texts.append(text)
                        break
    if offset >= len(texts):
        raise ValueError(f"--offset {offset} is beyond the {len(texts)} samples in {path}")
    return texts[offset : offset + limit]


def normalize(text: str) -> str:
    """Collapse whitespace runs to single spaces; keeps non-space joiners
    (e.g. Persian ZWNJ) intact."""
    return " ".join(text.split())


def compare(reference: str, candidate: str) -> tuple[bool, bool]:
    """(exact match, whitespace-normalised match)."""
    return reference == candidate, normalize(reference) == normalize(candidate)


def render_en_fa_prompt(processor, text: str) -> str:
    """The gateway's adapter-side rendering of one en→fa segment: the SFT
    training prompt, single user turn (api/translator.py _encode,
    adapter_use_training_rendering=True)."""
    user_message = {
        "role": "user",
        "content": [
            {
                "type": "text",
                "source_lang_code": "en",
                "target_lang_code": "fa",
                "text": text,
            }
        ],
    }
    return render_training_prompt(processor, user_message)


def load_processor(tokenizer_dir: Path):
    """Processor if the directory has one, bare tokenizer if not — the same
    fallback as api/translator.py load_processor. No weights are loaded."""
    from transformers import AutoProcessor, AutoTokenizer

    try:
        return AutoProcessor.from_pretrained(str(tokenizer_dir), use_fast=True, fix_mistral_regex=False)
    except Exception:
        return AutoTokenizer.from_pretrained(str(tokenizer_dir), use_fast=True)


def probe_endpoint(vllm_url: str, model: str, prompt: str, max_tokens: int, stop_ids: list[int], timeout: float) -> str:
    token_ids = tokenize_prompt(vllm_url, model, prompt, timeout)
    return generate(vllm_url, model, token_ids, max_tokens, stop_ids, timeout)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Measure greedy en→fa agreement between two served TranslateGemma checkpoints.",
    )
    parser.add_argument("--ref-url", required=True, help="Reference vLLM OpenAI base URL (…/v1), e.g. the current merged deployment.")
    parser.add_argument("--ref-model", required=True, help="Reference served model name.")
    parser.add_argument("--cand-url", required=True, help="Candidate vLLM OpenAI base URL (…/v1), e.g. the hybrid base server.")
    parser.add_argument("--cand-model", required=True, help="Candidate served model name (the LoRA module name).")
    parser.add_argument(
        "--tokenizer-dir",
        required=True,
        help="Model directory holding tokenizer + chat template (standalone chat_template.jinja).",
    )
    parser.add_argument(
        "--samples",
        default=str(DEFAULT_SAMPLES),
        help=f"en→fa sample file, csv (en,fa) or jsonl. Default: {DEFAULT_SAMPLES}",
    )
    parser.add_argument("--offset", type=int, default=0, help="Skip this many samples.")
    parser.add_argument("--max-samples", type=int, default=25, help="Cap on samples (default 25).")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--stop-ids", default="1,106", help="Comma-separated stop token ids (gateway default 1,106).")
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument(
        "--min-agreement",
        type=float,
        default=0.80,
        help=(
            "Exit 0 iff the normalised agreement is at least this (default 0.80). "
            "Bar lowered from 0.90 on 2026-09-18: vLLM 0.13 bf16 engines are not "
            "bit-stable run-to-run — self-consistency measured 90/100 on the "
            "merged reference and ~88-96% on the candidate, so cross-engine "
            "string agreement cannot reliably clear 0.90. Flips are near-tie "
            "argmax shuffles (top-2 logprob gap <= ~0.06) and are "
            "quality-neutral; inspect the diff samples before accepting."
        ),
    )
    args = parser.parse_args()
    args.stop_ids = [int(token) for token in args.stop_ids.split(",") if token.strip()]
    return args


def main():
    args = parse_args()

    tokenizer_dir = Path(args.tokenizer_dir).expanduser().resolve()
    template_path = tokenizer_dir / "chat_template.jinja"
    if not template_path.is_file():
        sys.exit(f"No {template_path} — the checkpoint's chat template is a standalone jinja file.")
    processor = load_processor(tokenizer_dir)

    texts = load_samples(Path(args.samples), args.max_samples, args.offset)
    print(
        f"Fidelity check: {args.ref_model} @ {args.ref_url}  (reference)  vs  "
        f"{args.cand_model} @ {args.cand_url}  (candidate)\n"
        f"{len(texts)} en→fa samples from {args.samples} (offset {args.offset})\n"
    )
    header = f"{'#':<4} {'exact':<7} {'norm':<6} reference / candidate"
    print(header)
    print("-" * 100)

    exact = 0
    normalised = 0
    errors = 0
    for i, text in enumerate(texts, start=1):
        prompt = render_en_fa_prompt(processor, text)
        try:
            reference = probe_endpoint(args.ref_url, args.ref_model, prompt, args.max_tokens, args.stop_ids, args.timeout).strip()
            candidate = probe_endpoint(args.cand_url, args.cand_model, prompt, args.max_tokens, args.stop_ids, args.timeout).strip()
        except Exception as exc:  # noqa: BLE001 - report and continue the sample set
            errors += 1
            print(f"{i:<4} {'ERROR':<7} {'ERROR':<6} {type(exc).__name__}: {str(exc)[:100]}")
            continue
        exact_match, norm_match = compare(reference, candidate)
        exact += exact_match
        normalised += norm_match
        mark = "ok" if norm_match else "DIFF"
        print(f"{i:<4} {str(exact_match):<7} {mark:<6} ref={reference[:80]!r} cand={candidate[:80]!r}")

    usable = len(texts) - errors
    agreement = normalised / usable if usable else 0.0
    print()
    print(f"exact {exact}/{usable}, normalised {normalised}/{usable} (agreement {agreement:.0%}, errors {errors})")
    if usable < len(texts):
        print("WARN: some samples errored; the agreement is over the remaining ones.")
    if usable and agreement >= args.min_agreement:
        print(f"PASS: normalised agreement {agreement:.0%} >= {args.min_agreement:.0%}.")
    else:
        print(f"FAIL: normalised agreement {agreement:.0%} < {args.min_agreement:.0%}.")
        sys.exit(1)


if __name__ == "__main__":
    main()
