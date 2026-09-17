#!/usr/bin/env python3
"""Probe a served TranslateGemma checkpoint's direction behaviour.

For every (source, target) cell among --langs the probe:

  1. renders the checkpoint's OWN chat template locally (the template turns
     source_lang_code/target_lang_code into the English translator
     instruction),
  2. tokenizes the rendering through the server's /tokenize endpoint (the
     real tokenizer, so the ids are exactly what the gateway would send),
  3. generates through /v1/completions with greedy decoding and the gateway's
     stop set — the serving path minus the gateway,
  4. judges the output by Unicode script: the output must be in the target
     language's script. Output in the SOURCE script is an ECHO (the
     "always wrong direction" failure mode documented in
     docs/2026-09-17_finetune_direction_forgetting_analysis.md).

vLLM's /v1/chat/completions cannot be used for this: its OpenAI layer strips
the source_lang_code/target_lang_code content-part keys and the template's
schema assertion then 400s.

Usage (against the SSH-forwarded dev vLLM):

    python scripts/probe_direction_matrix.py \
        --vllm-url http://localhost:50003/v1 \
        --model translategemma \
        --tokenizer-dir /path/to/model/dir

--tokenizer-dir must contain chat_template.jinja (the standalone template)
and tokenizer_config.json (for the bos token). Exit code 0 iff every
SUPPORTED cell passes (en -> any active language, <non-en> -> fa, per the
current deployment's verified capability matrix).
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

# Sample texts per source language: two domain sentences each, long enough
# that a short echo cannot look like a coincidence.
SAMPLE_TEXTS = {
    "en": "The hospital's new imaging system reduced diagnosis time by half. The board approved the budget after the audit.",
    "fa": "سیستم تصویربرداری جدید بیمارستان زمان تشخیص را تا نصف کاهش داد. هیئت امنا پس از ممیزی، بودجه را تصویب کرد.",
    "ru": "Новая система визуализации больницы сократила время диагностики вдвое. Совет утвердил бюджет после аудита.",
    "zh": "医院的新成像系统将诊断时间减少了一半。审计后，董事会批准了预算。",
}

# Language code -> the Unicode script its text is written in. These four are
# disjoint, so a script census is an unambiguous language verdict.
LANGUAGE_SCRIPTS = {
    "en": "latin",
    "fa": "arabic",
    "ru": "cyrillic",
    "zh": "cjk",
}

SCRIPT_RANGES = {
    "latin": [(0x0041, 0x007A), (0x00C0, 0x024F)],
    "arabic": [(0x0600, 0x06FF), (0x0750, 0x077F), (0xFB50, 0xFDFF), (0xFE70, 0xFEFF)],
    "cyrillic": [(0x0400, 0x04FF)],
    "cjk": [(0x3400, 0x4DBF), (0x4E00, 0x9FFF)],
}


def script_census(text: str) -> dict:
    """Count the characters of `text` in each known script's codepoint ranges."""
    counts = {script: 0 for script in SCRIPT_RANGES}
    for ch in text:
        code = ord(ch)
        for script, ranges in SCRIPT_RANGES.items():
            if any(lo <= code <= hi for lo, hi in ranges):
                counts[script] += 1
                break
    return counts


def dominant_script(text: str):
    """Return the script with the most counted characters, or None on a tie
    (mixed output) / when no known script appears."""
    counts = script_census(text)
    best = max(counts.values()) if counts else 0
    if best <= 0:
        return None
    winners = [script for script, count in counts.items() if count == best]
    return winners[0] if len(winners) == 1 else None


def judge_cell(source_lang: str, target_lang: str, output: str) -> tuple:
    """Judge one probe cell. Returns (verdict, detail):

    PASS   output is in the target language's script
    ECHO   output is in the SOURCE language's script (the failure mode)
    WRONG  output is in some other known script (detail = that script)
    MIXED  output mixes two or more scripts evenly
    EMPTY  output too short to judge
    """
    stripped = output.strip()
    if len(stripped) < 4:
        return "EMPTY", stripped[:40]
    got = dominant_script(stripped)
    expected = LANGUAGE_SCRIPTS[target_lang]
    source_script = LANGUAGE_SCRIPTS[source_lang]
    if got == expected:
        return "PASS", expected
    if got == source_script:
        return "ECHO", f"output script {got} == source script"
    if got is None:
        return "MIXED", "no dominant script"
    return "WRONG", f"output script {got}, expected {expected}"


def supported_pair(source_lang: str, target_lang: str) -> bool:
    """The deployment's verified capability matrix (see the analysis doc):
    en -> any active language, <non-en> -> fa only."""
    return target_lang == "fa" or source_lang == "en"


def build_template_env(template_text: str, bos_token: str):
    """Jinja2 environment matching the globals the chat template expects:
    `raise_exception` for its schema assertions and `bos_token` (the template
    starts with `{{ bos_token }}`)."""
    from jinja2 import Environment

    def raise_exception(message):
        raise RuntimeError(message)

    env = Environment()
    env.globals["raise_exception"] = raise_exception
    env.globals["bos_token"] = bos_token
    return env


def render_cell(template, source_lang: str, target_lang: str) -> str:
    """Render the template for one user message, exactly as the gateway's
    apply_chat_template call would: a single user turn, generation prompt on."""
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "source_lang_code": source_lang,
                    "target_lang_code": target_lang,
                    "text": SAMPLE_TEXTS[source_lang],
                }
            ],
        }
    ]
    return template.render(messages=messages, add_generation_prompt=True)


def load_bos_token(tokenizer_dir: Path) -> str:
    config_path = tokenizer_dir / "tokenizer_config.json"
    if config_path.is_file():
        with open(config_path, encoding="utf-8") as handle:
            token = json.load(handle).get("bos_token")
        if isinstance(token, str) and token:
            return token
    return "<bos>"


def post_json(url: str, payload: dict, timeout: float) -> dict:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def server_root_url(vllm_url: str) -> str:
    """vLLM serves /tokenize at the server ROOT, while the OpenAI endpoints
    live under {base}/v1; --vllm-url is the OpenAI base (…/v1)."""
    url = vllm_url.rstrip("/")
    if url.endswith("/v1"):
        return url[: -len("/v1")]
    return url


def tokenize_prompt(vllm_url: str, model: str, prompt: str, timeout: float) -> list:
    result = post_json(
        server_root_url(vllm_url) + "/tokenize",
        {"model": model, "prompt": prompt},
        timeout,
    )
    tokens = result.get("tokens")
    if not isinstance(tokens, list):
        raise RuntimeError(f"Unexpected /tokenize response: {str(result)[:200]}")
    return tokens


def generate(vllm_url: str, model: str, token_ids: list, max_tokens: int, stop_ids: list, timeout: float) -> str:
    result = post_json(
        vllm_url.rstrip("/") + "/completions",
        {
            "model": model,
            "prompt": [token_ids],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "top_p": 1.0,
            "stop_token_ids": stop_ids,
        },
        timeout,
    )
    return result["choices"][0]["text"]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Probe a served TranslateGemma checkpoint's source->target direction behaviour.",
    )
    parser.add_argument("--vllm-url", default="http://localhost:8000/v1", help="vLLM OpenAI base URL.")
    parser.add_argument("--model", default="translategemma", help="Served model name.")
    parser.add_argument(
        "--tokenizer-dir",
        required=True,
        help="Model directory holding chat_template.jinja and tokenizer_config.json.",
    )
    parser.add_argument("--langs", default="en,fa,ru,zh", help="Comma-separated language codes to probe.")
    parser.add_argument("--max-tokens", type=int, default=120)
    parser.add_argument("--stop-ids", default="1,106", help="Comma-separated stop token ids (gateway default 1,106).")
    parser.add_argument("--timeout", type=float, default=300.0)
    args = parser.parse_args()
    args.lang_list = [lang.strip() for lang in args.langs.split(",") if lang.strip()]
    for lang in args.lang_list:
        if lang not in LANGUAGE_SCRIPTS:
            parser.error(f"Unsupported language {lang!r}; known: {sorted(LANGUAGE_SCRIPTS)}")
        if lang not in SAMPLE_TEXTS:
            parser.error(f"No sample text for {lang!r}")
    args.stop_ids = [int(token) for token in args.stop_ids.split(",") if token.strip()]
    return args


def main():
    args = parse_args()

    tokenizer_dir = Path(args.tokenizer_dir).expanduser().resolve()
    template_path = tokenizer_dir / "chat_template.jinja"
    if not template_path.is_file():
        sys.exit(f"No {template_path} — the checkpoint's chat template is a standalone jinja file.")

    template_text = template_path.read_text(encoding="utf-8")
    env = build_template_env(template_text, load_bos_token(tokenizer_dir))
    template = env.from_string(template_text)

    print(f"Probing {args.model} at {args.vllm_url} (langs: {', '.join(args.lang_list)})\n")
    header = f"{'cell':<10} {'supported':<11} {'verdict':<8} detail"
    print(header)
    print("-" * 100)

    supported_failures = 0
    for source_lang in args.lang_list:
        for target_lang in args.lang_list:
            if source_lang == target_lang:
                continue
            supported = supported_pair(source_lang, target_lang)
            verdict, detail = "ERROR", "no output"
            try:
                rendered = render_cell(template, source_lang, target_lang)
                token_ids = tokenize_prompt(args.vllm_url, args.model, rendered, args.timeout)
                output = generate(
                    args.vllm_url, args.model, token_ids, args.max_tokens, args.stop_ids, args.timeout
                )
                verdict, detail = judge_cell(source_lang, target_lang, output)
            except Exception as exc:  # noqa: BLE001 - report and continue the matrix
                verdict, detail = "ERROR", f"{type(exc).__name__}: {str(exc)[:120]}"
            if supported and verdict != "PASS":
                supported_failures += 1
            snippet = f" | out: {output.strip()[:60]!r}" if verdict in ("PASS", "ECHO", "WRONG", "MIXED") else ""
            print(f"{source_lang}->{target_lang:<5} {str(supported):<11} {verdict:<8} {detail}{snippet}")

    print()
    if supported_failures:
        print(f"FAIL: {supported_failures} supported cell(s) did not produce the target language.")
        sys.exit(1)
    print("PASS: all supported cells produced the target language.")


if __name__ == "__main__":
    main()
