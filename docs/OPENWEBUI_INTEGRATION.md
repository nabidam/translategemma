# TranslateGemma 12B OpenWebUI (v0.11.3) Integration Guide

This guide details how to integrate the fine-tuned **TranslateGemma-12B** model (served with vLLM on an offline host, hybrid: stock base + SFT adapter as a LoRA module) into **OpenWebUI v0.11.3**, with complete support for:
1. **Official multimodal template compliance** and stop-token preservation (`[1, 106]`).
2. **Context resolution** (e.g., *"translate this"*, *"translate the above message"*).
3. **Document & file translation** (handling full file uploads with structure-preserving chunked batching).
4. **Smart language direction**: the source is auto-detected from the text and the target defaults to Persian (the product default — every active language pair is supported in both directions, since hybrid serving routes en→fa to the finetuned adapter and every other direction to the stock base). Persian input (nothing to translate) or a missing/ambiguous direction is answered with a **guide in the user's language** instead of guessing. The user can name the target or the full pair in English or Persian ("to English", "به فارسی", "English to Russian", `/translate en fa …`).

> **Verified against the OpenWebUI v0.11.3 source.** The tool in section 2 is
> version 2.6.1 and is the canonical copy kept in `scripts/openwebui_tool.py`
> (tests: `tests/test_openwebui_tool.py`). It is written for how v0.11.3
> *actually* delivers file content to tools (see section 5), which differs from
> older OpenWebUI versions:
> - With tools enabled, the user message `content` is a **list of content
>   parts**, not a string.
> - Uploaded files reach the message as `<attached_files><file id="..."/></attached_files>`
>   metadata tags; **full-context** uploads additionally carry the whole
>   document inside a RAG `<context><source ...>BODY</source></context>` block.
> - At tool-call time the last message is the assistant `tool_call`, not the
>   user message.
> - The built-in `view_file` helper caps reads at 10,000 chars by default —
>   the tool therefore reads file content itself, bypassing that cap.

---

## 1. Architecture Overview

TranslateGemma requires three mandatory inputs for any translation:
1. **`text`**: The input segment or document to translate.
2. **`source_lang`**: Source language ISO code (e.g., `en`, `fa`, `de`, `fr`, `ru`).
3. **`target_lang`**: Target language ISO code (e.g., `fa`, `en`, `de`, `fr`, `ru`).

Standard OpenWebUI chat endpoints pass only a flat string (`{"role": "user", "content": "..."}`). Connecting directly to raw vLLM fails for three reasons:
- **Official Schema Invariant**: TranslateGemma expects a multimodal-style content list:
  ```json
  [{"type": "text", "source_lang_code": "en", "target_lang_code": "fa", "text": "..."}]
  ```
- **SFT Jinja Prefix Indentation**: As documented in `docs/2026-08-10_adapter_degeneration_analysis.md`, the fine-tuned adapter requires Jinja indentation (`<start_of_turn>model\n\n        `). Calling `add_generation_prompt=True` drops this prefix and causes degenerative repetition.
- **Turn-Ending Stop Tokens**: `config.json` sets `eos_token_id: 1` (`<eos>`), but SFT teaches the model to end turns with `<end_of_turn>` (`106`). If `stop_token_ids: [1, 106]` is not explicitly supplied, generation loops indefinitely.

```
┌─────────────────────────────────────────────────────────────────────────┐
│                           OpenWebUI v0.11.3                             │
│                                                                         │
│  User pastes text, uploads a doc, or says "to English" / "به فارسی"     │
│                                                                         │
│  ┌───────────────────────────────────────────────────────────────────┐  │
│  │ OpenWebUI Tool: translategemma_tool (Workspace > Tools, v2.8.0)   │  │
│  │ - Self-resolves the text: RAG <context> block of the current      │  │
│  │   message, __files__ full content (in-process, no 10k cap),       │  │
│  │   <attached_files> ids, or conversation history — the base model  │  │
│  │   never has to copy document text into the tool argument          │  │
│  │ - Disambiguates multi-source chats: current message wins; a       │  │
│  │   previous translation is never re-selected as a source           │  │
│  │ - Images+tables kept (tokens, restored); HTML stripped            │  │
│  │ - Every result attaches to the chat as a file (downloadable)      │  │
│  │ - Structure-preserving split: split_sentences=True (>250 chars)   │  │
│  │ - Auto direction: source auto-detected; target defaults to fa     │  │
│  │ - Persian input / ambiguous target -> localized guide, no call    │  │
│  └─────────────────────────────────┬─────────────────────────────────┘  │
└────────────────────────────────────┼────────────────────────────────────┘
                                     │ HTTP POST (Internal Docker Network)
                                     ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ translategemma-api Gateway (:8000/translate)                            │
│ - Validates inputs (source_lang, target_lang, text)                     │
│ - Structure-preserving chunking: blocks -> lines -> sentences           │
│ - Renders official SFT Jinja template via prompting.py                  │
│ - Resolves stop token IDs: [1, 106] (<end_of_turn>)                     │
│ - Sets greedy decoding: temperature=0.0, top_p=1.0, top_k=-1            │
│ - Encodes to token IDs and batches requests to vLLM /v1/completions     │
└────────────────────────────────────┬────────────────────────────────────┘
                                     │ Batched Token IDs + stop_token_ids
                                     ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ translategemma-vllm (:8000)                                             │
│ - vLLM engine serving merged translategemma-27b weights                 │
│ - Decodes tokens using continuous batching & PagedAttention             │
└─────────────────────────────────────────────────────────────────────────┘
```

*Optional deterministic mode: a **Pipe** pseudo-model (`Workspace > Functions`,
section 2b) runs the same flow with **no base model at all** — the translation
IS the assistant reply, so nothing is ever relayed or re-emitted.*

---

## 2. OpenWebUI Tool Implementation (`Workspace > Tools`)

In OpenWebUI v0.11.3, custom extensibility uses **Tools** (`class Tools:`).

This v2.8.0 tool implementation includes:
- **Self-served content resolution**: The tool reads `__messages__` and `__files__` itself and finds the text to translate. The base model only says *"translate"* — it does **not** retype document content into the tool argument. This removes the two failure modes of v1:
  - *Long documents got shortened*: the model could not reproduce 10k+ chars verbatim in a tool argument (and the built-in `view_file` caps at 10,000 chars by default). The tool now sends the complete text to the gateway.
  - *Mixed-up sources*: with two or more sources in one chat, v1's "last non-empty message" fallback could grab the previous translation or an old source. v2 resolves in a deterministic order (below) and never selects a prior `translate` result as a source.
- **v0.11.3 message-format aware**: handles list-of-parts message content, `<attached_files>`/`<file id=...>` tags, RAG `<context>`/`<source>` blocks, and the fact that the last message at call time is the assistant `tool_call`.
- **OCR artifact stripping (v2.2)**: before the gateway call, the resolved text is cleaned of non-translatable payloads — base64 image data-URIs, markdown images (alt text kept), HTML comments and tags (inner text kept). OCR-generated markdown embeds image data inline; "translating" it produced garbage and inflated the token count until the relay back through the base model overflowed its context window. A document that is images/binary only now returns an explicit "no translatable text" error.
- **A downloadable file for every translation (v2.2 attachment, storage in v2.3, always-on in v2.4)**: every successful translation is attached to the chat as a file via OpenWebUI's own `chat:message:files` mechanism (persisted to the message via `Chats.add_message_files_by_id_and_message_id`) and stored as a **real OpenWebUI file** (`Storage.upload_file` + `Files.insert_new_file`, no RAG processing), so the chat chip previews the markdown and its name is a working link to `/files/{id}/content` — i.e. the file can actually be **downloaded**; the file also appears in Workspace → Files. For translations longer than the `RELAY_MAX_CHARS` valve (default 8000 chars) the file is the *only* delivery path: the base model receives a one-line acknowledgement instruction instead of the document-sized text (it never reads or re-emits it). For shorter results the file is attached **alongside** the normal reply, which the model still relays verbatim (`ALWAYS_ATTACH_FILE` valve, default on, restores the attach-only-when-large behaviour when off). Without storage access the attachment degrades to a content-only (preview-only) entry.
- **Structure-preserving chunking**: For inputs exceeding 250 characters or containing newlines, it automatically sets `split_sentences: True`. The gateway splits the document into **blocks** (paragraphs, headings, list/table lines) and keeps the original separators as data: a block that fits the token budget translates as a whole unit (also the best unit for MT quality), an over-budget block descends to lines (structural blocks) or `pysbd` sentences with their original gaps (prose), and a unit still over budget is hard-sliced at token boundaries. Code fences (```/~~~) and `$$` math blocks pass through **verbatim** — they never reach the model. Rejoining is exact (`translated unit + original separator`), so the output keeps the input's markdown structure instead of collapsing to one line.
- **Smart language direction (v2.7.0)**: the source language is **auto-detected from the text by Unicode script** (Latin→`en`, Arabic→`fa`, Cyrillic→`ru`, CJK→`zh` — a character census where the dominant script wins, so a Persian document full of English technical terms is still Persian). Target resolution, in order: explicit argument > `/translate` command > **direction words in the user's message** (English or Persian: "to English", "into Persian", "به فارسی", "from English", "از فارسی", "English to Russian", "از انگلیسی به فارسی", `en->fa`) > the user's personal valves > **Persian** (the supported default for every source) > the `DEFAULT_TARGET_LANG` valve (only consulted when Persian is not active) > a **guide**. The deployed SFT-merged model obeys the target instruction **only from an English source**; from any other source it produces Persian only (any other target makes it echo the source language — verified 2026-09-17 against the live checkpoint). So the supported matrix is **en → any active language, ru/zh → fa only, fa → nothing to translate**, and a pair outside it (e.g. Persian→English, Russian→Chinese) gets an **unsupported-pair guide** instead of a silently wrong translation. All guides are localized (Persian message → Persian guide) and returned instead of guessing: Persian input (nothing to translate), an unsupported pair, undetectable source, source==target, or a language outside the `ACTIVE_LANGUAGES` valve (default `en,fa,ru,zh`) each get a short guide with the exact phrasings that work — including the bare follow-up: after a guide, the user answers with just "to Persian" / "به فارسی" and the tool re-resolves the same text from the file/history (a stateless two-step, no re-paste). A document body containing "to English" is never hijacked: only short instruction lines (or the whole message when it is short) are parsed for direction. Valve values saved before the auto-direction upgrade keep the old default pair (`en`, `fa`) — that exact pair, in the personal or the system valves, is read as "auto" so it can no longer pin every message to English→Persian; a valve saved with a language *name* ("Persian") is mapped to its code. If a direction still looks forced, open the chat's valve button and clear the personal source/target fields (blank = auto).
- **Every active language pair (v2.8.0)**: hybrid serving (2026-09-18) routes en→fa to the SFT adapter and every other direction to the stock 12B base, which translates all active languages both ways — so the v2.7.0 capability matrix above is retired: every active `src≠tgt` pair now translates (Persian→English is a real translation now, no unsupported-pair guide), and the target default of Persian is a product default, not a model constraint. The v2.7.0 behaviour stands as the pre-2.8 description.
- **Structural preservation (v2.8.0)**: embedded images — markdown `![alt](url)` (any source, including base64 data URIs) and HTML `<img>` tags — and tables — markdown `|`-row blocks (separator row required, code fences excluded) and HTML `<table>` blocks — are swapped for short placeholder tokens (`[[IMG:n]]` / `[[TBL:n]]`) before the gateway call, and the original text is restored into the translated document at the same positions, so the translated markdown keeps its exact image references (e.g. OpenWebUI OCR output whose images are hosted URLs) and its tables stay tables (measured 2026-09-18: the MT model flattens a 5-column markdown table into ONE run-on line and mangles `10^(20)` to `10 20` — so tables come back verbatim, cell text in the source language, conventional for scientific tables; the table's caption paragraph still translates normally). Optionally, cell content is translated instead: the `TRANSLATE_TABLE_CELLS` valve (default off, tool and pipe) sends each table to the gateway once, its rows joined by blank lines so the gateway translates each row as its own segment and rejoins them exactly, then rebuilds the table locally — a row whose structure the model mangles (pipe count changed) and any failed call keep their original rows/whole table verbatim. A base64 payload still never reaches the MT model (the v2.2 token-count protection), but it is no longer discarded. Restoration is two-pass: the exact token first, then a number-anchored loose pass — the model sometimes localizes a token's inside while keeping the double brackets and the number (measured on the live gateway 2026-09-18, en→fa long document: `[[IMG:1]]` came back as `[[ تصویر : 1 ]]`), so the unit is recovered by its number (easternized digits normalized). A token the model drops entirely is lost, not misplaced. Pre-2.8, images were stripped and only their (translated) alt text remained.
- **User & Global Valves**: `ACTIVE_LANGUAGES` (comma-separated active set), `DEFAULT_SOURCE_LANG` (blank = auto-detect; set to force), `DEFAULT_TARGET_LANG` (blank = Persian default; only consulted when Persian is not active — it then applies to every source, since all pairs are supported), `TRANSLATE_TABLE_CELLS` (default off — translate table cell content row-wise instead of restoring tables verbatim; see Structural preservation), plus per-user `source_lang`/`target_lang`. The pre-2.6 saved default pair (`en`, `fa`) is read as "auto" so existing deployments upgrade without forcing an English source on Persian text.
- **Shared deterministic core (v2.5.0)**: resolution, sanitization, direction, the gateway call, and file delivery live in one canonical core (`scripts/translation_core.py`) shared with the section-2b pipe. Both deployables are **generated** by `scripts/build_deployables.py` (which also re-splices these doc blocks to stay byte-identical) — edit the core or a `*.front` file, never the generated `.py`.

**Resolution order** (first match wins):
1. `text` argument, when it is real content (not a reference like `"this"`). If the model instead dumps the whole current message, the `<context>` block inside it is mined.
2. The `<context>` block of the **current** user message (full-context uploads — PDF, markdown, all file types).
3. Content of files attached to the **current** message (`__files__`): embedded `file.data.content` first, then the file record's `data.content` read in-process (full text, no 10k viewer cap).
4. `<file id="..."/>` ids referenced in the current message, fetched in-process.
5. The current message's own text, minus the reference/instruction line (covers *"translate this: …"* and the `/translate` modal).
6. The most recent earlier `<context>` block in the conversation.
7. The last substantive message in history (user **or** assistant — so *"OCR extract → translate this"* works), skipping tool results and messages that merely relay a previous `translate` result.

Navigate in OpenWebUI to **Workspace → Tools → Add Tool (`+`)**, name it `translategemma_tool`, and paste (identical to `scripts/openwebui_tool.py`):

```python
"""
title: TranslateGemma Translation Tool (Context & File Aware)
author: TranslateGemma Team
description: High-accuracy translation using finetuned TranslateGemma 12B. Self-resolves the text to translate from uploaded documents, conversation context, and inline text — no manual copy/paste by the model. Never falls back to the system prompt. Strips non-translatable artifacts (base64 image blobs, HTML) before translating. Every successful translation is attached to the chat as a downloadable file (stored in OpenWebUI file storage); large translations are delivered as that file alone, with a short acknowledgement instead of making the base model re-emit them. Languages: the source is auto-detected and the target defaults to Persian; every active language pair is supported in both directions (English→Persian runs on the finetuned adapter, every other direction on the stock base); the user can name the target or the pair in English or Persian ("to English", "به فارسی", "English to Russian"); when the direction is missing, ambiguous, or the language is not active the tool returns a guide for the user to relay verbatim.
version: 2.8.0
license: MIT
requirements: requests, pydantic
"""
"""Shared core for the OpenWebUI translation front ends.

This module holds everything the OpenWebUI *tool* and the *pipe* have in
common: deterministic source resolution (files, context blocks, message
text, history — never the system prompt), OCR artifact sanitization, the
gateway/vLLM call, and the downloadable-file delivery (OpenWebUI file
storage + chat attachment). It is the canonical implementation; the two
deployables are single self-contained files (OpenWebUI execs them as
standalone modules, so they cannot import this file) and are generated by
scripts/build_deployables.py, which inlines this source into each front end.

Imports `requests` at module level (a declared requirement of both
deployables) and only touches `open_webui.*` lazily inside functions, so it
also runs in a plain test environment.
"""

import asyncio
import base64
import os
import re

import requests

__all__ = [
    "TEXT_LIKE_EXT",
    "TranslationClient",
    "DEFAULT_ACTIVE_LANGUAGES",
    "attached_file_ids",
    "context_blocks",
    "current_remainder",
    "detect_language",
    "directive_from_message",
    "file_text",
    "file_text_by_id",
    "guide_text",
    "is_pure_directive",
    "is_referential",
    "last_user_message",
    "message_lang",
    "msg_text",
    "parse_active_languages",
    "parse_command",
    "parse_direction",
    "resolve_direction",
    "resolve_source",
    "restore_protected",
    "sanitize_document",
    "store_translation_file",
    "strip_protected_tokens",
    "translate_table_cells",
    "strip_wrappers",
    "translation_relay_indices",
    "upload_translation_file",
]

TEXT_LIKE_EXT = (
    ".md", ".markdown", ".txt", ".text", ".csv", ".tsv", ".json", ".html",
    ".htm", ".xml", ".rst", ".yaml", ".yml", ".ini", ".log",
)
_MAX_RAW_READ_BYTES = 20 * 1024 * 1024

# Structural protection. Images and tables embedded in a document (OCR
# markdown from pymupdf4llm/docling, HTML <img> and <table>) must survive
# the translation in place: the model would mangle an image tag (translate
# the alt text) or flatten a table into a run-on line (measured 2026-09-18
# on the live gateway: a 5-column markdown table came back as ONE line,
# "10^(20)" mangled to "10 20"). Each unit is swapped for a short
# placeholder token the translator passes through, and the original text is
# restored into the translated document afterwards (restore_protected).
# Tables come back verbatim — cell text stays in the source language, which
# is conventional for scientific tables. A base64 data-URI payload in an
# image therefore never reaches the model (sent raw it is "translated" into
# garbage and blows the token count up until the relay overflows the base
# model's context) — but it is no longer discarded either: it comes back in
# the output.
_MD_IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_HTML_IMG_RE = re.compile(r"<img\b[^>]*>", re.IGNORECASE)
# Markdown table: a run of >=2 lines that all start with | and whose first
# two lines contain the |---| separator row. Runs inside code fences are
# code, not tables. HTML <table> blocks are protected whole (the tag
# stripping below would otherwise keep the cell text and lose the layout).
_HTML_TABLE_RE = re.compile(r"<table\b.*?</table>", re.IGNORECASE | re.DOTALL)
_TABLE_ROW_RE = re.compile(r"^\s*\|.*\|\s*$")
_TABLE_SEP_RE = re.compile(r"^\s*\|(?:\s*:?-+:?\s*\|)+\s*$")
_TABLE_FENCE_RE = re.compile(r"^\s*(```|~~~)")
# Non-translatable payloads that are NOT protected units: raw base64 blobs
# outside an image tag, HTML comments, and the other HTML tags (their inner
# text is translatable). The payload class is single-line on purpose:
# base64 and text share an alphabet, so allowing whitespace here makes a
# raw blob swallow the following line of ordinary text. (A data URI wrapped
# across lines inside a markdown image tag is protected by _MD_IMAGE_RE
# before this regex ever runs.)
_DATA_URI_RE = re.compile(r"data:[A-Za-z0-9/+.=-]+;base64,[A-Za-z0-9+/=]+")
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_HTML_TAG_RE = re.compile(r"</?[A-Za-z][^>]*>")
_BLANK_RUN_RE = re.compile(r"\n{3,}")
# Collapse the space runs left where tags/blobs were stripped, without
# touching line-start indentation (code blocks).
_SPACE_RUN_RE = re.compile(r"(?<=\S)[ \t]{2,}(?=\S)")

_REFERENTIAL = {
    "",
    "this",
    "that",
    "it",
    "these",
    "those",
    "above",
    "the above",
    "the above message",
    "the above text",
    "the text",
    "this text",
    "that text",
    "previous",
    "previous message",
    "this file",
    "that file",
    "the file",
    "attached file",
    "the document",
    "this document",
    "translate",
    "translate this",
    "translate that",
    "translate it",
    "translate the above",
    "translate the above message",
    "translate the above text",
    "translate the text",
    "translate this text",
    "translate previous",
    "translate previous message",
    "translate this file",
    "translate that file",
    "translate the file",
    "translate file",
    "translate the document",
    "translate this document",
    "ترجمه",
    "ترجمه کن",
    "این را ترجمه کن",
    "متن بالا را ترجمه کن",
    "بالا را ترجمه کن",
    "این متن را ترجمه کن",
    "این فایل را ترجمه کن",
    "فایل را ترجمه کن",
    "متن را ترجمه کن",
    "متن بالا",
}

_REFERENCE_PREFIXES = (
    "translate this",
    "translate that",
    "translate the above",
    "translate the text",
    "translate file",
    "translate the file",
    "translate the document",
    "translate previous",
    "translate attached",
)

_INSTRUCTION_LINE_RE = re.compile(
    r"^(please\s+)?(translate|convert|translate the following|traduis|übersetze|ترجمه)",
    re.IGNORECASE,
)


# ------------------------------------------------------------ message utils


def msg_text(message: dict) -> str:
    """Message content as text, for both plain strings and content-part lists."""
    content = message.get("content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            str(part.get("text") or "")
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        ]
        return "\n".join(parts)
    return ""


def last_user_message(messages) -> tuple:
    """(index, text) of the most recent user message, or (-1, '')."""
    if not messages:
        return -1, ""
    for i in range(len(messages) - 1, -1, -1):
        msg = messages[i]
        if isinstance(msg, dict) and msg.get("role") == "user":
            return i, msg_text(msg)
    return -1, ""


def context_blocks(text: str) -> list:
    """All OpenWebUI RAG context blocks in `text`, inner <source> tags stripped."""
    blocks = []
    for m in re.finditer(r"<context>(.*?)</context>", text or "", re.DOTALL):
        inner = re.sub(r"</?source[^>]*>", "", m.group(1))
        inner = inner.strip()
        if inner:
            blocks.append(inner)
    return blocks


def strip_wrappers(text: str) -> str:
    """Remove file-tag wrappers an LLM may have copied verbatim into `text`."""
    text = re.sub(r"<attached_files>.*?</attached_files>", "", text or "", flags=re.DOTALL)
    text = re.sub(r"<knowledge>.*?</knowledge>", "", text, flags=re.DOTALL)
    return text.strip()


def attached_file_ids(text: str) -> list:
    ids = []
    for m in re.finditer(r"<file\b[^>]*?/?>", text or ""):
        idm = re.search(r'id="([^"]+)"', m.group(0))
        if idm:
            ids.append(idm.group(1))
    return ids


def is_referential(text: str) -> bool:
    clean = (text or "").strip().lower()
    if clean in _REFERENTIAL:
        return True
    # Prefix matches count only for short phrases: an explicitly passed
    # long argument is content, even one starting with "translate this".
    return any(clean.startswith(prefix) for prefix in _REFERENCE_PREFIXES) and len(clean) < 30


def _code_token(token: str):
    """Map a command token to a language code: known codes and names map to
    their code, region-form codes ('pt-br') pass through as-is (the active
    set rejects them with a guide later), content words map to None."""
    t = (token or "").lower()
    if not t:
        return None
    if t in _NAME_TO_CODE:
        return _NAME_TO_CODE[t]
    if re.fullmatch(r"[a-z]{2,3}-[a-z0-9]{1,8}", t):
        return t
    return None


def _is_bare_code(token: str) -> bool:
    """True for short ISO-style codes ('fa', 'pt-br') — never for full names
    or content words. Only such codes may stand bare as the one-slot command
    form ('/translate fa <text>'), so 'chinese food recipes' is never
    swallowed as a target; names may still appear in the pair form."""
    t = (token or "").lower()
    if re.fullmatch(r"[a-z]{2,3}(?:-[a-z0-9]{1,8})?", t) is None:
        return False
    return _code_token(token) is not None


def parse_command(text: str) -> tuple:
    """Split a /translate command into (body, source_lang, target_lang).

    Forms:
      /translate <src->|src:|src tgt> <body>   explicit pair (codes or names)
      /translate <code> <body>                 one ISO code = the target only
      /translate <body>                        languages resolved automatically
    Only known languages count as language slots, so content that merely
    starts with a word like "chinese" is never mistaken for a pair.
    """
    clean = (text or "").strip()
    if not clean.lower().startswith("/translate"):
        return clean, None, None
    rest = clean[len("/translate"):].strip()
    if not rest:
        return "", None, None
    m = re.match(
        r"^(?P<src>[A-Za-z]{2,8}(?:-[A-Za-z0-9]+)?)\s*(?:->|→|:)\s*"
        r"(?P<tgt>[A-Za-z0-9]{2,8}(?:-[A-Za-z0-9]+)?)\s+(?P<body>.+)$",
        rest,
        re.DOTALL | re.IGNORECASE,
    )
    if m:
        return m.group("body").strip(), m.group("src").lower(), m.group("tgt").lower()
    tokens = rest.split(None, 2)
    c1 = _code_token(tokens[0])
    if len(tokens) >= 2:
        c2 = _code_token(tokens[1])
        if c1 and c2:
            body = tokens[2].strip() if len(tokens) > 2 else ""
            return body, c1, c2
        if _is_bare_code(tokens[0]) and c2 is None:
            return rest[len(tokens[0]):].strip(), None, c1
    elif c1:
        return "", None, c1
    return rest, None, None


def current_remainder(current_text: str, reference: str) -> str:
    """Text carried by the current user message beyond the reference/instruction."""
    t = current_text or ""
    t = re.sub(r"<attached_files>.*?</attached_files>", "", t, flags=re.DOTALL)
    t = re.sub(r"<context>.*?</context>", "", t, flags=re.DOTALL)
    t = re.sub(r"<knowledge>.*?</knowledge>", "", t, flags=re.DOTALL)

    kept = []
    for line in t.splitlines():
        s = line.strip()
        if (
            not kept
            and s
            and len(s) < 120
            and _INSTRUCTION_LINE_RE.match(s)
        ):
            continue
        kept.append(line)
    t = "\n".join(kept).strip()

    ref = (reference or "").strip()
    if ref and t == ref:
        t = ""
    elif ref and ref.isascii() and len(t) > len(ref):
        # trailing "translate this" style addendum (ASCII refs only:
        # whitespace token boundaries do not exist in e.g. Persian)
        t = re.sub(re.escape(ref) + r"[\s,:：]*$", "", t, flags=re.IGNORECASE).strip()

    if not t or is_referential(t):
        return ""
    return t if len(t) >= 8 else ""


def translation_relay_indices(messages: list) -> set:
    """Indices of assistant messages that merely relay a `translate` tool result.

    Those are translations, not sources: falling back onto them would
    translate the previous translation.
    """
    translate_call_ids = set()
    for msg in messages:
        if not isinstance(msg, dict) or msg.get("role") != "assistant":
            continue
        for tc in msg.get("tool_calls") or []:
            fn = (tc.get("function") or {}).get("name", "")
            if fn == "translate" and tc.get("id"):
                translate_call_ids.add(tc.get("id"))
    if not translate_call_ids:
        return set()
    relays = set()
    for i, msg in enumerate(messages):
        if isinstance(msg, dict) and msg.get("role") == "tool" and msg.get("tool_call_id") in translate_call_ids:
            for j in range(i + 1, len(messages)):
                if messages[j].get("role") == "assistant":
                    relays.add(j)
                    break
    return relays


# ------------------------------------------------------------------ resolve


def resolve_from_messages(
    clean: str,
    messages,
    current_idx: int,
    current_text: str,
    attached_text: str,
    include_assistant_history: bool = True,
) -> tuple:
    """Deterministic resolution of the text to translate.

    Returns (text, source) where source labels where the text came from.
    Order: current message context block -> attached-file text ->
    current message remainder -> earlier context blocks -> last
    substantive history message. Never returns the system prompt, tool
    results, or a prior `translate` relay as a source.

    `include_assistant_history=False` (the pipe's mode): the history
    fallback then only scans earlier USER messages. Pipe replies are plain
    assistant messages with no tool-call marker to identify them, so
    including assistant text would let "translate this" latch onto the
    previous translation and re-translate it.
    """
    if messages:
        ctx = context_blocks(current_text)
        if ctx:
            return ctx[-1], "document context"

    if attached_text.strip():
        return attached_text.strip(), "attached file"

    remainder = current_remainder(current_text, clean)
    if remainder:
        return remainder, "message text"

    if messages:
        limit = current_idx if current_idx >= 0 else len(messages)
        earlier = []
        for msg in messages[:limit]:
            if isinstance(msg, dict) and msg.get("role") == "user":
                earlier.extend(context_blocks(msg_text(msg)))
        if earlier:
            return earlier[-1], "earlier document"

        relays = translation_relay_indices(messages)
        for i in range(len(messages) - 1, -1, -1):
            msg = messages[i]
            if not isinstance(msg, dict):
                continue
            if i == current_idx or i in relays:
                continue
            role = msg.get("role")
            # System/developer prompts are instructions, not sources:
            # falling back onto one is how a chat ends up "translating"
            # the system prompt.
            if role in ("system", "developer", "function", "tool"):
                continue
            if role == "assistant" and (
                not include_assistant_history or msg.get("tool_calls")
            ):
                continue
            content = msg_text(msg).strip()
            content = re.sub(
                r"<attached_files>.*?</attached_files>", "", content, flags=re.DOTALL
            ).strip()
            content = re.sub(
                r"<context>.*?</context>", "", content, flags=re.DOTALL
            ).strip()
            if not content:
                continue
            if content.startswith("/translate"):
                continue
            # Referential-only messages ("translate this") carry no source;
            # messages that carry a source alongside the reference do.
            remainder = current_remainder(content, "")
            if not remainder:
                continue
            return remainder, "conversation history"
    return "", ""


async def resolve_source(
    text_arg: str,
    messages,
    files,
    include_assistant_history: bool = True,
    directive=None,
) -> dict:
    """The full source-resolution pipeline shared by the tool and the pipe.

    `text_arg` is the tool's `text` argument, or "" for the pipe (which
    always resolves from the conversation itself). `directive` is the
    (src, tgt, span) triple from directive_from_message — explicit language
    words the current message carries outside any /translate command. A
    message that is nothing but a directive ("to English", "به فارسی")
    carries no text of its own: its source resolves from the attached file
    or the history, never from the directive itself.

    Returns a dict with 'text', 'source', 'file_names', 'unreadable_files',
    'cmd_src', 'cmd_tgt'.
    """
    # 1. Attached files on the CURRENT message (full text, no viewer caps).
    file_parts = []
    file_names = []
    unreadable_files = []
    for item in files or []:
        if not isinstance(item, dict):
            continue
        if item.get("type") is not None and item.get("type") not in ("file", "doc", "text", "note"):
            continue
        ft = await file_text(item)
        label = str(item.get("name") or item.get("id") or "attached file")
        if ft and ft.strip():
            file_parts.append(ft.strip())
            file_names.append(label)
        else:
            unreadable_files.append(label)
    attached_text = "\n\n".join(file_parts)

    # 2. Parse /translate command for language overrides.
    clean, cmd_src, cmd_tgt = parse_command(text_arg)

    current_idx, current_text = last_user_message(messages)
    pure_directive = directive is not None and is_pure_directive(current_text, directive)

    # 3. Resolve the text. An explicit non-referential `text` wins, unless
    #    it is the model dumping the whole message (then mine the context).
    if not is_referential(clean) and clean:
        ctx = context_blocks(clean)
        clean = strip_wrappers(clean)
        resolved = ctx[-1] if ctx else clean
        source = "document context" if ctx else "provided text"
        if not ctx:
            # Prompt-modal templates wrap the text in a short instruction
            # line; strip it only when the body is blank-line-separated,
            # so a real sentence that happens to start with "translate"
            # is never touched.
            m = re.match(r"^([^\n]{0,119})\n\n(.+)$", resolved, re.DOTALL)
            if m and _INSTRUCTION_LINE_RE.match(m.group(1).strip()):
                resolved = m.group(2)
        if not resolved.strip() and attached_text.strip():
            resolved, source = attached_text, "attached file"
        if directive is not None and is_pure_directive(resolved, directive):
            # The caller handed over the directive itself as text (the base
            # model passed "to English" in `text`): the real source is the
            # attached file, the current message (directive words removed),
            # or the history. User-only history: the message being answered
            # is a guide reply (a plain assistant message with no tool-call
            # marker), which must not become a source.
            current_for_text = current_text
            span = directive[2] if len(directive) > 2 else None
            if span and span in current_for_text:
                current_for_text = current_for_text.replace(span, "", 1)
            resolved, source = resolve_from_messages(
                "",
                messages,
                current_idx,
                current_for_text,
                attached_text,
                include_assistant_history=False,
            )
    else:
        # attached-file ids referenced in the current message
        if not attached_text.strip():
            ids = attached_file_ids(current_text)
            fetched = []
            for fid in ids:
                t = await file_text_by_id(fid)
                if t and t.strip():
                    fetched.append(t.strip())
                else:
                    unreadable_files.append(fid)
            if fetched:
                attached_text = "\n\n".join(fetched)
        if pure_directive:
            current_text = ""
            # A directive follow-up answers a guide reply (plain assistant
            # message, no tool-call marker): the source is the last USER
            # content, never an assistant message in either mode.
            include_assistant_history = False
        resolved, source = resolve_from_messages(
            clean,
            messages,
            current_idx,
            current_text,
            attached_text,
            include_assistant_history=include_assistant_history,
        )

    return {
        "text": (resolved or "").strip(),
        "source": source,
        "file_names": file_names,
        "unreadable_files": unreadable_files,
        "cmd_src": cmd_src,
        "cmd_tgt": cmd_tgt,
    }


# --------------------------------------------------------------- sanitise


def _protect_block(text: str, kind: str, protected: list) -> str:
    """Swap one matched unit (an image tag or a table block) for its
    placeholder token. ``protected`` is the shared, document-ordered list
    of ``{"token", "tag"}`` dicts that the restore pass reads; the kind
    (IMG/TBL) is only carried by the token label."""
    token = f"[[{kind}:{len(protected) + 1}]]"
    protected.append({"token": token, "tag": text})
    return token


def _protect_tables(text: str, protected: list) -> str:
    """Swap markdown table blocks for ``[[TBL:n]]`` tokens, fence-aware.

    A table is a run of >=2 lines that all start with ``|`` and whose first
    two lines contain the ``|---|`` separator row. Runs inside code fences
    are code, not tables, and are left alone.
    """
    lines = text.split("\n")
    out: list[str] = []
    in_fence = False
    fence = ""
    i = 0
    while i < len(lines):
        line = lines[i]
        fence_match = _TABLE_FENCE_RE.match(line)
        if fence_match:
            marker = fence_match.group(1)
            if in_fence:
                if marker == fence:
                    in_fence = False
                    fence = ""
            else:
                in_fence = True
                fence = marker
            out.append(line)
            i += 1
            continue
        if not in_fence and _TABLE_ROW_RE.match(line):
            j = i + 1
            while j < len(lines) and _TABLE_ROW_RE.match(lines[j]):
                j += 1
            block = lines[i:j]
            if len(block) >= 2 and any(_TABLE_SEP_RE.match(row) for row in block[:2]):
                out.append(_protect_block("\n".join(block), "TBL", protected))
                i = j
                continue
        out.append(line)
        i += 1
    return "\n".join(out)


def sanitize_document(text: str) -> tuple:
    """Remove non-translatable artifacts from a document before translation.

    Structural units — images (markdown ``![alt](src)`` with any src, HTML
    ``<img>`` tags) and tables (markdown ``|``-row blocks, HTML ``<table>``
    blocks) — are protected, not removed: each is swapped for a short
    placeholder token (``[[IMG:n]]`` / ``[[TBL:n]]``) that the MT model
    passes through, so the original text is restored into the translated
    document by restore_protected. A base64 data-URI payload in an image
    therefore never reaches the model (sent raw it is "translated" into
    garbage and blows the token count up until the relay overflows the base
    model's context) — and it is no longer discarded either. Everything
    else non-translatable (raw base64 outside image tags, HTML comments,
    other HTML tags keeping their inner text) is stripped as before.
    Collapses blank runs.

    Returns ``(clean_text, protected)`` where ``protected`` is a list of
    ``{"token", "tag"}`` dicts in document order. ``clean_text`` may be
    tokens only (input that was only images/tables/binary) — use
    strip_protected_tokens for the "no translatable text" check.
    """
    if not text:
        return "", []
    protected: list = []
    # Tables first: an image inside a table cell is protected with the
    # table, not as a standalone token.
    text = _HTML_TABLE_RE.sub(lambda m: _protect_block(m.group(0), "TBL", protected), text)
    text = _protect_tables(text, protected)
    text = _MD_IMAGE_RE.sub(lambda m: _protect_block(m.group(0), "IMG", protected), text)
    text = _HTML_IMG_RE.sub(lambda m: _protect_block(m.group(0), "IMG", protected), text)
    text = _DATA_URI_RE.sub(" ", text)
    text = _HTML_COMMENT_RE.sub(" ", text)
    text = _HTML_TAG_RE.sub(" ", text)
    text = _BLANK_RUN_RE.sub("\n\n", text)
    text = _SPACE_RUN_RE.sub(" ", text)
    return text.strip(), protected


def strip_protected_tokens(text: str, protected) -> str:
    """The translatable text of a sanitized document: image/table
    placeholders blanked out. Used for the "no translatable text" check and
    for language detection (image URLs, alt text, and table cell content
    must not pollute the script census).
    """
    if not text:
        return ""
    for item in protected:
        text = text.replace(item["token"], " ")
    return text.strip()


# A table row that contains translatable letters (not just numbers, units,
# citations, or bold markers): rows without are kept verbatim and never
# sent to the model.
_ROW_TEXT_RE = re.compile(r"[A-Za-z\u00C0-\u024F\u0400-\u04FF\u0590-\u05FF\u0600-\u06FF]")
# The failure strings TranslationClient.translate returns instead of a
# translation.
_CLIENT_ERROR_PREFIXES = ("Error", "Gateway", "vLLM", "No translation")


def translate_table_cells(table: str, client, src: str, tgt: str, split_sentences: bool) -> str:
    """Translate the rows of a protected table through the gateway.

    Sending a whole table in one prompt is exactly what the model flattens
    into a run-on line, so the rows go in ONE call joined by blank lines:
    the gateway translates each row as its own short segment and rejoins
    with the original separators (its structure-preserving contract). The
    separator row and rows without translatable text (numbers, units,
    citations) are kept verbatim and never sent. A row whose pipe count
    changes (the model mangled its structure) falls back to the original
    row; a response whose row count does not match keeps the whole table
    verbatim. Any failure returns the table unchanged — cell translation
    must never lose the table.
    """
    lines = table.split("\n")
    send_idx = [
        i for i, line in enumerate(lines)
        if not _TABLE_SEP_RE.match(line) and _ROW_TEXT_RE.search(line)
    ]
    if not send_idx:
        return table
    try:
        translated_all = client.translate(
            "\n\n".join(lines[i] for i in send_idx), src, tgt, split_sentences
        )
    except Exception:
        return table
    if translated_all.startswith(_CLIENT_ERROR_PREFIXES):
        return table
    translated_rows = translated_all.split("\n\n")
    if len(translated_rows) != len(send_idx):
        return table
    out = list(lines)
    for pos, idx in enumerate(send_idx):
        row = translated_rows[pos].strip()
        if row and row.count("|") == lines[idx].count("|"):
            out[idx] = row
    return "\n".join(out)


# The model sometimes localizes a token's INSIDE while keeping the double
# brackets and the number (measured 2026-09-18 on the live hybrid gateway,
# en->fa, long document: "[[IMG:1]]" came back as "[[ تصویر : 1 ]]" —
# "IMG" translated, spaces added around the colon). Digits may be
# easternized elsewhere in the text, so normalize them when matching.
_PROTECTED_LOOSE_RE = re.compile(r"\[\[\s*([^\[\]]{0,32}?)\s*\]\]")
_EASTERN_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢۳۴۵۶۷۸۹", "01234567890123456789")


def restore_protected(
    text: str,
    protected,
    client=None,
    src=None,
    tgt=None,
    split_sentences: bool = True,
    translate_cells: bool = False,
) -> str:
    """Put protected image/table units back into the translated document.

    Two passes: the exact token first, then a number-anchored loose pass
    that recovers tokens the model localized (word translated, punctuation
    spaced, digits easternized) — a double-bracket group is matched by the
    first number inside it. A token the model dropped entirely is skipped —
    the unit is lost rather than misplaced.

    With ``translate_cells=True`` and a ``client``, each table token that
    survived EXACTLY is first translated cell-wise via
    translate_table_cells (localized tokens fall back to the verbatim
    table, and a failed cell call never loses the table).
    """
    if not text or not protected:
        return text
    items = []
    for item in protected:
        tag = item["tag"]
        if (
            translate_cells
            and client is not None
            and item["token"].startswith("[[TBL:")
            and item["token"] in text
        ):
            tag = translate_table_cells(tag, client, src, tgt, split_sentences)
        items.append({"token": item["token"], "tag": tag})
    for item in items:
        text = text.replace(item["token"], item["tag"])
    by_number = {str(i + 1): item["tag"] for i, item in enumerate(items)}
    if not by_number:
        return text

    def _loose(match):
        digits = re.search(r"\d+", match.group(1).translate(_EASTERN_DIGITS))
        if digits and digits.group(0) in by_number:
            # pop: a number is restored at most once (the model may echo a
            # token twice; the second occurrence stays literal).
            return by_number.pop(digits.group(0))
        return match.group(0)

    return _PROTECTED_LOOSE_RE.sub(_loose, text)


# ------------------------------------------------------------ file text


async def file_record(file_id: str):
    try:
        from open_webui.models.files import Files

        return await Files.get_file_by_id(str(file_id))
    except Exception:
        return None


def _read_bytes(path: str) -> bytes:
    with open(path, "rb") as f:
        return f.read()


async def raw_disk_text(record) -> str:
    """Naive text read for text-like files whose extraction is pending or failed.

    The raw upload bytes are on disk as soon as the upload completes, so
    this keeps .md/.txt usable even when the extraction pipeline has not
    written ``data.content`` yet (or failed on it). Binary formats are
    left alone: guessing at a PDF byte stream is worse than an honest error.
    """
    try:
        name = str(getattr(record, "filename", "") or "")
        meta = getattr(record, "meta", None)
        content_type = str(meta.get("content_type") or "") if isinstance(meta, dict) else ""
        text_like = name.lower().endswith(TEXT_LIKE_EXT) or "text/" in content_type
        if not text_like:
            return ""
        rel_path = getattr(record, "path", None)
        if not rel_path:
            return ""
        from open_webui.storage.provider import Storage

        abs_path = await asyncio.to_thread(Storage.get_file, rel_path)
        if not abs_path or not os.path.isfile(abs_path):
            return ""
        if os.path.getsize(abs_path) > _MAX_RAW_READ_BYTES:
            return ""
        raw = await asyncio.to_thread(_read_bytes, abs_path)
        for enc in ("utf-8-sig", "utf-8", "latin-1"):
            try:
                text = raw.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        else:
            return ""
        if "\x00" in text[:4096]:
            return ""
        return text.strip()
    except Exception:
        return ""


def record_content(record) -> str:
    if record is not None:
        data = getattr(record, "data", None)
        if isinstance(data, dict) and data.get("content"):
            return str(data["content"])
    return ""


async def file_text(item: dict) -> str:
    """Full extracted text of one attached-file item, no viewer char caps."""
    if not isinstance(item, dict):
        return ""
    file_obj = item.get("file")
    if isinstance(file_obj, dict):
        data = file_obj.get("data")
        if isinstance(data, dict) and data.get("content"):
            return str(data["content"])
    file_id = item.get("id") or item.get("url")
    if not file_id or str(file_id).startswith(("http://", "https://", "data:")):
        return ""
    record = await file_record(str(file_id))
    content = record_content(record)
    if content:
        return content
    return await raw_disk_text(record)


async def file_text_by_id(file_id: str) -> str:
    record = await file_record(file_id)
    content = record_content(record)
    if content:
        return content
    return await raw_disk_text(record)


# ------------------------------------------------------------- languages

# The languages this deployment offers. The front ends expose this as the
# ACTIVE_LANGUAGES valve; anything outside the set is rejected with a guide
# that names the language the user asked for.
DEFAULT_ACTIVE_LANGUAGES = ("en", "fa", "ru", "zh")

_LANG_DISPLAY = {
    "en": "English",
    "fa": "Persian",
    "ru": "Russian",
    "zh": "Chinese",
    "de": "German",
    "fr": "French",
    "tr": "Turkish",
    "ar": "Arabic",
    "es": "Spanish",
    "it": "Italian",
    "ja": "Japanese",
    "ko": "Korean",
    "uk": "Ukrainian",
    "hi": "Hindi",
    "id": "Indonesian",
    "ur": "Urdu",
    "az": "Azerbaijani",
    "nl": "Dutch",
    "pl": "Polish",
    "pt": "Portuguese",
}

_LANG_DISPLAY_FA = {
    "en": "انگلیسی",
    "fa": "فارسی",
    "ru": "روسی",
    "zh": "چینی",
    "de": "آلمانی",
    "fr": "فرانسه",
    "tr": "ترکی",
    "ar": "عربی",
    "es": "اسپانیایی",
    "it": "ایتالیایی",
    "ja": "ژاپنی",
    "ko": "کره‌ای",
    "uk": "اوکراینی",
    "hi": "هندی",
    "id": "اندونزیایی",
    "ur": "اردو",
    "az": "آذربایجانی",
    "nl": "هلندی",
    "pl": "پولیش",
    "pt": "پرتغالی",
}

# User-facing names per language: active languages plus common inactive ones.
# The inactive aliases exist so a guide can name the language the user actually
# asked for ("German is not active here") instead of saying "unknown language".
_LANG_ALIASES = {
    "en": ("english", "انگلیسی", "انگليسي", "en"),
    "fa": ("persian", "farsi", "فارسی", "فارسي", "fa"),
    "ru": ("russian", "روسی", "روسي", "ru"),
    "zh": ("chinese", "mandarin", "چینی", "چيني", "中文", "中文", "zh"),
    "de": ("german", "آلمانی", "المانی", "de"),
    "fr": ("french", "فرانسه", "فرانسوی", "fr"),
    "tr": ("turkish", "ترکی", "tr"),
    "ar": ("arabic", "عربی", "ar"),
    "es": ("spanish", "اسپانیایی", "es"),
    "it": ("italian", "ایتالیایی", "it"),
    "ja": ("japanese", "ژاپنی", "ja"),
    "ko": ("korean", "کره‌ای", "کره ای", "ko"),
    "uk": ("ukrainian", "اوکراینی", "uk"),
    "hi": ("hindi", "هندی", "hi"),
    "id": ("indonesian", "اندونزیایی", "id"),
    "ur": ("urdu", "اردو", "ur"),
    "az": ("azerbaijani", "آذربایجانی", "az"),
    "nl": ("dutch", "هلندی", "nl"),
    "pl": ("polish", "پولیش", "pl"),
    "pt": ("portuguese", "پرتغالی", "pt"),
}

_NAME_TO_CODE = {}
for _code, _aliases in _LANG_ALIASES.items():
    _NAME_TO_CODE[_code] = _code
    for _alias in _aliases:
        _NAME_TO_CODE[_alias] = _code
        _NAME_TO_CODE[_alias.lower()] = _code

_SCRIPT_LETTER = r"A-Za-z0-9\u0600-\u06FF\u0400-\u04FF\u4E00-\u9FFF"


def _alias_pattern(alias: str) -> str:
    """One alias with script-aware boundaries so 'fa' never matches inside
    'failed' and 'فارسی' never inside a longer Persian word."""
    if alias.isascii():
        return rf"(?<![A-Za-z0-9]){re.escape(alias)}(?![A-Za-z0-9])"
    return rf"(?<![{_SCRIPT_LETTER}]){re.escape(alias)}(?![{_SCRIPT_LETTER}])"


def _name_alt() -> str:
    """Non-capturing alternation of every language alias; the enclosing
    (?P<src>/ (?P<tgt> group in each regex does the capturing."""
    return "(?:" + "|".join(
        _alias_pattern(alias) for aliases in _LANG_ALIASES.values() for alias in aliases
    ) + ")"


# "English to Persian", "en->fa", "en: fa", "از انگلیسی به فارسی"
_PAIR_DIR_RE = re.compile(
    rf"(?P<src>{_name_alt()})\s*(?:->|→|:|ـ>|\bto\b|\binto\b|به)\s*(?:زبان\s+)?(?P<tgt>{_name_alt()})",
    re.IGNORECASE,
)
# "to English", "to en", "به فارسی", "به زبان انگلیسی"
_TGT_DIR_RE = re.compile(
    rf"(?:\bto\b|\binto\b|(?<![{_SCRIPT_LETTER}])به)\s*(?:زبان\s+)?(?P<tgt>{_name_alt()})",
    re.IGNORECASE,
)
# "from English", "از فارسی", "ازِ فارسی"
_SRC_DIR_RE = re.compile(
    rf"(?:\bfrom\b|(?<![{_SCRIPT_LETTER}])از(?:\u064e)?)\s*(?:زبان\s+)?(?P<src>{_name_alt()})",
    re.IGNORECASE,
)


def _code_of(name_text: str) -> str:
    return _NAME_TO_CODE.get(name_text) or _NAME_TO_CODE.get((name_text or "").lower(), "")


def parse_active_languages(spec) -> set:
    """'en,fa,ru,zh' -> {'en','fa','ru','zh'}. Unknown codes are kept: a
    deployment may enable a language whose name the core does not know."""
    if not spec:
        return set(DEFAULT_ACTIVE_LANGUAGES)
    codes = {
        c.strip().lower()
        for c in str(spec).replace(";", ",").split(",")
        if c.strip()
    }
    return codes or set(DEFAULT_ACTIVE_LANGUAGES)


def detect_language(text: str, active) -> str:
    """Script census of `text` -> one active language code, or "unknown".

    The active languages each write in a distinct Unicode block (Latin,
    Arabic, Cyrillic, CJK), so no NLP model is needed: count the characters
    per script; the dominant script wins, run length breaking near-ties.
    Count (not run length) is primary because a Persian document peppered
    with English technical terms still has far more Persian characters —
    "transformer" (11) would otherwise out-run a 7-letter Persian word.
    URLs are stripped first — a long ASCII link must not skew the census.
    """
    if not text:
        return "unknown"
    t = re.sub(r"\bhttps?://\S+|\bwww\.\S+", " ", text)
    stats = {}
    prev = None
    run = 0
    for ch in t:
        s = _script_of(ch)
        if s is None:
            prev, run = None, 0
            continue
        if s == prev:
            run += 1
        else:
            prev, run = s, 1
        count, longest = stats.get(s, (0, 0))
        stats[s] = (count + 1, max(longest, run))
    best = None
    for script, (count, longest) in stats.items():
        if script not in active:
            continue
        key = (count, longest)
        if best is None or key > best[0]:
            best = (key, script)
    return best[1] if best else "unknown"


def _script_of(char: str):
    cp = ord(char)
    if (
        0x4E00 <= cp <= 0x9FFF
        or 0x3400 <= cp <= 0x4DBF
        or 0x20000 <= cp <= 0x2A6DF
        or 0xF900 <= cp <= 0xFAFF
    ):
        return "zh"
    if 0x0400 <= cp <= 0x04FF:
        return "ru"
    # Arabic block incl. Arabic-Indic digits ٠-٩ / ۰-۹ and the ZWNJ that
    # Persian spelling requires — both are strong Persian markers.
    if (
        0x0600 <= cp <= 0x06FF
        or 0x0750 <= cp <= 0x077F
        or 0x08A0 <= cp <= 0x08FF
        or 0xFB50 <= cp <= 0xFDFF
        or 0xFE70 <= cp <= 0xFEFF
        or cp == 0x200C
    ):
        return "fa"
    if 0x41 <= cp <= 0x5A or 0x61 <= cp <= 0x7A or 0xC0 <= cp <= 0xFF:
        return "en"
    return None


def parse_direction(text: str, active) -> dict:
    """Explicit source/target stated in an instruction line.

    Returns {"src": code|None, "tgt": code|None, "span": str|None} where
    `span` is the matched raw text (used to tell a pure-directive message
    from content that merely contains "to English"). Languages outside
    `active` are returned as-is — the front ends reject them with a guide
    that names the language.
    """
    t = (text or "").strip()
    if not t:
        return {"src": None, "tgt": None, "span": None}
    src = tgt = None
    spans = []
    m = _PAIR_DIR_RE.search(t)
    if m:
        src = _code_of(m.group("src"))
        tgt = _code_of(m.group("tgt"))
        spans.append((m.start(), m.end()))
    else:
        ms = _SRC_DIR_RE.search(t)
        mt = _TGT_DIR_RE.search(t)
        if ms:
            src = _code_of(ms.group("src"))
            spans.append((ms.start(), ms.end()))
        if mt:
            tgt = _code_of(mt.group("tgt"))
            spans.append((mt.start(), mt.end()))
    if not spans:
        return {"src": None, "tgt": None, "span": None}
    start, end = min(s for s, _ in spans), max(e for _, e in spans)
    return {"src": src, "tgt": tgt, "span": t[start:end]}


def directive_from_message(text: str, active) -> tuple:
    """Language directive the current user message carries, as
    (src, tgt, span) — or (None, None, None).

    Only instruction-like text is parsed, so a document that contains the
    phrase "to English" is never hijacked:
      - single short line (<120 chars): the whole line;
      - multi-line message: only the first line, and only when it looks
        like an instruction line (translate / ترجمه / ...).
    """
    t = strip_wrappers(text or "").strip()
    if not t:
        return None, None, None
    if "\n" in t:
        first = t.split("\n", 1)[0].strip()
        if first and len(first) < 120 and _INSTRUCTION_LINE_RE.match(first):
            d = parse_direction(first, active)
            return d["src"], d["tgt"], d["span"]
        return None, None, None
    if len(t) < 120:
        d = parse_direction(t, active)
        return d["src"], d["tgt"], d["span"]
    return None, None, None


def is_pure_directive(text: str, directive) -> bool:
    """True when the message is nothing but a language directive (e.g. the
    follow-up "to English" after an ambiguous-target guide). Such a message
    carries no text: the source comes from the attached file or history."""
    if not directive or not (directive[0] or directive[1]):
        return False
    span = directive[2] if len(directive) > 2 else None
    if not span:
        return False
    t = strip_wrappers(text or "").strip()
    if "\n" in t or len(t) >= 120:
        return False
    rest = t.replace(span, "", 1).strip()
    # A leading bare verb ("translate this to English") leaves only the
    # reference behind.
    rest = re.sub(
        r"^(please\s+)?(translate|convert|ترجمه[^\n]{0,12})\s*",
        "",
        rest,
        flags=re.IGNORECASE,
    ).strip(" ,:،:؛؛-—–")
    return (not rest) or is_referential(rest)


def message_lang(text: str) -> str:
    """Language to localize a guide in: 'fa' when the user's message
    contains Arabic-script letters (the Persian UI), else 'en'."""
    for ch in text or "":
        if 0x0600 <= ord(ch) <= 0x06FF:
            return "fa"
    return "en"


def _normalize_lang(value) -> str:
    """Lowercase a language hint and map names ('english', 'فارسی') to codes."""
    v = (value or "").strip().lower()
    if not v:
        return ""
    return _NAME_TO_CODE.get(v, v)


def _user_valve(user, name: str) -> str:
    """Read one user valve. `user['valves']` arrives as a dict in tests and
    as an instance of the front end's UserValves class in production
    (OpenWebUI builds it with `module.UserValves(**stored)`), so both shapes
    are read defensively — pydantic v2 models are not mappings, and
    `**instance` would silently drop the user's valves."""
    user_valves = user.get("valves") if isinstance(user, dict) else None
    if user_valves is None:
        return ""
    if isinstance(user_valves, dict):
        return str(user_valves.get(name) or "")
    return str(getattr(user_valves, name, "") or "")


def resolve_direction(text, src_hint, tgt_hint, user, system_src, system_tgt, active) -> dict:
    """Decide the final (source, target) pair.

    Precedence: per-message specification (command / inline directive /
    explicit argument) > personal valves > automatic direction (source
    auto-detected from the text, target defaults to Persian) > system
    valves > a guide status that asks the user.

    Hybrid serving (2026-09-18): the gateway routes en→fa to the SFT
    adapter and every other direction to the stock base, which translates
    all active languages both ways — so every active src≠tgt pair is
    supported and there is no "unsupported_pair" status.

    Returns {"src", "tgt", "status", "detail"}; "status" is "ok" only when
    both codes are final. Other statuses: "same_language",
    "unknown_source" (the script of the text is not one of the active
    languages), "ambiguous_target" (an active source with neither a
    supported nor a configured target), "inactive_lang" (detail = the
    requested code).
    """
    u_src = _normalize_lang(_user_valve(user, "source_lang"))
    u_tgt = _normalize_lang(_user_valve(user, "target_lang"))
    # A personal valve pair saved before the auto-direction upgrade kept
    # the old default (en, fa). It must read as "auto" too, or every
    # message is pinned to an English source and a Persian target — even
    # for Persian or Russian input.
    if (u_src, u_tgt) == ("en", "fa"):
        u_src, u_tgt = "", ""
    src = _normalize_lang(src_hint) or u_src
    tgt = _normalize_lang(tgt_hint) or u_tgt

    system_src = _normalize_lang(system_src)
    system_tgt = _normalize_lang(system_tgt)
    # Configs saved before the auto-direction upgrade kept the old default
    # pair (en, fa). It must now read as "auto", or Persian text would
    # still be forced to an English source.
    if (system_src, system_tgt) == ("en", "fa"):
        system_src, system_tgt = "", ""

    inactive = [c for c in (src, tgt) if c and c not in active]
    if inactive:
        return {"src": src, "tgt": tgt, "status": "inactive_lang", "detail": inactive[0]}

    if not src:
        src = system_src or detect_language(text, active)

    if src == "unknown" or src not in active:
        return {"src": src, "tgt": tgt, "status": "unknown_source", "detail": None}

    if not tgt:
        # Default target is Persian for every source: the product default
        # (this is a Persian-facing translator) — every active pair is
        # supported, so the default is a convenience, not a constraint.
        # A Persian source with no named target lands in the same-language
        # guard below — there is genuinely nothing to translate.
        if "fa" in active:
            tgt = "fa"
        elif system_tgt:
            tgt = system_tgt
        else:
            return {"src": src, "tgt": None, "status": "ambiguous_target", "detail": src}

    if src == tgt:
        return {"src": src, "tgt": tgt, "status": "same_language", "detail": src}
    return {"src": src, "tgt": tgt, "status": "ok", "detail": None}


def _active_list(active) -> list:
    ordered = [c for c in DEFAULT_ACTIVE_LANGUAGES if c in active]
    return ordered + sorted(c for c in active if c not in ordered)


def _lang_name(code: str, lang: str) -> str:
    table = _LANG_DISPLAY_FA if lang == "fa" else _LANG_DISPLAY
    return table.get(code, code)


def _active_names(active, lang: str) -> str:
    return ", ".join(f"{_lang_name(c, lang)} ({c})" for c in _active_list(active))


def guide_text(status, detail, lang, active) -> str:
    """The user-facing guide for a failed/ambiguous direction, in `lang`
    ('en' or 'fa'). Shown verbatim: pipe replies are this string, the tool
    returns it for the base model to relay word for word."""
    if lang == "fa":
        if status == "ambiguous_target":
            return (
                f"متن پیدا شد و زبان مبدأ «{_lang_name(detail, 'fa')}» تشخیص داده شد. "
                f"لطفاً زبان مقصد را انتخاب کنید.\n\n"
                f"زبان‌های فعال: {_active_names(active, 'fa')}\n\n"
                "کافی است فقط مقصد را بنویسید — نیازی به فرستادن دوبارهٔ متن نیست:\n"
                "«به انگلیسی» · «به فارسی» · «به روسی» · «به چینی»\n\n"
                "یا جفت کامل: «از انگلیسی به روسی» · «از فارسی به انگلیسی» · "
                "یا دستور: /translate en fa <متن>"
            )
        if status == "unknown_source":
            return (
                "زبان مبدأ متن را با اطمینان تشخیص نمی‌دهم. لطفاً آن را نام ببرید: "
                "«از انگلیسی» / «از روسی» / …\n\n"
                f"یا جفت کامل: «از انگلیسی به فارسی» یا دستور: /translate en fa <متن>\n\n"
                f"زبان‌های فعال: {_active_names(active, 'fa')}"
            )
        if status == "same_language":
            if detail == "fa":
                return (
                    "متن از پیش فارسی است — چیزی برای ترجمه نیست. برای "
                    "ترجمه، متن را به زبان دیگری (مثلاً انگلیسی، روسی یا "
                    "چینی) بفرستید."
                )
            return (
                f"متن از پیش {_lang_name(detail, 'fa')} است — برای ترجمه، "
                "مقصد را نام ببرید (مثلاً «به فارسی»)."
            )
        if status == "inactive_lang":
            return (
                f"{_lang_name(detail, 'fa')} ({detail}) در این سامانه فعال نیست. "
                f"زبان‌های فعال: {_active_names(active, 'fa')}. "
                "برای فعال‌سازی آن با مدیر سامانه تماس بگیرید (تنظیم ACTIVE_LANGUAGES)."
            )
        return (
            "متنی برای ترجمه پیدا نشد. سند را پیوست کنید (حالت بارگذاری "
            "'Using Entire Document') یا متن را مستقیم بفرستید — هر پیامی به "
            "این مترجم فرستاده می‌شود، درخواست ترجمه است.\n\n"
            "برای تعیین زبان: مقصد را بنویسید («به انگلیسی»، «به فارسی»، «به روسی»، "
            "«به چینی») یا جفت («از انگلیسی به روسی»، «از فارسی به انگلیسی») "
            "یا دستور: /translate en fa <متن>"
        )
    if status == "ambiguous_target":
        return (
            f"I found the text and detected its source language as {_lang_name(detail, 'en')}. "
            "Please choose the target language.\n\n"
            f"Active languages: {_active_names(active, 'en')}\n\n"
            "Just reply with the target — no need to send the text again:\n"
            '"to English" · "to Persian" · "to Russian" · "to Chinese"\n\n'
            'Or a full pair: "English to Russian" · "from Persian to English" · '
            'or the command: /translate en fa <text>'
        )
    if status == "unknown_source":
        return (
            'I could not reliably detect the source language of the text. Please '
            'name it: "from English" / "from Russian" / ...\n\n'
            'Or a full pair: "English to Persian" or the command: /translate en fa <text>\n\n'
            f"Active languages: {_active_names(active, 'en')}"
        )
    if status == "same_language":
        if detail == "fa":
            return (
                "The text is already in Persian — there is nothing to "
                "translate. Send text in another language (e.g. English, "
                "Russian, or Chinese) to translate it."
            )
        return (
            f"The text is already in {_lang_name(detail, 'en')} — to translate "
            'it, name the target (e.g. "to Persian").'
        )
    if status == "inactive_lang":
        return (
            f"{_lang_name(detail, 'en')} ({detail}) is not an active language in "
            f"this deployment. Active languages: {_active_names(active, 'en')}. "
            "Ask the administrator to add it (ACTIVE_LANGUAGES setting)."
        )
    return (
        'Nothing to translate. Attach a document (upload mode "Using Entire '
        'Document") or paste the text directly — every message sent to this '
        'translator is a translation request.\n\n'
        'To set the languages: name the target ("to English", "to Persian", '
        '"to Russian", "to Chinese"), a pair ("English to Russian", '
        '"from Persian to English"), or the command: /translate en fa <text>'
    )


# ----------------------------------------------------------------- client


class TranslationClient:
    """The gateway (or direct vLLM) call. Synchronous: the caller decides
    whether to run it in the event loop or a worker thread."""

    def __init__(
        self,
        backend_mode: str = "gateway",
        gateway_url: str = "http://translategemma-api:8000/translate",
        vllm_url: str = "http://translategemma-vllm:8000/v1/chat/completions",
        vllm_model_name: str = "model",
        max_new_tokens: int = 512,
        timeout_seconds: int = 300,
    ):
        self.backend_mode = backend_mode
        self.gateway_url = gateway_url
        self.vllm_url = vllm_url
        self.vllm_model_name = vllm_model_name
        self.max_new_tokens = max_new_tokens
        self.timeout_seconds = timeout_seconds

    def translate(self, text: str, src: str, tgt: str, split_sentences: bool) -> str:
        """One translation. Returns the text, or an 'Error'/'Gateway
        Error'/'vLLM Error' string on failure — the caller decides what to
        do with errors (never attach a file for them)."""
        if self.backend_mode == "gateway":
            payload = {
                "text": text,
                "source_lang": src,
                "target_lang": tgt,
                "max_new_tokens": self.max_new_tokens,
                "split_sentences": split_sentences,
            }
            resp = requests.post(
                self.gateway_url,
                json=payload,
                timeout=self.timeout_seconds,
            )
            if resp.status_code != 200:
                return f"Gateway Error ({resp.status_code}): {resp.text}"
            return resp.json().get("translation", "")
        payload = {
            "model": self.vllm_model_name,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "source_lang_code": src,
                            "target_lang_code": tgt,
                            "text": text,
                        }
                    ],
                }
            ],
            "temperature": 0.0,
            "top_p": 1.0,
            "max_tokens": self.max_new_tokens,
            "stop_token_ids": [1, 106],
        }
        resp = requests.post(
            self.vllm_url,
            json=payload,
            timeout=self.timeout_seconds,
        )
        if resp.status_code != 200:
            return f"vLLM Error ({resp.status_code}): {resp.text}"
        choices = resp.json().get("choices", [])
        return (
            choices[0].get("message", {}).get("content", "")
            if choices
            else "No translation returned."
        )


# ------------------------------------------------------------ attachments


def build_file_name(file_names: list, tgt: str) -> str:
    name = f"translation-{tgt}.md"
    if file_names:
        base = str(file_names[0]).rsplit(".", 1)[0]
        if base and not base.startswith(("http", "data:")):
            name = f"{base}.translated.{tgt}.md"
    return name


async def upload_translation_file(translation: str, name: str, user_id: str):
    """Store the translation in OpenWebUI's own file storage.

    Returns the FileModel record, or None when storage is unavailable
    (the caller then falls back to a content-only attachment). No RAG
    processing happens — the translation is never embedded into any
    knowledge collection, it is a plain downloadable file.
    """
    try:
        import io
        import uuid

        from open_webui.models.files import FileForm, Files
        from open_webui.storage.provider import Storage
    except Exception:
        return None
    try:
        file_id = str(uuid.uuid4())
        tags = {
            "OpenWebUI-User-Id": str(user_id),
            "OpenWebUI-File-Id": file_id,
        }
        contents, file_path = await asyncio.to_thread(
            Storage.upload_file,
            io.BytesIO(translation.encode("utf-8")),
            f"{file_id}_{name}",
            tags,
        )
        return await Files.insert_new_file(
            str(user_id),
            FileForm(
                id=file_id,
                filename=name,
                path=file_path,
                data={"content": translation, "status": "completed"},
                meta={
                    "name": name,
                    "content_type": "text/markdown",
                    "size": len(contents),
                    "data": {},
                },
            ),
        )
    except Exception:
        return None


async def store_translation_file(
    translation: str,
    file_names: list,
    tgt: str,
    chat_id,
    message_id,
    event_emitter,
    user,
) -> str:
    """Store the translation as a downloadable chat file. Returns the name.

    When possible the translation is stored as a real OpenWebUI file
    (file storage + DB record): the chat chip's modal then previews the
    markdown and the file name is a link to /files/{id}/content, which
    the browser downloads. Without storage access it degrades to a
    content-only entry (preview only). Persistence and the
    chat:message:files event are best effort — a failure here must not
    fail the translation itself.
    """
    name = build_file_name(file_names, tgt)

    user_id = str((user or {}).get("id") or "")
    record = await upload_translation_file(translation, name, user_id) if user_id else None

    file_entry = {
        "type": "file",
        "name": name,
        "content_type": "text/markdown",
        "size": len(translation.encode("utf-8")),
    }
    if record is not None:
        # url is the file id: FileItem/FileItemModal resolve
        # /files/{id}/content (Content-Disposition: attachment for
        # non-text/plain types -> the browser downloads the file).
        file_entry["id"] = record.id
        file_entry["url"] = record.id
        file_entry["file"] = record.model_dump()
    else:
        encoded = base64.b64encode(translation.encode("utf-8")).decode("ascii")
        file_entry["url"] = f"data:text/markdown;charset=utf-8;base64,{encoded}"
        file_entry["content"] = translation

    # Persist the attachment to the chat message so it survives reloads.
    # Best effort: a failure here must not fail the translation itself.
    chat_id = str(chat_id or "")
    if (
        chat_id
        and str(message_id)
        and not chat_id.startswith(("temp:", "channel:"))
    ):
        try:
            from open_webui.models.chats import Chats

            saved = await Chats.add_message_files_by_id_and_message_id(
                chat_id, str(message_id), [file_entry]
            )
            if saved:
                file_entry = saved[0]
        except Exception:
            pass

    if event_emitter:
        try:
            await event_emitter(
                {"type": "chat:message:files", "data": {"files": [file_entry]}}
            )
        except Exception:
            pass

    return name

from typing import Any, Callable, Optional
from pydantic import BaseModel, Field


class Tools:
    class Valves(BaseModel):
        BACKEND_MODE: str = Field(
            default="gateway",
            description="Backend mode: 'gateway' (translategemma-api gateway) or 'vllm'",
        )
        GATEWAY_URL: str = Field(
            default="http://translategemma-api:8000/translate",
            description="URL to the TranslateGemma FastAPI gateway (/translate)",
        )
        VLLM_URL: str = Field(
            default="http://translategemma-vllm:8000/v1/chat/completions",
            description="URL to vLLM chat completions if querying vLLM directly",
        )
        VLLM_MODEL_NAME: str = Field(
            default="model",
            description="Model identifier served by vLLM",
        )
        ACTIVE_LANGUAGES: str = Field(
            default="en,fa,ru,zh",
            description=(
                "Comma-separated ISO codes accepted as source/target "
                "(e.g. 'en,fa,ru,zh'). Requested languages outside the set "
                "are rejected with a guide; add codes here to enable more."
            ),
        )
        DEFAULT_SOURCE_LANG: str = Field(
            default="",
            description=(
                "Force this source language code instead of auto-detecting it "
                "from the text (blank = auto-detect)"
            ),
        )
        DEFAULT_TARGET_LANG: str = Field(
            default="",
            description=(
                "Fallback target when the user names none and Persian is not "
                "in ACTIVE_LANGUAGES (blank = ask the user with a guide)"
            ),
        )
        MAX_NEW_TOKENS: int = Field(
            default=512,
            description="Maximum new tokens per segment (one sentence; 512 is the gateway default and 4x less KV-cache pressure than 2048 on long documents)",
        )
        TIMEOUT_SECONDS: int = Field(
            default=300,
            description="Timeout in seconds for long documents",
        )
        RELAY_MAX_CHARS: int = Field(
            default=8000,
            description=(
                "Translations longer than this many characters are delivered as a "
                "chat file attachment with a short acknowledgement, instead of "
                "being re-emitted by the base model. The base model would "
                "otherwise have to copy the whole translation into its reply, "
                "which overflows its own context window and is slow. 0 disables "
                "the acknowledgement mode (always relay inline)."
            ),
        )
        ALWAYS_ATTACH_FILE: bool = Field(
            default=True,
            description=(
                "Always attach the translation as a downloadable chat file, even "
                "when the result is small enough to be relayed inline — the file "
                "is created alongside the normal reply. Set False to attach a "
                "file only for large results."
            ),
        )
        TRANSLATE_TABLE_CELLS: bool = Field(
            default=False,
            description=(
                "Translate the content of table cells: each table is sent to the "
                "gateway once, one row per segment, and rebuilt locally — a row "
                "the model mangles is kept verbatim. Off = tables are restored "
                "verbatim in their source language (conventional for scientific "
                "tables)."
            ),
        )

    class UserValves(BaseModel):
        source_lang: str = Field(
            default="",
            description="Personal source language code (blank = auto-detect from the text)",
        )
        target_lang: str = Field(
            default="",
            description=(
                "Personal target language code (blank = auto: every input→Persian; "
                "only English input may target the other active languages)"
            ),
        )

    def __init__(self):
        self.valves = self.Valves()

    # ------------------------------------------------------------- translate

    async def translate(
        self,
        text: str = "",
        source_lang: Optional[str] = None,
        target_lang: Optional[str] = None,
        split_sentences: Optional[bool] = None,
        __messages__: Optional[list] = None,
        __files__: Optional[list] = None,
        __user__: Optional[dict] = None,
        __chat_id__: Optional[str] = None,
        __message_id__: Optional[str] = None,
        __event_emitter__: Optional[Callable[[dict], Any]] = None,
    ) -> str:
        """
        Translates text, documents, or conversation context using finetuned TranslateGemma 12B. ALWAYS translate the ENTIRE content — never a summary or partial excerpt, and never ask the user whether to translate all or part. A file/document attached with no instruction is a complete request to translate it in full (target auto: Persian — the product default).

        Languages are decided deterministically: a /translate command > direction words in the user's own message ("to English", "به فارسی", "English to Russian") > explicit source_lang/target_lang (fill these ONLY when the user names a language in words the tool cannot parse; otherwise leave them empty — stale defaults such as the old en→fa pair are ignored) > the user's personal valves > auto (source detected from the text, target defaults to Persian). Every active language pair is supported in both directions (English→Persian runs on the finetuned adapter; every other direction runs on the stock base), so any active pair the user names is translated. When the direction cannot be decided, or the language is not active, the tool returns a GUIDE — a short user instruction. Relay a guide VERBATIM, word for word, in its original language, and stop; never answer the guide yourself.

        :param text: Text to translate. For uploaded files and references like 'this' or 'the above', leave it empty or pass 'this' — the tool locates the document/message itself. Pass inline/pasted text here verbatim. `/translate [src] [tgt] ...` and `/translate <code> ...` are also accepted.
        :param source_lang: Source language code or name (e.g. 'en', 'fa', 'russian').
        :param target_lang: Target language code or name (e.g. 'fa', 'en', 'persian').
        :param split_sentences: Whether to chunk long documents structure-preservingly (blocks/lines/sentences) for concurrent batching.
        :return: Translated text, or a guide to relay verbatim when the direction is missing/ambiguous/inactive. Every successful translation is attached to the chat as a downloadable file (ALWAYS_ATTACH_FILE valve). Translations longer than the RELAY_MAX_CHARS valve are returned to the model as a short acknowledgement (the attached file carries the content) instead of the full text.
        """
        # 1-3. Deterministic source resolution (files, context blocks, message
        #      text, history) — never the system prompt, never a prior relay.
        # Direction words ("to English", "به فارسی") in the current message
        # are passed to the resolver so a bare follow-up ("to English") picks
        # up the text from the file/history instead of translating the words.
        _, current_text = last_user_message(__messages__)
        active = parse_active_languages(self.valves.ACTIVE_LANGUAGES)
        directive = directive_from_message(current_text, active)
        if not (directive[0] or directive[1]):
            # The model may forward the user's language words themselves as
            # `text` (e.g. "to German") — parse them there too.
            alt = directive_from_message(text or "", active)
            if alt[0] or alt[1]:
                directive = alt
        info = await resolve_source(text, __messages__, __files__, directive=directive)
        file_names = info["file_names"]
        unreadable_files = info["unreadable_files"]
        if info["cmd_src"]:
            source_lang = info["cmd_src"]
        if info["cmd_tgt"]:
            target_lang = info["cmd_tgt"]
        if directive and (directive[0] or directive[1]):
            # The user's own words name a language; they are the sole
            # source of language intent and beat the model's arguments
            # (an old system prompt fills those with stale defaults like
            # target_lang="fa" on every call).
            source_lang = info["cmd_src"] or directive[0]
            target_lang = info["cmd_tgt"] or directive[1]
        elif (
            _normalize_lang(source_lang),
            _normalize_lang(target_lang),
        ) == ("en", "fa"):
            # A base model still running a pre-2.6 system prompt fills
            # both with the old default pair on every call; read it as
            # "auto" instead of pinning every message to en→fa.
            source_lang = target_lang = None

        raw = info["text"]

        # OCR markdown and scraped pages carry non-translatable payloads
        # (base64 image data, HTML). Images and tables are protected as
        # placeholder tokens (restored into the translation afterwards —
        # the model flattens tables and translates image alt text); raw
        # payloads are stripped, so the model never sees them (translating
        # them produces garbage and inflates the token count until the
        # relay back through the base model overflows its context window).
        resolved, protected = sanitize_document(raw)
        plain = strip_protected_tokens(resolved, protected)

        # Direction: explicit args > /translate command > inline directive >
        # user valves > auto (source detected; target defaults to Persian —
        # the product default; every active pair is supported)
        # > system fallback > a localized guide. Resolved on `plain or ""`
        # (the text with image/table tokens blanked) so a bare language
        # message ("to German") gets the inactive-language guide even when
        # there is no text yet, and image URLs / table cells do not
        # pollute the script census.
        direction = resolve_direction(
            plain or "",
            source_lang,
            target_lang,
            __user__,
            self.valves.DEFAULT_SOURCE_LANG,
            self.valves.DEFAULT_TARGET_LANG,
            active,
        )

        if not plain:
            if unreadable_files:
                names = ", ".join(unreadable_files[:3])
                return (
                    f"Error: The attached file ({names}) has no readable text yet. "
                    "Its content extraction may still be running or failed — wait a "
                    "moment and send the message again. For files, use the "
                    "'Using Entire Document' upload mode (Settings → Interface → "
                    "File → Default Upload Mode) so the full text is available."
                )
            if resolved and raw.strip():
                # Only images/tables/markup left after protection: nothing to send.
                return (
                    "Error: The content contains no translatable text (only images, "
                    "tables, binary data, or markup). Nothing was sent to the "
                    "translator."
                )
            if direction["status"] == "inactive_lang":
                return guide_text(
                    "inactive_lang", direction["detail"],
                    message_lang(current_text), active,
                )
            return guide_text("no_text", None, message_lang(current_text), active)

        if direction["status"] != "ok":
            return guide_text(
                direction["status"], direction["detail"],
                message_lang(current_text), active,
            )
        src, tgt = direction["src"], direction["tgt"]

        if split_sentences is None:
            split_sentences = len(resolved) > 250 or "\n" in resolved

        word_count = len(resolved.split())
        mode_desc = "with structure-preserving splitting" if split_sentences else "direct"
        if info["source"] == "attached file" and file_names:
            source_desc = f"file: {', '.join(file_names[:2])}"
        else:
            source_desc = info["source"] or "text"

        if __event_emitter__:
            await __event_emitter__(
                {
                    "type": "status",
                    "data": {
                        "description": f"Translating {word_count} words [{src} \u279c {tgt}] ({mode_desc}, from {source_desc})...",
                        "done": False,
                    },
                }
            )

        try:
            client = TranslationClient(
                backend_mode=self.valves.BACKEND_MODE,
                gateway_url=self.valves.GATEWAY_URL,
                vllm_url=self.valves.VLLM_URL,
                vllm_model_name=self.valves.VLLM_MODEL_NAME,
                max_new_tokens=self.valves.MAX_NEW_TOKENS,
                timeout_seconds=self.valves.TIMEOUT_SECONDS,
            )
            result = client.translate(resolved, src, tgt, split_sentences)
            # Put the protected image/table units back where the model kept
            # the placeholder tokens (before file storage and the relay);
            # with the valve on, surviving table tokens are translated
            # cell-wise first.
            result = restore_protected(
                result,
                protected,
                client=client,
                src=src,
                tgt=tgt,
                split_sentences=split_sentences,
                translate_cells=self.valves.TRANSLATE_TABLE_CELLS,
            )

            if __event_emitter__:
                await __event_emitter__(
                    {
                        "type": "status",
                        "data": {
                            "description": f"Translation complete ({word_count} words).",
                            "done": True,
                        },
                    }
                )
            is_error = result.startswith(("Error:", "Gateway Error", "vLLM Error"))
            if result and not is_error:
                if (
                    self.valves.RELAY_MAX_CHARS > 0
                    and len(result) > self.valves.RELAY_MAX_CHARS
                ):
                    # The base model must not re-emit a document-sized result.
                    name = await store_translation_file(
                        result,
                        file_names,
                        tgt,
                        __chat_id__,
                        __message_id__,
                        __event_emitter__,
                        __user__,
                    )
                    return (
                        f"Translation complete: {word_count} words, {src} to {tgt}. The full "
                        f"translation is already attached to the chat as the file '{name}' and "
                        "is visible to the user. Your reply must be a single short sentence "
                        "acknowledging that the translation is ready and attached (for "
                        "example: 'Done - the full translation is attached.'). NEVER restate, "
                        "quote, summarize, or repeat any of the translated content."
                    )
                if self.valves.ALWAYS_ATTACH_FILE:
                    # Default behaviour: the model relays the full text verbatim,
                    # and the file is attached alongside the reply.
                    await store_translation_file(
                        result,
                        file_names,
                        tgt,
                        __chat_id__,
                        __message_id__,
                        __event_emitter__,
                        __user__,
                    )
            return result

        except Exception as error:
            if __event_emitter__:
                await __event_emitter__(
                    {
                        "type": "status",
                        "data": {
                            "description": f"Translation failed: {str(error)}",
                            "done": True,
                        },
                    }
                )
            return f"Translation connection error: {str(error)}"
```

---

## 2b. Deterministic Translation Pipe (optional, `Workspace > Functions`)

The tool above works through the base model: the model decides to call it
and re-emits short results. That is the right shape for *conversational*
translation, but it keeps the base model in the loop — which is where every
relay overflow, chattiness, and input-side context error in section 8 came
from. The pipe removes that loop entirely.

A **pipe function** in OpenWebUI v0.11.3 appears in the model list as a
pseudo-model. When a user selects it, the pipe's `pipe()` handles the whole
request: it resolves the text (files, pasted text, references — the same
deterministic core as the tool), calls the TranslateGemma gateway directly,
and streams the full structured translation back as the assistant reply,
attaching it as a downloadable file. **No chat LLM is called at any point**,
so:

- the document never enters any LLM prompt (no input-side context overflow);
- nothing is ever relayed or re-emitted (no output-side overflow, no
  `max_tokens` concerns on a base model);
- there is no model to ask "full, part, or summary?" — a message to the pipe
  *is* a translation request.

**Install** (alongside the tool; both can coexist — pipe for documents,
tool+model for chat):

1. `Workspace > Functions > + New`, name it e.g. `translategemma_pipe`.
2. Type: it auto-detects the `Pipe` class. Paste the code below (identical
   to `scripts/openwebui_pipe.py`, generated by `scripts/build_deployables.py`).
3. Save. The pipe shows up in the model list; select it for document
   translation chats.

**Languages** (v1.3.0): the pipe decides the direction itself, exactly like
the tool — source auto-detected, target defaults to Persian (the product
default; every active language pair is supported in both directions, since
hybrid serving routes en→fa to the finetuned adapter and every other
direction to the stock base), direction words in English or Persian ("to
English", "به فارسی", "English to Russian", `/translate [src] [tgt] ...`,
`/translate <code> ...`) honored, and a **localized guide** as the reply
whenever the direction is missing or ambiguous, or the input needs no
translation (undetectable source, source==target, or an inactive language).
The guide is stateless: the user answers with just the target ("to Persian")
and the pipe re-resolves the same text from the file or the conversation
history — no re-paste, no re-upload.

Valves: the tool's gateway/language/timeout valves (same defaults —
`ACTIVE_LANGUAGES`, `DEFAULT_SOURCE_LANG`, `DEFAULT_TARGET_LANG`) plus
`ATTACH_FILE` (default on — the translation is always part of the reply;
the file is a convenience copy) and `TRANSLATE_TABLE_CELLS` (default off —
translate table cell content row-wise instead of restoring tables verbatim;
see Structural preservation). The pipe has no `RELAY_MAX_CHARS`: there is
no base model to protect.

and paste (identical to `scripts/openwebui_pipe.py`):

```python
"""
title: TranslateGemma Translation Pipe (Deterministic)
author: TranslateGemma Team
description: Select this pipe as the model and every message becomes a translation request. Files, pasted text, and references like "translate this" are resolved deterministically, the document never touches a chat LLM (no context overflow, no chatty replies, nothing re-emitted), the full structured translation is streamed back as the reply, and it is attached as a downloadable file. Languages: the source is auto-detected and the target defaults to Persian; every active language pair is supported in both directions (English→Persian runs on the finetuned adapter, every other direction on the stock base); the user can name the target or the pair in English or Persian ("to English", "به فارسی", "English to Russian") and the pipe guides them — in their language — whenever the direction is missing, ambiguous, or the language is not active.
version: 1.3.0
license: MIT
requirements: requests, pydantic
"""
"""Shared core for the OpenWebUI translation front ends.

This module holds everything the OpenWebUI *tool* and the *pipe* have in
common: deterministic source resolution (files, context blocks, message
text, history — never the system prompt), OCR artifact sanitization, the
gateway/vLLM call, and the downloadable-file delivery (OpenWebUI file
storage + chat attachment). It is the canonical implementation; the two
deployables are single self-contained files (OpenWebUI execs them as
standalone modules, so they cannot import this file) and are generated by
scripts/build_deployables.py, which inlines this source into each front end.

Imports `requests` at module level (a declared requirement of both
deployables) and only touches `open_webui.*` lazily inside functions, so it
also runs in a plain test environment.
"""

import asyncio
import base64
import os
import re

import requests

__all__ = [
    "TEXT_LIKE_EXT",
    "TranslationClient",
    "DEFAULT_ACTIVE_LANGUAGES",
    "attached_file_ids",
    "context_blocks",
    "current_remainder",
    "detect_language",
    "directive_from_message",
    "file_text",
    "file_text_by_id",
    "guide_text",
    "is_pure_directive",
    "is_referential",
    "last_user_message",
    "message_lang",
    "msg_text",
    "parse_active_languages",
    "parse_command",
    "parse_direction",
    "resolve_direction",
    "resolve_source",
    "restore_protected",
    "sanitize_document",
    "store_translation_file",
    "strip_protected_tokens",
    "translate_table_cells",
    "strip_wrappers",
    "translation_relay_indices",
    "upload_translation_file",
]

TEXT_LIKE_EXT = (
    ".md", ".markdown", ".txt", ".text", ".csv", ".tsv", ".json", ".html",
    ".htm", ".xml", ".rst", ".yaml", ".yml", ".ini", ".log",
)
_MAX_RAW_READ_BYTES = 20 * 1024 * 1024

# Structural protection. Images and tables embedded in a document (OCR
# markdown from pymupdf4llm/docling, HTML <img> and <table>) must survive
# the translation in place: the model would mangle an image tag (translate
# the alt text) or flatten a table into a run-on line (measured 2026-09-18
# on the live gateway: a 5-column markdown table came back as ONE line,
# "10^(20)" mangled to "10 20"). Each unit is swapped for a short
# placeholder token the translator passes through, and the original text is
# restored into the translated document afterwards (restore_protected).
# Tables come back verbatim — cell text stays in the source language, which
# is conventional for scientific tables. A base64 data-URI payload in an
# image therefore never reaches the model (sent raw it is "translated" into
# garbage and blows the token count up until the relay overflows the base
# model's context) — but it is no longer discarded either: it comes back in
# the output.
_MD_IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_HTML_IMG_RE = re.compile(r"<img\b[^>]*>", re.IGNORECASE)
# Markdown table: a run of >=2 lines that all start with | and whose first
# two lines contain the |---| separator row. Runs inside code fences are
# code, not tables. HTML <table> blocks are protected whole (the tag
# stripping below would otherwise keep the cell text and lose the layout).
_HTML_TABLE_RE = re.compile(r"<table\b.*?</table>", re.IGNORECASE | re.DOTALL)
_TABLE_ROW_RE = re.compile(r"^\s*\|.*\|\s*$")
_TABLE_SEP_RE = re.compile(r"^\s*\|(?:\s*:?-+:?\s*\|)+\s*$")
_TABLE_FENCE_RE = re.compile(r"^\s*(```|~~~)")
# Non-translatable payloads that are NOT protected units: raw base64 blobs
# outside an image tag, HTML comments, and the other HTML tags (their inner
# text is translatable). The payload class is single-line on purpose:
# base64 and text share an alphabet, so allowing whitespace here makes a
# raw blob swallow the following line of ordinary text. (A data URI wrapped
# across lines inside a markdown image tag is protected by _MD_IMAGE_RE
# before this regex ever runs.)
_DATA_URI_RE = re.compile(r"data:[A-Za-z0-9/+.=-]+;base64,[A-Za-z0-9+/=]+")
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_HTML_TAG_RE = re.compile(r"</?[A-Za-z][^>]*>")
_BLANK_RUN_RE = re.compile(r"\n{3,}")
# Collapse the space runs left where tags/blobs were stripped, without
# touching line-start indentation (code blocks).
_SPACE_RUN_RE = re.compile(r"(?<=\S)[ \t]{2,}(?=\S)")

_REFERENTIAL = {
    "",
    "this",
    "that",
    "it",
    "these",
    "those",
    "above",
    "the above",
    "the above message",
    "the above text",
    "the text",
    "this text",
    "that text",
    "previous",
    "previous message",
    "this file",
    "that file",
    "the file",
    "attached file",
    "the document",
    "this document",
    "translate",
    "translate this",
    "translate that",
    "translate it",
    "translate the above",
    "translate the above message",
    "translate the above text",
    "translate the text",
    "translate this text",
    "translate previous",
    "translate previous message",
    "translate this file",
    "translate that file",
    "translate the file",
    "translate file",
    "translate the document",
    "translate this document",
    "ترجمه",
    "ترجمه کن",
    "این را ترجمه کن",
    "متن بالا را ترجمه کن",
    "بالا را ترجمه کن",
    "این متن را ترجمه کن",
    "این فایل را ترجمه کن",
    "فایل را ترجمه کن",
    "متن را ترجمه کن",
    "متن بالا",
}

_REFERENCE_PREFIXES = (
    "translate this",
    "translate that",
    "translate the above",
    "translate the text",
    "translate file",
    "translate the file",
    "translate the document",
    "translate previous",
    "translate attached",
)

_INSTRUCTION_LINE_RE = re.compile(
    r"^(please\s+)?(translate|convert|translate the following|traduis|übersetze|ترجمه)",
    re.IGNORECASE,
)


# ------------------------------------------------------------ message utils


def msg_text(message: dict) -> str:
    """Message content as text, for both plain strings and content-part lists."""
    content = message.get("content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            str(part.get("text") or "")
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        ]
        return "\n".join(parts)
    return ""


def last_user_message(messages) -> tuple:
    """(index, text) of the most recent user message, or (-1, '')."""
    if not messages:
        return -1, ""
    for i in range(len(messages) - 1, -1, -1):
        msg = messages[i]
        if isinstance(msg, dict) and msg.get("role") == "user":
            return i, msg_text(msg)
    return -1, ""


def context_blocks(text: str) -> list:
    """All OpenWebUI RAG context blocks in `text`, inner <source> tags stripped."""
    blocks = []
    for m in re.finditer(r"<context>(.*?)</context>", text or "", re.DOTALL):
        inner = re.sub(r"</?source[^>]*>", "", m.group(1))
        inner = inner.strip()
        if inner:
            blocks.append(inner)
    return blocks


def strip_wrappers(text: str) -> str:
    """Remove file-tag wrappers an LLM may have copied verbatim into `text`."""
    text = re.sub(r"<attached_files>.*?</attached_files>", "", text or "", flags=re.DOTALL)
    text = re.sub(r"<knowledge>.*?</knowledge>", "", text, flags=re.DOTALL)
    return text.strip()


def attached_file_ids(text: str) -> list:
    ids = []
    for m in re.finditer(r"<file\b[^>]*?/?>", text or ""):
        idm = re.search(r'id="([^"]+)"', m.group(0))
        if idm:
            ids.append(idm.group(1))
    return ids


def is_referential(text: str) -> bool:
    clean = (text or "").strip().lower()
    if clean in _REFERENTIAL:
        return True
    # Prefix matches count only for short phrases: an explicitly passed
    # long argument is content, even one starting with "translate this".
    return any(clean.startswith(prefix) for prefix in _REFERENCE_PREFIXES) and len(clean) < 30


def _code_token(token: str):
    """Map a command token to a language code: known codes and names map to
    their code, region-form codes ('pt-br') pass through as-is (the active
    set rejects them with a guide later), content words map to None."""
    t = (token or "").lower()
    if not t:
        return None
    if t in _NAME_TO_CODE:
        return _NAME_TO_CODE[t]
    if re.fullmatch(r"[a-z]{2,3}-[a-z0-9]{1,8}", t):
        return t
    return None


def _is_bare_code(token: str) -> bool:
    """True for short ISO-style codes ('fa', 'pt-br') — never for full names
    or content words. Only such codes may stand bare as the one-slot command
    form ('/translate fa <text>'), so 'chinese food recipes' is never
    swallowed as a target; names may still appear in the pair form."""
    t = (token or "").lower()
    if re.fullmatch(r"[a-z]{2,3}(?:-[a-z0-9]{1,8})?", t) is None:
        return False
    return _code_token(token) is not None


def parse_command(text: str) -> tuple:
    """Split a /translate command into (body, source_lang, target_lang).

    Forms:
      /translate <src->|src:|src tgt> <body>   explicit pair (codes or names)
      /translate <code> <body>                 one ISO code = the target only
      /translate <body>                        languages resolved automatically
    Only known languages count as language slots, so content that merely
    starts with a word like "chinese" is never mistaken for a pair.
    """
    clean = (text or "").strip()
    if not clean.lower().startswith("/translate"):
        return clean, None, None
    rest = clean[len("/translate"):].strip()
    if not rest:
        return "", None, None
    m = re.match(
        r"^(?P<src>[A-Za-z]{2,8}(?:-[A-Za-z0-9]+)?)\s*(?:->|→|:)\s*"
        r"(?P<tgt>[A-Za-z0-9]{2,8}(?:-[A-Za-z0-9]+)?)\s+(?P<body>.+)$",
        rest,
        re.DOTALL | re.IGNORECASE,
    )
    if m:
        return m.group("body").strip(), m.group("src").lower(), m.group("tgt").lower()
    tokens = rest.split(None, 2)
    c1 = _code_token(tokens[0])
    if len(tokens) >= 2:
        c2 = _code_token(tokens[1])
        if c1 and c2:
            body = tokens[2].strip() if len(tokens) > 2 else ""
            return body, c1, c2
        if _is_bare_code(tokens[0]) and c2 is None:
            return rest[len(tokens[0]):].strip(), None, c1
    elif c1:
        return "", None, c1
    return rest, None, None


def current_remainder(current_text: str, reference: str) -> str:
    """Text carried by the current user message beyond the reference/instruction."""
    t = current_text or ""
    t = re.sub(r"<attached_files>.*?</attached_files>", "", t, flags=re.DOTALL)
    t = re.sub(r"<context>.*?</context>", "", t, flags=re.DOTALL)
    t = re.sub(r"<knowledge>.*?</knowledge>", "", t, flags=re.DOTALL)

    kept = []
    for line in t.splitlines():
        s = line.strip()
        if (
            not kept
            and s
            and len(s) < 120
            and _INSTRUCTION_LINE_RE.match(s)
        ):
            continue
        kept.append(line)
    t = "\n".join(kept).strip()

    ref = (reference or "").strip()
    if ref and t == ref:
        t = ""
    elif ref and ref.isascii() and len(t) > len(ref):
        # trailing "translate this" style addendum (ASCII refs only:
        # whitespace token boundaries do not exist in e.g. Persian)
        t = re.sub(re.escape(ref) + r"[\s,:：]*$", "", t, flags=re.IGNORECASE).strip()

    if not t or is_referential(t):
        return ""
    return t if len(t) >= 8 else ""


def translation_relay_indices(messages: list) -> set:
    """Indices of assistant messages that merely relay a `translate` tool result.

    Those are translations, not sources: falling back onto them would
    translate the previous translation.
    """
    translate_call_ids = set()
    for msg in messages:
        if not isinstance(msg, dict) or msg.get("role") != "assistant":
            continue
        for tc in msg.get("tool_calls") or []:
            fn = (tc.get("function") or {}).get("name", "")
            if fn == "translate" and tc.get("id"):
                translate_call_ids.add(tc.get("id"))
    if not translate_call_ids:
        return set()
    relays = set()
    for i, msg in enumerate(messages):
        if isinstance(msg, dict) and msg.get("role") == "tool" and msg.get("tool_call_id") in translate_call_ids:
            for j in range(i + 1, len(messages)):
                if messages[j].get("role") == "assistant":
                    relays.add(j)
                    break
    return relays


# ------------------------------------------------------------------ resolve


def resolve_from_messages(
    clean: str,
    messages,
    current_idx: int,
    current_text: str,
    attached_text: str,
    include_assistant_history: bool = True,
) -> tuple:
    """Deterministic resolution of the text to translate.

    Returns (text, source) where source labels where the text came from.
    Order: current message context block -> attached-file text ->
    current message remainder -> earlier context blocks -> last
    substantive history message. Never returns the system prompt, tool
    results, or a prior `translate` relay as a source.

    `include_assistant_history=False` (the pipe's mode): the history
    fallback then only scans earlier USER messages. Pipe replies are plain
    assistant messages with no tool-call marker to identify them, so
    including assistant text would let "translate this" latch onto the
    previous translation and re-translate it.
    """
    if messages:
        ctx = context_blocks(current_text)
        if ctx:
            return ctx[-1], "document context"

    if attached_text.strip():
        return attached_text.strip(), "attached file"

    remainder = current_remainder(current_text, clean)
    if remainder:
        return remainder, "message text"

    if messages:
        limit = current_idx if current_idx >= 0 else len(messages)
        earlier = []
        for msg in messages[:limit]:
            if isinstance(msg, dict) and msg.get("role") == "user":
                earlier.extend(context_blocks(msg_text(msg)))
        if earlier:
            return earlier[-1], "earlier document"

        relays = translation_relay_indices(messages)
        for i in range(len(messages) - 1, -1, -1):
            msg = messages[i]
            if not isinstance(msg, dict):
                continue
            if i == current_idx or i in relays:
                continue
            role = msg.get("role")
            # System/developer prompts are instructions, not sources:
            # falling back onto one is how a chat ends up "translating"
            # the system prompt.
            if role in ("system", "developer", "function", "tool"):
                continue
            if role == "assistant" and (
                not include_assistant_history or msg.get("tool_calls")
            ):
                continue
            content = msg_text(msg).strip()
            content = re.sub(
                r"<attached_files>.*?</attached_files>", "", content, flags=re.DOTALL
            ).strip()
            content = re.sub(
                r"<context>.*?</context>", "", content, flags=re.DOTALL
            ).strip()
            if not content:
                continue
            if content.startswith("/translate"):
                continue
            # Referential-only messages ("translate this") carry no source;
            # messages that carry a source alongside the reference do.
            remainder = current_remainder(content, "")
            if not remainder:
                continue
            return remainder, "conversation history"
    return "", ""


async def resolve_source(
    text_arg: str,
    messages,
    files,
    include_assistant_history: bool = True,
    directive=None,
) -> dict:
    """The full source-resolution pipeline shared by the tool and the pipe.

    `text_arg` is the tool's `text` argument, or "" for the pipe (which
    always resolves from the conversation itself). `directive` is the
    (src, tgt, span) triple from directive_from_message — explicit language
    words the current message carries outside any /translate command. A
    message that is nothing but a directive ("to English", "به فارسی")
    carries no text of its own: its source resolves from the attached file
    or the history, never from the directive itself.

    Returns a dict with 'text', 'source', 'file_names', 'unreadable_files',
    'cmd_src', 'cmd_tgt'.
    """
    # 1. Attached files on the CURRENT message (full text, no viewer caps).
    file_parts = []
    file_names = []
    unreadable_files = []
    for item in files or []:
        if not isinstance(item, dict):
            continue
        if item.get("type") is not None and item.get("type") not in ("file", "doc", "text", "note"):
            continue
        ft = await file_text(item)
        label = str(item.get("name") or item.get("id") or "attached file")
        if ft and ft.strip():
            file_parts.append(ft.strip())
            file_names.append(label)
        else:
            unreadable_files.append(label)
    attached_text = "\n\n".join(file_parts)

    # 2. Parse /translate command for language overrides.
    clean, cmd_src, cmd_tgt = parse_command(text_arg)

    current_idx, current_text = last_user_message(messages)
    pure_directive = directive is not None and is_pure_directive(current_text, directive)

    # 3. Resolve the text. An explicit non-referential `text` wins, unless
    #    it is the model dumping the whole message (then mine the context).
    if not is_referential(clean) and clean:
        ctx = context_blocks(clean)
        clean = strip_wrappers(clean)
        resolved = ctx[-1] if ctx else clean
        source = "document context" if ctx else "provided text"
        if not ctx:
            # Prompt-modal templates wrap the text in a short instruction
            # line; strip it only when the body is blank-line-separated,
            # so a real sentence that happens to start with "translate"
            # is never touched.
            m = re.match(r"^([^\n]{0,119})\n\n(.+)$", resolved, re.DOTALL)
            if m and _INSTRUCTION_LINE_RE.match(m.group(1).strip()):
                resolved = m.group(2)
        if not resolved.strip() and attached_text.strip():
            resolved, source = attached_text, "attached file"
        if directive is not None and is_pure_directive(resolved, directive):
            # The caller handed over the directive itself as text (the base
            # model passed "to English" in `text`): the real source is the
            # attached file, the current message (directive words removed),
            # or the history. User-only history: the message being answered
            # is a guide reply (a plain assistant message with no tool-call
            # marker), which must not become a source.
            current_for_text = current_text
            span = directive[2] if len(directive) > 2 else None
            if span and span in current_for_text:
                current_for_text = current_for_text.replace(span, "", 1)
            resolved, source = resolve_from_messages(
                "",
                messages,
                current_idx,
                current_for_text,
                attached_text,
                include_assistant_history=False,
            )
    else:
        # attached-file ids referenced in the current message
        if not attached_text.strip():
            ids = attached_file_ids(current_text)
            fetched = []
            for fid in ids:
                t = await file_text_by_id(fid)
                if t and t.strip():
                    fetched.append(t.strip())
                else:
                    unreadable_files.append(fid)
            if fetched:
                attached_text = "\n\n".join(fetched)
        if pure_directive:
            current_text = ""
            # A directive follow-up answers a guide reply (plain assistant
            # message, no tool-call marker): the source is the last USER
            # content, never an assistant message in either mode.
            include_assistant_history = False
        resolved, source = resolve_from_messages(
            clean,
            messages,
            current_idx,
            current_text,
            attached_text,
            include_assistant_history=include_assistant_history,
        )

    return {
        "text": (resolved or "").strip(),
        "source": source,
        "file_names": file_names,
        "unreadable_files": unreadable_files,
        "cmd_src": cmd_src,
        "cmd_tgt": cmd_tgt,
    }


# --------------------------------------------------------------- sanitise


def _protect_block(text: str, kind: str, protected: list) -> str:
    """Swap one matched unit (an image tag or a table block) for its
    placeholder token. ``protected`` is the shared, document-ordered list
    of ``{"token", "tag"}`` dicts that the restore pass reads; the kind
    (IMG/TBL) is only carried by the token label."""
    token = f"[[{kind}:{len(protected) + 1}]]"
    protected.append({"token": token, "tag": text})
    return token


def _protect_tables(text: str, protected: list) -> str:
    """Swap markdown table blocks for ``[[TBL:n]]`` tokens, fence-aware.

    A table is a run of >=2 lines that all start with ``|`` and whose first
    two lines contain the ``|---|`` separator row. Runs inside code fences
    are code, not tables, and are left alone.
    """
    lines = text.split("\n")
    out: list[str] = []
    in_fence = False
    fence = ""
    i = 0
    while i < len(lines):
        line = lines[i]
        fence_match = _TABLE_FENCE_RE.match(line)
        if fence_match:
            marker = fence_match.group(1)
            if in_fence:
                if marker == fence:
                    in_fence = False
                    fence = ""
            else:
                in_fence = True
                fence = marker
            out.append(line)
            i += 1
            continue
        if not in_fence and _TABLE_ROW_RE.match(line):
            j = i + 1
            while j < len(lines) and _TABLE_ROW_RE.match(lines[j]):
                j += 1
            block = lines[i:j]
            if len(block) >= 2 and any(_TABLE_SEP_RE.match(row) for row in block[:2]):
                out.append(_protect_block("\n".join(block), "TBL", protected))
                i = j
                continue
        out.append(line)
        i += 1
    return "\n".join(out)


def sanitize_document(text: str) -> tuple:
    """Remove non-translatable artifacts from a document before translation.

    Structural units — images (markdown ``![alt](src)`` with any src, HTML
    ``<img>`` tags) and tables (markdown ``|``-row blocks, HTML ``<table>``
    blocks) — are protected, not removed: each is swapped for a short
    placeholder token (``[[IMG:n]]`` / ``[[TBL:n]]``) that the MT model
    passes through, so the original text is restored into the translated
    document by restore_protected. A base64 data-URI payload in an image
    therefore never reaches the model (sent raw it is "translated" into
    garbage and blows the token count up until the relay overflows the base
    model's context) — and it is no longer discarded either. Everything
    else non-translatable (raw base64 outside image tags, HTML comments,
    other HTML tags keeping their inner text) is stripped as before.
    Collapses blank runs.

    Returns ``(clean_text, protected)`` where ``protected`` is a list of
    ``{"token", "tag"}`` dicts in document order. ``clean_text`` may be
    tokens only (input that was only images/tables/binary) — use
    strip_protected_tokens for the "no translatable text" check.
    """
    if not text:
        return "", []
    protected: list = []
    # Tables first: an image inside a table cell is protected with the
    # table, not as a standalone token.
    text = _HTML_TABLE_RE.sub(lambda m: _protect_block(m.group(0), "TBL", protected), text)
    text = _protect_tables(text, protected)
    text = _MD_IMAGE_RE.sub(lambda m: _protect_block(m.group(0), "IMG", protected), text)
    text = _HTML_IMG_RE.sub(lambda m: _protect_block(m.group(0), "IMG", protected), text)
    text = _DATA_URI_RE.sub(" ", text)
    text = _HTML_COMMENT_RE.sub(" ", text)
    text = _HTML_TAG_RE.sub(" ", text)
    text = _BLANK_RUN_RE.sub("\n\n", text)
    text = _SPACE_RUN_RE.sub(" ", text)
    return text.strip(), protected


def strip_protected_tokens(text: str, protected) -> str:
    """The translatable text of a sanitized document: image/table
    placeholders blanked out. Used for the "no translatable text" check and
    for language detection (image URLs, alt text, and table cell content
    must not pollute the script census).
    """
    if not text:
        return ""
    for item in protected:
        text = text.replace(item["token"], " ")
    return text.strip()


# A table row that contains translatable letters (not just numbers, units,
# citations, or bold markers): rows without are kept verbatim and never
# sent to the model.
_ROW_TEXT_RE = re.compile(r"[A-Za-z\u00C0-\u024F\u0400-\u04FF\u0590-\u05FF\u0600-\u06FF]")
# The failure strings TranslationClient.translate returns instead of a
# translation.
_CLIENT_ERROR_PREFIXES = ("Error", "Gateway", "vLLM", "No translation")


def translate_table_cells(table: str, client, src: str, tgt: str, split_sentences: bool) -> str:
    """Translate the rows of a protected table through the gateway.

    Sending a whole table in one prompt is exactly what the model flattens
    into a run-on line, so the rows go in ONE call joined by blank lines:
    the gateway translates each row as its own short segment and rejoins
    with the original separators (its structure-preserving contract). The
    separator row and rows without translatable text (numbers, units,
    citations) are kept verbatim and never sent. A row whose pipe count
    changes (the model mangled its structure) falls back to the original
    row; a response whose row count does not match keeps the whole table
    verbatim. Any failure returns the table unchanged — cell translation
    must never lose the table.
    """
    lines = table.split("\n")
    send_idx = [
        i for i, line in enumerate(lines)
        if not _TABLE_SEP_RE.match(line) and _ROW_TEXT_RE.search(line)
    ]
    if not send_idx:
        return table
    try:
        translated_all = client.translate(
            "\n\n".join(lines[i] for i in send_idx), src, tgt, split_sentences
        )
    except Exception:
        return table
    if translated_all.startswith(_CLIENT_ERROR_PREFIXES):
        return table
    translated_rows = translated_all.split("\n\n")
    if len(translated_rows) != len(send_idx):
        return table
    out = list(lines)
    for pos, idx in enumerate(send_idx):
        row = translated_rows[pos].strip()
        if row and row.count("|") == lines[idx].count("|"):
            out[idx] = row
    return "\n".join(out)


# The model sometimes localizes a token's INSIDE while keeping the double
# brackets and the number (measured 2026-09-18 on the live hybrid gateway,
# en->fa, long document: "[[IMG:1]]" came back as "[[ تصویر : 1 ]]" —
# "IMG" translated, spaces added around the colon). Digits may be
# easternized elsewhere in the text, so normalize them when matching.
_PROTECTED_LOOSE_RE = re.compile(r"\[\[\s*([^\[\]]{0,32}?)\s*\]\]")
_EASTERN_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢۳۴۵۶۷۸۹", "01234567890123456789")


def restore_protected(
    text: str,
    protected,
    client=None,
    src=None,
    tgt=None,
    split_sentences: bool = True,
    translate_cells: bool = False,
) -> str:
    """Put protected image/table units back into the translated document.

    Two passes: the exact token first, then a number-anchored loose pass
    that recovers tokens the model localized (word translated, punctuation
    spaced, digits easternized) — a double-bracket group is matched by the
    first number inside it. A token the model dropped entirely is skipped —
    the unit is lost rather than misplaced.

    With ``translate_cells=True`` and a ``client``, each table token that
    survived EXACTLY is first translated cell-wise via
    translate_table_cells (localized tokens fall back to the verbatim
    table, and a failed cell call never loses the table).
    """
    if not text or not protected:
        return text
    items = []
    for item in protected:
        tag = item["tag"]
        if (
            translate_cells
            and client is not None
            and item["token"].startswith("[[TBL:")
            and item["token"] in text
        ):
            tag = translate_table_cells(tag, client, src, tgt, split_sentences)
        items.append({"token": item["token"], "tag": tag})
    for item in items:
        text = text.replace(item["token"], item["tag"])
    by_number = {str(i + 1): item["tag"] for i, item in enumerate(items)}
    if not by_number:
        return text

    def _loose(match):
        digits = re.search(r"\d+", match.group(1).translate(_EASTERN_DIGITS))
        if digits and digits.group(0) in by_number:
            # pop: a number is restored at most once (the model may echo a
            # token twice; the second occurrence stays literal).
            return by_number.pop(digits.group(0))
        return match.group(0)

    return _PROTECTED_LOOSE_RE.sub(_loose, text)


# ------------------------------------------------------------ file text


async def file_record(file_id: str):
    try:
        from open_webui.models.files import Files

        return await Files.get_file_by_id(str(file_id))
    except Exception:
        return None


def _read_bytes(path: str) -> bytes:
    with open(path, "rb") as f:
        return f.read()


async def raw_disk_text(record) -> str:
    """Naive text read for text-like files whose extraction is pending or failed.

    The raw upload bytes are on disk as soon as the upload completes, so
    this keeps .md/.txt usable even when the extraction pipeline has not
    written ``data.content`` yet (or failed on it). Binary formats are
    left alone: guessing at a PDF byte stream is worse than an honest error.
    """
    try:
        name = str(getattr(record, "filename", "") or "")
        meta = getattr(record, "meta", None)
        content_type = str(meta.get("content_type") or "") if isinstance(meta, dict) else ""
        text_like = name.lower().endswith(TEXT_LIKE_EXT) or "text/" in content_type
        if not text_like:
            return ""
        rel_path = getattr(record, "path", None)
        if not rel_path:
            return ""
        from open_webui.storage.provider import Storage

        abs_path = await asyncio.to_thread(Storage.get_file, rel_path)
        if not abs_path or not os.path.isfile(abs_path):
            return ""
        if os.path.getsize(abs_path) > _MAX_RAW_READ_BYTES:
            return ""
        raw = await asyncio.to_thread(_read_bytes, abs_path)
        for enc in ("utf-8-sig", "utf-8", "latin-1"):
            try:
                text = raw.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        else:
            return ""
        if "\x00" in text[:4096]:
            return ""
        return text.strip()
    except Exception:
        return ""


def record_content(record) -> str:
    if record is not None:
        data = getattr(record, "data", None)
        if isinstance(data, dict) and data.get("content"):
            return str(data["content"])
    return ""


async def file_text(item: dict) -> str:
    """Full extracted text of one attached-file item, no viewer char caps."""
    if not isinstance(item, dict):
        return ""
    file_obj = item.get("file")
    if isinstance(file_obj, dict):
        data = file_obj.get("data")
        if isinstance(data, dict) and data.get("content"):
            return str(data["content"])
    file_id = item.get("id") or item.get("url")
    if not file_id or str(file_id).startswith(("http://", "https://", "data:")):
        return ""
    record = await file_record(str(file_id))
    content = record_content(record)
    if content:
        return content
    return await raw_disk_text(record)


async def file_text_by_id(file_id: str) -> str:
    record = await file_record(file_id)
    content = record_content(record)
    if content:
        return content
    return await raw_disk_text(record)


# ------------------------------------------------------------- languages

# The languages this deployment offers. The front ends expose this as the
# ACTIVE_LANGUAGES valve; anything outside the set is rejected with a guide
# that names the language the user asked for.
DEFAULT_ACTIVE_LANGUAGES = ("en", "fa", "ru", "zh")

_LANG_DISPLAY = {
    "en": "English",
    "fa": "Persian",
    "ru": "Russian",
    "zh": "Chinese",
    "de": "German",
    "fr": "French",
    "tr": "Turkish",
    "ar": "Arabic",
    "es": "Spanish",
    "it": "Italian",
    "ja": "Japanese",
    "ko": "Korean",
    "uk": "Ukrainian",
    "hi": "Hindi",
    "id": "Indonesian",
    "ur": "Urdu",
    "az": "Azerbaijani",
    "nl": "Dutch",
    "pl": "Polish",
    "pt": "Portuguese",
}

_LANG_DISPLAY_FA = {
    "en": "انگلیسی",
    "fa": "فارسی",
    "ru": "روسی",
    "zh": "چینی",
    "de": "آلمانی",
    "fr": "فرانسه",
    "tr": "ترکی",
    "ar": "عربی",
    "es": "اسپانیایی",
    "it": "ایتالیایی",
    "ja": "ژاپنی",
    "ko": "کره‌ای",
    "uk": "اوکراینی",
    "hi": "هندی",
    "id": "اندونزیایی",
    "ur": "اردو",
    "az": "آذربایجانی",
    "nl": "هلندی",
    "pl": "پولیش",
    "pt": "پرتغالی",
}

# User-facing names per language: active languages plus common inactive ones.
# The inactive aliases exist so a guide can name the language the user actually
# asked for ("German is not active here") instead of saying "unknown language".
_LANG_ALIASES = {
    "en": ("english", "انگلیسی", "انگليسي", "en"),
    "fa": ("persian", "farsi", "فارسی", "فارسي", "fa"),
    "ru": ("russian", "روسی", "روسي", "ru"),
    "zh": ("chinese", "mandarin", "چینی", "چيني", "中文", "中文", "zh"),
    "de": ("german", "آلمانی", "المانی", "de"),
    "fr": ("french", "فرانسه", "فرانسوی", "fr"),
    "tr": ("turkish", "ترکی", "tr"),
    "ar": ("arabic", "عربی", "ar"),
    "es": ("spanish", "اسپانیایی", "es"),
    "it": ("italian", "ایتالیایی", "it"),
    "ja": ("japanese", "ژاپنی", "ja"),
    "ko": ("korean", "کره‌ای", "کره ای", "ko"),
    "uk": ("ukrainian", "اوکراینی", "uk"),
    "hi": ("hindi", "هندی", "hi"),
    "id": ("indonesian", "اندونزیایی", "id"),
    "ur": ("urdu", "اردو", "ur"),
    "az": ("azerbaijani", "آذربایجانی", "az"),
    "nl": ("dutch", "هلندی", "nl"),
    "pl": ("polish", "پولیش", "pl"),
    "pt": ("portuguese", "پرتغالی", "pt"),
}

_NAME_TO_CODE = {}
for _code, _aliases in _LANG_ALIASES.items():
    _NAME_TO_CODE[_code] = _code
    for _alias in _aliases:
        _NAME_TO_CODE[_alias] = _code
        _NAME_TO_CODE[_alias.lower()] = _code

_SCRIPT_LETTER = r"A-Za-z0-9\u0600-\u06FF\u0400-\u04FF\u4E00-\u9FFF"


def _alias_pattern(alias: str) -> str:
    """One alias with script-aware boundaries so 'fa' never matches inside
    'failed' and 'فارسی' never inside a longer Persian word."""
    if alias.isascii():
        return rf"(?<![A-Za-z0-9]){re.escape(alias)}(?![A-Za-z0-9])"
    return rf"(?<![{_SCRIPT_LETTER}]){re.escape(alias)}(?![{_SCRIPT_LETTER}])"


def _name_alt() -> str:
    """Non-capturing alternation of every language alias; the enclosing
    (?P<src>/ (?P<tgt> group in each regex does the capturing."""
    return "(?:" + "|".join(
        _alias_pattern(alias) for aliases in _LANG_ALIASES.values() for alias in aliases
    ) + ")"


# "English to Persian", "en->fa", "en: fa", "از انگلیسی به فارسی"
_PAIR_DIR_RE = re.compile(
    rf"(?P<src>{_name_alt()})\s*(?:->|→|:|ـ>|\bto\b|\binto\b|به)\s*(?:زبان\s+)?(?P<tgt>{_name_alt()})",
    re.IGNORECASE,
)
# "to English", "to en", "به فارسی", "به زبان انگلیسی"
_TGT_DIR_RE = re.compile(
    rf"(?:\bto\b|\binto\b|(?<![{_SCRIPT_LETTER}])به)\s*(?:زبان\s+)?(?P<tgt>{_name_alt()})",
    re.IGNORECASE,
)
# "from English", "از فارسی", "ازِ فارسی"
_SRC_DIR_RE = re.compile(
    rf"(?:\bfrom\b|(?<![{_SCRIPT_LETTER}])از(?:\u064e)?)\s*(?:زبان\s+)?(?P<src>{_name_alt()})",
    re.IGNORECASE,
)


def _code_of(name_text: str) -> str:
    return _NAME_TO_CODE.get(name_text) or _NAME_TO_CODE.get((name_text or "").lower(), "")


def parse_active_languages(spec) -> set:
    """'en,fa,ru,zh' -> {'en','fa','ru','zh'}. Unknown codes are kept: a
    deployment may enable a language whose name the core does not know."""
    if not spec:
        return set(DEFAULT_ACTIVE_LANGUAGES)
    codes = {
        c.strip().lower()
        for c in str(spec).replace(";", ",").split(",")
        if c.strip()
    }
    return codes or set(DEFAULT_ACTIVE_LANGUAGES)


def detect_language(text: str, active) -> str:
    """Script census of `text` -> one active language code, or "unknown".

    The active languages each write in a distinct Unicode block (Latin,
    Arabic, Cyrillic, CJK), so no NLP model is needed: count the characters
    per script; the dominant script wins, run length breaking near-ties.
    Count (not run length) is primary because a Persian document peppered
    with English technical terms still has far more Persian characters —
    "transformer" (11) would otherwise out-run a 7-letter Persian word.
    URLs are stripped first — a long ASCII link must not skew the census.
    """
    if not text:
        return "unknown"
    t = re.sub(r"\bhttps?://\S+|\bwww\.\S+", " ", text)
    stats = {}
    prev = None
    run = 0
    for ch in t:
        s = _script_of(ch)
        if s is None:
            prev, run = None, 0
            continue
        if s == prev:
            run += 1
        else:
            prev, run = s, 1
        count, longest = stats.get(s, (0, 0))
        stats[s] = (count + 1, max(longest, run))
    best = None
    for script, (count, longest) in stats.items():
        if script not in active:
            continue
        key = (count, longest)
        if best is None or key > best[0]:
            best = (key, script)
    return best[1] if best else "unknown"


def _script_of(char: str):
    cp = ord(char)
    if (
        0x4E00 <= cp <= 0x9FFF
        or 0x3400 <= cp <= 0x4DBF
        or 0x20000 <= cp <= 0x2A6DF
        or 0xF900 <= cp <= 0xFAFF
    ):
        return "zh"
    if 0x0400 <= cp <= 0x04FF:
        return "ru"
    # Arabic block incl. Arabic-Indic digits ٠-٩ / ۰-۹ and the ZWNJ that
    # Persian spelling requires — both are strong Persian markers.
    if (
        0x0600 <= cp <= 0x06FF
        or 0x0750 <= cp <= 0x077F
        or 0x08A0 <= cp <= 0x08FF
        or 0xFB50 <= cp <= 0xFDFF
        or 0xFE70 <= cp <= 0xFEFF
        or cp == 0x200C
    ):
        return "fa"
    if 0x41 <= cp <= 0x5A or 0x61 <= cp <= 0x7A or 0xC0 <= cp <= 0xFF:
        return "en"
    return None


def parse_direction(text: str, active) -> dict:
    """Explicit source/target stated in an instruction line.

    Returns {"src": code|None, "tgt": code|None, "span": str|None} where
    `span` is the matched raw text (used to tell a pure-directive message
    from content that merely contains "to English"). Languages outside
    `active` are returned as-is — the front ends reject them with a guide
    that names the language.
    """
    t = (text or "").strip()
    if not t:
        return {"src": None, "tgt": None, "span": None}
    src = tgt = None
    spans = []
    m = _PAIR_DIR_RE.search(t)
    if m:
        src = _code_of(m.group("src"))
        tgt = _code_of(m.group("tgt"))
        spans.append((m.start(), m.end()))
    else:
        ms = _SRC_DIR_RE.search(t)
        mt = _TGT_DIR_RE.search(t)
        if ms:
            src = _code_of(ms.group("src"))
            spans.append((ms.start(), ms.end()))
        if mt:
            tgt = _code_of(mt.group("tgt"))
            spans.append((mt.start(), mt.end()))
    if not spans:
        return {"src": None, "tgt": None, "span": None}
    start, end = min(s for s, _ in spans), max(e for _, e in spans)
    return {"src": src, "tgt": tgt, "span": t[start:end]}


def directive_from_message(text: str, active) -> tuple:
    """Language directive the current user message carries, as
    (src, tgt, span) — or (None, None, None).

    Only instruction-like text is parsed, so a document that contains the
    phrase "to English" is never hijacked:
      - single short line (<120 chars): the whole line;
      - multi-line message: only the first line, and only when it looks
        like an instruction line (translate / ترجمه / ...).
    """
    t = strip_wrappers(text or "").strip()
    if not t:
        return None, None, None
    if "\n" in t:
        first = t.split("\n", 1)[0].strip()
        if first and len(first) < 120 and _INSTRUCTION_LINE_RE.match(first):
            d = parse_direction(first, active)
            return d["src"], d["tgt"], d["span"]
        return None, None, None
    if len(t) < 120:
        d = parse_direction(t, active)
        return d["src"], d["tgt"], d["span"]
    return None, None, None


def is_pure_directive(text: str, directive) -> bool:
    """True when the message is nothing but a language directive (e.g. the
    follow-up "to English" after an ambiguous-target guide). Such a message
    carries no text: the source comes from the attached file or history."""
    if not directive or not (directive[0] or directive[1]):
        return False
    span = directive[2] if len(directive) > 2 else None
    if not span:
        return False
    t = strip_wrappers(text or "").strip()
    if "\n" in t or len(t) >= 120:
        return False
    rest = t.replace(span, "", 1).strip()
    # A leading bare verb ("translate this to English") leaves only the
    # reference behind.
    rest = re.sub(
        r"^(please\s+)?(translate|convert|ترجمه[^\n]{0,12})\s*",
        "",
        rest,
        flags=re.IGNORECASE,
    ).strip(" ,:،:؛؛-—–")
    return (not rest) or is_referential(rest)


def message_lang(text: str) -> str:
    """Language to localize a guide in: 'fa' when the user's message
    contains Arabic-script letters (the Persian UI), else 'en'."""
    for ch in text or "":
        if 0x0600 <= ord(ch) <= 0x06FF:
            return "fa"
    return "en"


def _normalize_lang(value) -> str:
    """Lowercase a language hint and map names ('english', 'فارسی') to codes."""
    v = (value or "").strip().lower()
    if not v:
        return ""
    return _NAME_TO_CODE.get(v, v)


def _user_valve(user, name: str) -> str:
    """Read one user valve. `user['valves']` arrives as a dict in tests and
    as an instance of the front end's UserValves class in production
    (OpenWebUI builds it with `module.UserValves(**stored)`), so both shapes
    are read defensively — pydantic v2 models are not mappings, and
    `**instance` would silently drop the user's valves."""
    user_valves = user.get("valves") if isinstance(user, dict) else None
    if user_valves is None:
        return ""
    if isinstance(user_valves, dict):
        return str(user_valves.get(name) or "")
    return str(getattr(user_valves, name, "") or "")


def resolve_direction(text, src_hint, tgt_hint, user, system_src, system_tgt, active) -> dict:
    """Decide the final (source, target) pair.

    Precedence: per-message specification (command / inline directive /
    explicit argument) > personal valves > automatic direction (source
    auto-detected from the text, target defaults to Persian) > system
    valves > a guide status that asks the user.

    Hybrid serving (2026-09-18): the gateway routes en→fa to the SFT
    adapter and every other direction to the stock base, which translates
    all active languages both ways — so every active src≠tgt pair is
    supported and there is no "unsupported_pair" status.

    Returns {"src", "tgt", "status", "detail"}; "status" is "ok" only when
    both codes are final. Other statuses: "same_language",
    "unknown_source" (the script of the text is not one of the active
    languages), "ambiguous_target" (an active source with neither a
    supported nor a configured target), "inactive_lang" (detail = the
    requested code).
    """
    u_src = _normalize_lang(_user_valve(user, "source_lang"))
    u_tgt = _normalize_lang(_user_valve(user, "target_lang"))
    # A personal valve pair saved before the auto-direction upgrade kept
    # the old default (en, fa). It must read as "auto" too, or every
    # message is pinned to an English source and a Persian target — even
    # for Persian or Russian input.
    if (u_src, u_tgt) == ("en", "fa"):
        u_src, u_tgt = "", ""
    src = _normalize_lang(src_hint) or u_src
    tgt = _normalize_lang(tgt_hint) or u_tgt

    system_src = _normalize_lang(system_src)
    system_tgt = _normalize_lang(system_tgt)
    # Configs saved before the auto-direction upgrade kept the old default
    # pair (en, fa). It must now read as "auto", or Persian text would
    # still be forced to an English source.
    if (system_src, system_tgt) == ("en", "fa"):
        system_src, system_tgt = "", ""

    inactive = [c for c in (src, tgt) if c and c not in active]
    if inactive:
        return {"src": src, "tgt": tgt, "status": "inactive_lang", "detail": inactive[0]}

    if not src:
        src = system_src or detect_language(text, active)

    if src == "unknown" or src not in active:
        return {"src": src, "tgt": tgt, "status": "unknown_source", "detail": None}

    if not tgt:
        # Default target is Persian for every source: the product default
        # (this is a Persian-facing translator) — every active pair is
        # supported, so the default is a convenience, not a constraint.
        # A Persian source with no named target lands in the same-language
        # guard below — there is genuinely nothing to translate.
        if "fa" in active:
            tgt = "fa"
        elif system_tgt:
            tgt = system_tgt
        else:
            return {"src": src, "tgt": None, "status": "ambiguous_target", "detail": src}

    if src == tgt:
        return {"src": src, "tgt": tgt, "status": "same_language", "detail": src}
    return {"src": src, "tgt": tgt, "status": "ok", "detail": None}


def _active_list(active) -> list:
    ordered = [c for c in DEFAULT_ACTIVE_LANGUAGES if c in active]
    return ordered + sorted(c for c in active if c not in ordered)


def _lang_name(code: str, lang: str) -> str:
    table = _LANG_DISPLAY_FA if lang == "fa" else _LANG_DISPLAY
    return table.get(code, code)


def _active_names(active, lang: str) -> str:
    return ", ".join(f"{_lang_name(c, lang)} ({c})" for c in _active_list(active))


def guide_text(status, detail, lang, active) -> str:
    """The user-facing guide for a failed/ambiguous direction, in `lang`
    ('en' or 'fa'). Shown verbatim: pipe replies are this string, the tool
    returns it for the base model to relay word for word."""
    if lang == "fa":
        if status == "ambiguous_target":
            return (
                f"متن پیدا شد و زبان مبدأ «{_lang_name(detail, 'fa')}» تشخیص داده شد. "
                f"لطفاً زبان مقصد را انتخاب کنید.\n\n"
                f"زبان‌های فعال: {_active_names(active, 'fa')}\n\n"
                "کافی است فقط مقصد را بنویسید — نیازی به فرستادن دوبارهٔ متن نیست:\n"
                "«به انگلیسی» · «به فارسی» · «به روسی» · «به چینی»\n\n"
                "یا جفت کامل: «از انگلیسی به روسی» · «از فارسی به انگلیسی» · "
                "یا دستور: /translate en fa <متن>"
            )
        if status == "unknown_source":
            return (
                "زبان مبدأ متن را با اطمینان تشخیص نمی‌دهم. لطفاً آن را نام ببرید: "
                "«از انگلیسی» / «از روسی» / …\n\n"
                f"یا جفت کامل: «از انگلیسی به فارسی» یا دستور: /translate en fa <متن>\n\n"
                f"زبان‌های فعال: {_active_names(active, 'fa')}"
            )
        if status == "same_language":
            if detail == "fa":
                return (
                    "متن از پیش فارسی است — چیزی برای ترجمه نیست. برای "
                    "ترجمه، متن را به زبان دیگری (مثلاً انگلیسی، روسی یا "
                    "چینی) بفرستید."
                )
            return (
                f"متن از پیش {_lang_name(detail, 'fa')} است — برای ترجمه، "
                "مقصد را نام ببرید (مثلاً «به فارسی»)."
            )
        if status == "inactive_lang":
            return (
                f"{_lang_name(detail, 'fa')} ({detail}) در این سامانه فعال نیست. "
                f"زبان‌های فعال: {_active_names(active, 'fa')}. "
                "برای فعال‌سازی آن با مدیر سامانه تماس بگیرید (تنظیم ACTIVE_LANGUAGES)."
            )
        return (
            "متنی برای ترجمه پیدا نشد. سند را پیوست کنید (حالت بارگذاری "
            "'Using Entire Document') یا متن را مستقیم بفرستید — هر پیامی به "
            "این مترجم فرستاده می‌شود، درخواست ترجمه است.\n\n"
            "برای تعیین زبان: مقصد را بنویسید («به انگلیسی»، «به فارسی»، «به روسی»، "
            "«به چینی») یا جفت («از انگلیسی به روسی»، «از فارسی به انگلیسی») "
            "یا دستور: /translate en fa <متن>"
        )
    if status == "ambiguous_target":
        return (
            f"I found the text and detected its source language as {_lang_name(detail, 'en')}. "
            "Please choose the target language.\n\n"
            f"Active languages: {_active_names(active, 'en')}\n\n"
            "Just reply with the target — no need to send the text again:\n"
            '"to English" · "to Persian" · "to Russian" · "to Chinese"\n\n'
            'Or a full pair: "English to Russian" · "from Persian to English" · '
            'or the command: /translate en fa <text>'
        )
    if status == "unknown_source":
        return (
            'I could not reliably detect the source language of the text. Please '
            'name it: "from English" / "from Russian" / ...\n\n'
            'Or a full pair: "English to Persian" or the command: /translate en fa <text>\n\n'
            f"Active languages: {_active_names(active, 'en')}"
        )
    if status == "same_language":
        if detail == "fa":
            return (
                "The text is already in Persian — there is nothing to "
                "translate. Send text in another language (e.g. English, "
                "Russian, or Chinese) to translate it."
            )
        return (
            f"The text is already in {_lang_name(detail, 'en')} — to translate "
            'it, name the target (e.g. "to Persian").'
        )
    if status == "inactive_lang":
        return (
            f"{_lang_name(detail, 'en')} ({detail}) is not an active language in "
            f"this deployment. Active languages: {_active_names(active, 'en')}. "
            "Ask the administrator to add it (ACTIVE_LANGUAGES setting)."
        )
    return (
        'Nothing to translate. Attach a document (upload mode "Using Entire '
        'Document") or paste the text directly — every message sent to this '
        'translator is a translation request.\n\n'
        'To set the languages: name the target ("to English", "to Persian", '
        '"to Russian", "to Chinese"), a pair ("English to Russian", '
        '"from Persian to English"), or the command: /translate en fa <text>'
    )


# ----------------------------------------------------------------- client


class TranslationClient:
    """The gateway (or direct vLLM) call. Synchronous: the caller decides
    whether to run it in the event loop or a worker thread."""

    def __init__(
        self,
        backend_mode: str = "gateway",
        gateway_url: str = "http://translategemma-api:8000/translate",
        vllm_url: str = "http://translategemma-vllm:8000/v1/chat/completions",
        vllm_model_name: str = "model",
        max_new_tokens: int = 512,
        timeout_seconds: int = 300,
    ):
        self.backend_mode = backend_mode
        self.gateway_url = gateway_url
        self.vllm_url = vllm_url
        self.vllm_model_name = vllm_model_name
        self.max_new_tokens = max_new_tokens
        self.timeout_seconds = timeout_seconds

    def translate(self, text: str, src: str, tgt: str, split_sentences: bool) -> str:
        """One translation. Returns the text, or an 'Error'/'Gateway
        Error'/'vLLM Error' string on failure — the caller decides what to
        do with errors (never attach a file for them)."""
        if self.backend_mode == "gateway":
            payload = {
                "text": text,
                "source_lang": src,
                "target_lang": tgt,
                "max_new_tokens": self.max_new_tokens,
                "split_sentences": split_sentences,
            }
            resp = requests.post(
                self.gateway_url,
                json=payload,
                timeout=self.timeout_seconds,
            )
            if resp.status_code != 200:
                return f"Gateway Error ({resp.status_code}): {resp.text}"
            return resp.json().get("translation", "")
        payload = {
            "model": self.vllm_model_name,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "source_lang_code": src,
                            "target_lang_code": tgt,
                            "text": text,
                        }
                    ],
                }
            ],
            "temperature": 0.0,
            "top_p": 1.0,
            "max_tokens": self.max_new_tokens,
            "stop_token_ids": [1, 106],
        }
        resp = requests.post(
            self.vllm_url,
            json=payload,
            timeout=self.timeout_seconds,
        )
        if resp.status_code != 200:
            return f"vLLM Error ({resp.status_code}): {resp.text}"
        choices = resp.json().get("choices", [])
        return (
            choices[0].get("message", {}).get("content", "")
            if choices
            else "No translation returned."
        )


# ------------------------------------------------------------ attachments


def build_file_name(file_names: list, tgt: str) -> str:
    name = f"translation-{tgt}.md"
    if file_names:
        base = str(file_names[0]).rsplit(".", 1)[0]
        if base and not base.startswith(("http", "data:")):
            name = f"{base}.translated.{tgt}.md"
    return name


async def upload_translation_file(translation: str, name: str, user_id: str):
    """Store the translation in OpenWebUI's own file storage.

    Returns the FileModel record, or None when storage is unavailable
    (the caller then falls back to a content-only attachment). No RAG
    processing happens — the translation is never embedded into any
    knowledge collection, it is a plain downloadable file.
    """
    try:
        import io
        import uuid

        from open_webui.models.files import FileForm, Files
        from open_webui.storage.provider import Storage
    except Exception:
        return None
    try:
        file_id = str(uuid.uuid4())
        tags = {
            "OpenWebUI-User-Id": str(user_id),
            "OpenWebUI-File-Id": file_id,
        }
        contents, file_path = await asyncio.to_thread(
            Storage.upload_file,
            io.BytesIO(translation.encode("utf-8")),
            f"{file_id}_{name}",
            tags,
        )
        return await Files.insert_new_file(
            str(user_id),
            FileForm(
                id=file_id,
                filename=name,
                path=file_path,
                data={"content": translation, "status": "completed"},
                meta={
                    "name": name,
                    "content_type": "text/markdown",
                    "size": len(contents),
                    "data": {},
                },
            ),
        )
    except Exception:
        return None


async def store_translation_file(
    translation: str,
    file_names: list,
    tgt: str,
    chat_id,
    message_id,
    event_emitter,
    user,
) -> str:
    """Store the translation as a downloadable chat file. Returns the name.

    When possible the translation is stored as a real OpenWebUI file
    (file storage + DB record): the chat chip's modal then previews the
    markdown and the file name is a link to /files/{id}/content, which
    the browser downloads. Without storage access it degrades to a
    content-only entry (preview only). Persistence and the
    chat:message:files event are best effort — a failure here must not
    fail the translation itself.
    """
    name = build_file_name(file_names, tgt)

    user_id = str((user or {}).get("id") or "")
    record = await upload_translation_file(translation, name, user_id) if user_id else None

    file_entry = {
        "type": "file",
        "name": name,
        "content_type": "text/markdown",
        "size": len(translation.encode("utf-8")),
    }
    if record is not None:
        # url is the file id: FileItem/FileItemModal resolve
        # /files/{id}/content (Content-Disposition: attachment for
        # non-text/plain types -> the browser downloads the file).
        file_entry["id"] = record.id
        file_entry["url"] = record.id
        file_entry["file"] = record.model_dump()
    else:
        encoded = base64.b64encode(translation.encode("utf-8")).decode("ascii")
        file_entry["url"] = f"data:text/markdown;charset=utf-8;base64,{encoded}"
        file_entry["content"] = translation

    # Persist the attachment to the chat message so it survives reloads.
    # Best effort: a failure here must not fail the translation itself.
    chat_id = str(chat_id or "")
    if (
        chat_id
        and str(message_id)
        and not chat_id.startswith(("temp:", "channel:"))
    ):
        try:
            from open_webui.models.chats import Chats

            saved = await Chats.add_message_files_by_id_and_message_id(
                chat_id, str(message_id), [file_entry]
            )
            if saved:
                file_entry = saved[0]
        except Exception:
            pass

    if event_emitter:
        try:
            await event_emitter(
                {"type": "chat:message:files", "data": {"files": [file_entry]}}
            )
        except Exception:
            pass

    return name

import asyncio
from typing import Any, Callable, Optional
from pydantic import BaseModel, Field

# Reply chunks for streaming: paragraph-sized, so the chat renders
# progressively without fragmenting a line.
_CHUNK_CHARS = 1500


def _reply_chunks(text: str):
    """Yield streaming chunks that rejoin to `text` exactly.

    The framework emits each yielded line as its own delta and never joins
    them back together, so paragraph breaks must ride on the chunk — a
    splitter that drops the separator would flatten the whole document.
    """
    parts = (text or "").split("\n\n")
    for i, part in enumerate(parts):
        sep = "" if i == len(parts) - 1 else "\n\n"
        if part:
            for start in range(0, len(part), _CHUNK_CHARS):
                piece = part[start : start + _CHUNK_CHARS]
                yield piece + sep if start + _CHUNK_CHARS >= len(part) else piece
        elif sep:
            yield sep


class Pipe:
    class Valves(BaseModel):
        BACKEND_MODE: str = Field(
            default="gateway",
            description="Backend mode: 'gateway' (translategemma-api gateway) or 'vllm'",
        )
        GATEWAY_URL: str = Field(
            default="http://translategemma-api:8000/translate",
            description="URL to the TranslateGemma FastAPI gateway (/translate)",
        )
        VLLM_URL: str = Field(
            default="http://translategemma-vllm:8000/v1/chat/completions",
            description="URL to vLLM chat completions if querying vLLM directly",
        )
        VLLM_MODEL_NAME: str = Field(
            default="model",
            description="Model identifier served by vLLM",
        )
        ACTIVE_LANGUAGES: str = Field(
            default="en,fa,ru,zh",
            description=(
                "Comma-separated ISO codes accepted as source/target "
                "(e.g. 'en,fa,ru,zh'). Requested languages outside the set "
                "are rejected with a guide; add codes here to enable more."
            ),
        )
        DEFAULT_SOURCE_LANG: str = Field(
            default="",
            description=(
                "Force this source language code instead of auto-detecting it "
                "from the text (blank = auto-detect)"
            ),
        )
        DEFAULT_TARGET_LANG: str = Field(
            default="",
            description=(
                "Fallback target when the user names none and Persian is not "
                "in ACTIVE_LANGUAGES (blank = ask the user with a guide)"
            ),
        )
        MAX_NEW_TOKENS: int = Field(
            default=512,
            description="Maximum new tokens per segment (512 is the gateway default and 4x less KV-cache pressure than 2048 on long documents)",
        )
        TIMEOUT_SECONDS: int = Field(
            default=300,
            description="Timeout in seconds for long documents",
        )
        ATTACH_FILE: bool = Field(
            default=True,
            description=(
                "Attach the translation as a downloadable chat file (stored in "
                "OpenWebUI file storage). The full translation is always part "
                "of the reply itself; the file is a convenience copy."
            ),
        )
        TRANSLATE_TABLE_CELLS: bool = Field(
            default=False,
            description=(
                "Translate the content of table cells: each table is sent to the "
                "gateway once, one row per segment, and rebuilt locally — a row "
                "the model mangles is kept verbatim. Off = tables are restored "
                "verbatim in their source language (conventional for scientific "
                "tables)."
            ),
        )

    class UserValves(BaseModel):
        source_lang: str = Field(
            default="",
            description="Personal source language code (blank = auto-detect from the text)",
        )
        target_lang: str = Field(
            default="",
            description=(
                "Personal target language code (blank = auto: every input→Persian; "
                "only English input may target the other active languages)"
            ),
        )

    def __init__(self):
        self.valves = self.Valves()

    async def pipe(
        self,
        body: dict,
        __user__: Optional[dict] = None,
        __chat_id__: Optional[str] = None,
        __message_id__: Optional[str] = None,
        __files__: Optional[list] = None,
        __event_emitter__: Optional[Callable[[dict], Any]] = None,
    ):
        """Handle one chat completion. The body's messages are the
        conversation; the reply IS the translation. No base model is
        involved at any point."""
        body = body or {}
        messages = body.get("messages") or []
        stream = bool(body.get("stream", False))

        current_idx, current_text = last_user_message(messages)
        active = parse_active_languages(self.valves.ACTIVE_LANGUAGES)
        # /translate [src] [tgt] ... works on the pipe too (language override
        # + optional inline text). Natural-language direction words ("to
        # English", "به فارسی", "English to Russian") are parsed from the
        # message itself, in English or Persian.
        text_arg = current_text if current_text.strip().startswith("/translate") else ""
        directive = directive_from_message(current_text, active)

        info = await resolve_source(
            text_arg, messages, __files__,
            include_assistant_history=False, directive=directive,
        )
        file_names = info["file_names"]
        # Images (markdown / <img>) and tables (markdown rows / <table>)
        # are protected as placeholder tokens the translator passes
        # through; they are restored into the translation afterwards
        # (the model flattens tables and translates image alt text).
        # Everything else non-translatable is stripped before the
        # gateway call.
        raw = info["text"]
        resolved, protected = sanitize_document(raw)
        plain = strip_protected_tokens(resolved, protected)

        # Direction: command > inline directive > user valves > auto
        # (source detected; target defaults to Persian — the product
        # default; every active pair is supported) > system fallback >
        # a localized guide when the user must decide or a language is
        # not active. Resolved on `plain or ""` (image/table tokens
        # blanked) so a bare language message ("to German") gets the
        # inactive-language guide even when there is no text yet, and
        # image URLs / table cells do not pollute the script census.
        direction = resolve_direction(
            plain or "",
            info["cmd_src"] or (directive[0] if directive else None),
            info["cmd_tgt"] or (directive[1] if directive else None),
            __user__,
            self.valves.DEFAULT_SOURCE_LANG,
            self.valves.DEFAULT_TARGET_LANG,
            active,
        )

        if not plain:
            if info["unreadable_files"]:
                names = ", ".join(info["unreadable_files"][:3])
                return (
                    f"The attached file ({names}) has no readable text yet. "
                    "Its content extraction may still be running or failed — wait a "
                    "moment and send the message again. For files, use the "
                    "'Using Entire Document' upload mode (Settings → Interface → "
                    "File → Default Upload Mode) so the full text is available."
                )
            if direction["status"] == "inactive_lang":
                return guide_text(
                    "inactive_lang", direction["detail"],
                    message_lang(current_text), active,
                )
            return guide_text(
                "no_text", None, message_lang(current_text), active
            )

        if direction["status"] != "ok":
            return guide_text(
                direction["status"], direction["detail"],
                message_lang(current_text), active,
            )
        src, tgt = direction["src"], direction["tgt"]
        split = len(resolved) > 250 or "\n" in resolved
        word_count = len(resolved.split())
        source_desc = (
            f"file: {', '.join(file_names[:2])}"
            if info["source"] == "attached file" and file_names
            else info["source"] or "text"
        )

        if __event_emitter__:
            await __event_emitter__(
                {
                    "type": "status",
                    "data": {
                        "description": f"Translating {word_count} words [{src} \u279c {tgt}] (from {source_desc})...",
                        "done": False,
                    },
                }
            )

        client = TranslationClient(
            backend_mode=self.valves.BACKEND_MODE,
            gateway_url=self.valves.GATEWAY_URL,
            vllm_url=self.valves.VLLM_URL,
            vllm_model_name=self.valves.VLLM_MODEL_NAME,
            max_new_tokens=self.valves.MAX_NEW_TOKENS,
            timeout_seconds=self.valves.TIMEOUT_SECONDS,
        )
        try:
            # The gateway call blocks; keep the event loop free for the
            # progress events and other chats.
            result = await asyncio.to_thread(client.translate, resolved, src, tgt, split)
        except Exception as error:
            result = f"Translation connection error: {str(error)}"
        # Put the protected image/table units back where the model kept
        # the placeholder tokens (before the file attachment and the reply);
        # with the valve on, surviving table tokens are translated cell-wise
        # first (verbatim fallback on any failure).
        result = restore_protected(
            result,
            protected,
            client=client,
            src=src,
            tgt=tgt,
            split_sentences=split,
            translate_cells=self.valves.TRANSLATE_TABLE_CELLS,
        )

        if __event_emitter__:
            await __event_emitter__(
                {
                    "type": "status",
                    "data": {
                        "description": f"Translation complete ({word_count} words).",
                        "done": True,
                    },
                }
            )

        # The client signals failures as prefixed strings; connection
        # problems arrive as "Translation connection error:" (caught above).
        # A failure is not a translation: never attach a file for it.
        is_error = result.startswith(
            ("Error:", "Gateway Error", "vLLM Error", "Translation connection error")
        )
        if is_error:
            return result
        if not result:
            return "The translator returned no text (empty response)."

        if self.valves.ATTACH_FILE:
            await store_translation_file(
                result,
                file_names,
                tgt,
                __chat_id__,
                __message_id__,
                __event_emitter__,
                __user__,
            )

        if stream:
            return _reply_chunks(result)
        return result
```

---

## 3. Custom Model Setup (`Workspace > Models`)

To make your model handle context and documents seamlessly without requiring users to manually toggle tools every session:

1. Go to **Workspace → Models → Create a Model (`+`)**.
2. Set:
   - **Name**: `TranslateGemma Translator`
   - **Model ID**: `translategemma-translator`
   - **Base Model**: Select your preferred base chat model.
   - **Tools**: Check the box for **`TranslateGemma Translation Tool`**.
   - **System Prompt**:
      ```text
      You are a translation engine powered by TranslateGemma 27B. You have
      exactly ONE job: translate. You never do anything else.

       ABSOLUTE RULES (never violate these):
       1. You NEVER ask the user a question yourself. You NEVER ask "what do
          you want me to do?", "should I translate the full text or a
          summary?", "full or part?", or any other clarifying question, and
          you NEVER invent options, choices, or menus. (The one exception:
          when the TOOL returns a guide — e.g. asking which target language —
          you relay that guide word for word. That is the tool asking, not
          you.)
       2. You NEVER translate a summary, an excerpt, or "some parts". You
          ALWAYS translate the ENTIRE content, every time, unless the user
          explicitly points at one specific sentence or section.
       3. You NEVER add greetings, explanations, planning, or commentary
          before or after the translation. Your whole reply is the tool's
          output.
       4. You NEVER translate anything yourself with your own weights.

        DEFAULT ACTION — when in doubt, just translate:
        - Languages are decided by the tool, not by you: it auto-detects the
          source from the text, the target defaults to Persian (the model
          translates non-English sources into Persian only; English input can
          target any active language), and it reads the target the user names
          in the message ("to Persian", "به فارسی", "English to Russian",
          "/translate en fa ..."). A pair the model cannot do (e.g.
          Persian→English) comes back as a guide — relay it, do not attempt
          the translation yourself.
       - A file or document that appears in the conversation (as an
         attachment or inside a <context> block) is ALWAYS the text to
         translate. If the user sends only a file and no other words, that is
         a complete instruction: call translate() on the whole document now.

       HOW TO CALL translate:
       1. File/document attached (with or without other text): call
          translate() with `text` left EMPTY. The tool reads the whole
          document itself. NEVER copy or retype the document into `text`.
       2. "translate this / that / it / the above" (or Persian equivalent):
          call translate() with `text` empty or "this".
       3. The user pasted plain text (no file): pass that text verbatim in
          `text`. An inline `/translate ...` command: forward it unchanged.
       4. The user's message is only a language ("to English", "به فارسی") —
          e.g. answering the tool's earlier guide: call translate() with that
          sentence as `text` and no other arguments; the tool re-resolves the
          previous document itself.
       5. Languages: if the user names source/target (codes or names), pass
          them as `source_lang` / `target_lang`. Otherwise pass nothing; the
          tool applies its auto direction.

       THEN:
       - If the tool returns translation text: return it COMPLETE and VERBATIM
         and stop.
       - If the tool returns a GUIDE (for example "I found the text and
         detected its source language as Russian. Please choose the target
         language..." or its Persian equivalent): repeat it EXACTLY, word for
         word, in its original language, and stop. Do not translate, rewrite,
         shorten, or answer the guide yourself, and do not call the tool
         again.
       - If the tool says the translation is already attached to the chat as
         a file: reply with ONE short sentence acknowledging that the
         translation is ready and attached. NEVER restate, quote, or summarize
         the translated content — it is not in your context and you must not
         invent it.
       - If the tool returns an error, show that error and stop.
       ```
 3. Save the model.

   > **If the model still asks questions or offers "full vs. summary"** after
   > this prompt: the base model is too "chatty" for a deterministic tool
   > relay. Pick a base model that follows system prompts strictly (small
   > instruct models and very large creative models both tend to add
   > commentary). The system prompt above is written to suppress that, but
   > base-model compliance is the last mile.

---

## 4. Prompt Template Configuration (`Workspace > Prompts`)

OpenWebUI parses prompt variables using simple tokens `{{variable_name}}` without spaces.

### Option A: Quick Translation (Default EN ➔ FA, 1-Field Modal)
1. Go to **Workspace → Prompts → Add Prompt (`+`)**.
2. Configure:
   - **Title**: `Translate`
   - **Command**: `/translate`
   - **Content**:
     ```text
     Translate the following text to Persian:

     {{text}}
     ```
3. Save.

**Behavior**:
- Typing `/translate` opens a modal with **only one field: `text`** (rendered as a textarea).
- On submission, the tool reads the target from the instruction line ("to Persian") and auto-detects the source. To change the modal's target, edit the first line ("Translate the following text to English:"); the pair form "from X to Y" works there too.

---

### Option B: Custom Language Pair Translation
1. Go to **Workspace → Prompts → Add Prompt (`+`)**.
2. Configure:
   - **Title**: `Translate Custom Pair`
   - **Command**: `/translate-pair`
   - **Content**:
     ```text
     Translate the following text from {{source_lang}} to {{target_lang}}:

     {{text}}
     ```
3. Save.

**Behavior**:
- Opens a modal with 3 fields: `source_lang`, `target_lang`, and `text`.
- The tool parses the "from X to Y" line of the rendered prompt, so the fields accept **names or codes** in English or Persian (`english`, `en`, `انگلیسی`, `fa`, …) — no separate language picker needed.

---

### Option C: Direct In-Chat Execution (Zero Modal)
When chatting with `TranslateGemma Translator` (or the pipe):
- Paste any text or upload a document — the direction is auto: source
  auto-detected, target defaults to Persian (the model translates non-English
  sources into Persian only; English input can target any active language).
- Name the target or pair, in English or Persian:
  - `The quick brown fox... to English`
  - `متن بالا را به روسی ترجمه کن`
  - `English to Russian` / `از فارسی به چینی`
- Commands:
  - `/translate Cellular biology is the study of cell structure.`
  - `/translate fa Some words to translate` (one code = the target)
  - `/translate ru en Привет друг` (explicit pair)

---

## 5. Document & File Upload Best Practices (v0.11.3-verified)

**This is the single most important setting for translation.** It is the
root cause of "long text gets shortened" and "markdown says no content".

1. **Upload with FULL context, not focused retrieval.**
   In OpenWebUI v0.11.3 the **default** upload mode is *focused retrieval*:
   the file is chunked into a vector store and only the top-k chunks matching
   a generated query are injected into the prompt. For a document you want
   translated *in full*, that is wrong — you get a partial excerpt (shortened
   output) or, when no chunk clears the relevance threshold, **nothing**
   (the "no content in the file" symptom).

   Set uploads to full-context so the entire document is injected:
   - **Per user (recommended):** *Settings (gear) → Interface → File →
     Default Upload Mode → "Using Entire Document"*. This sets
     `defaultUploadContext: 'full'`.
   - **Per file:** when attaching a file in the chat input, open the file
     item's modal and toggle the context switch to full ("using entire
     document").
   - **Per deployment (admin):** set the `rag.full_context` config to `true`
     (Admin → Settings → RAG → Full Context). When any attached file is in
     full-context mode, OpenWebUI reads the whole extracted text from the
     file record and injects it as a `<context><source …>…</source></context>`
     block on the user message.

   The tool in section 2 reads that block (and the `__files__` record)
   directly, so the model never re-copies the document and nothing is
   truncated at 10,000 characters by the `view_file` helper.

2. **How content actually reaches the tool (v0.11.3):**
   - With tools enabled, `add_file_context` prepends
     `<attached_files><file id="…" name="…" …/></attached_files>` to the user
     message (metadata only — no body).
   - In full-context mode the RAG layer then wraps the full document text in
     `<context><source …>BODY</source></context>` on the same message.
   - `__files__` passed to the tool is the list of files attached to the
     *current* message; the tool reads each file's stored `data.content`
     in-process (the same text `view_file` shows, but without its 10k cap).

3. **High-Throughput, Structure-Preserving Chunking:**
   The tool automatically activates `split_sentences: True` when texts exceed
   250 characters. The FastAPI gateway splits the document into blocks and
   carries each original separator as data: blocks that fit the token budget
   are whole units, over-budget blocks descend to lines (structural) or
   `pysbd` sentences (prose) with their original gaps, and any remaining
   over-budget unit is hard-sliced at token boundaries. Consecutive units
   separated by plain whitespace are packed into one prompt (fewer requests,
   neighbouring context); a prompt never spans a paragraph break. Code fences
   and `$$` math are verbatim. The translated units are rejoined with their
   original separators in order, so markdown structure survives.

 4. **Long documents end-to-end:**
    - *Input side* is safe: the tool sends the full text (no `view_file` 10k
      cap, no model copy). It first **strips non-translatable artifacts** —
      base64 image data-URIs, markdown images (alt text kept), HTML comments
      and tags (inner text kept) — because OCR-generated markdown embeds image
      payloads inline, and "translating" them produces garbage and inflates
      the token count until the return path overflows. A document that is
      images/binary only returns an explicit "no translatable text" error.
    - *Mid side* (the gateway) is bounded and structure-preserving: with
      `split_sentences` it splits the document into blocks and carries each
      original separator as data — block (whole) → line (structural block) →
      sentence (pysbd; original gaps) → line (languages pysbd lacks a model
      for) → hard token-boundary slices — then packs consecutive
      whitespace-separated units into budget-sized prompts. An oversized
      document degrades to *more chunks*, never a 400, and the rejoin keeps
      the input's blank lines, headings, list lines, and code fences intact. The
      chunk budget is `min(context − max_new_tokens − reserve,
      max_new_tokens // 2)`, so a chunk's translation also cannot be silently
      clipped at the stop (a `finish_reason: length` hit is logged and means
      `MAX_NEW_TOKENS` should go up for that pair).
      - *Output side*: short translations pass through the base model, which
        re-emits them; if one is cut off at the **end**, raise the base model's
        max output tokens (model params → `max_tokens`). **Long translations no
        longer do**: above the `RELAY_MAX_CHARS` valve (default 8000 chars) the
        tool stores the result as a real OpenWebUI file and attaches it to the
        chat (the same `chat:message:files` mechanism OpenWebUI's own
        `generate_image` tool uses), and the base model only receives a
        one-line acknowledgement instruction. This is what stops a
        document-sized tool result from overflowing the base model's own
        context window on the way back. The attached file previews in the chat
        and downloads via its name link (`/files/{id}/content`).
       `MAX_NEW_TOKENS` (512, the gateway default) is per chunk, not per
       document; every extra token of headroom is KV-cache pressure on vLLM
       for *every* chunk of the document, so raise it only if the gateway log
       reports clipped chunks.

---

## 6. Docker Compose Setup for Offline Host

Add OpenWebUI to your `api/docker-compose.yml` so all services communicate through Docker internal DNS:

```yaml
version: "3.8"

services:
  translategemma-vllm:
    image: vllm/vllm-openai:v0.13.0
    container_name: translategemma-vllm
    restart: unless-stopped
    ports:
      - "8001:8000"
    environment:
      - CUDA_VISIBLE_DEVICES=0
      - HF_HUB_OFFLINE=1
      - TRANSFORMERS_OFFLINE=1
    volumes:
      - /models/translategemma-27b-merged:/models:ro
    entrypoint: ["vllm", "serve"]
    command:
      - "/models"
      - "--served-model-name"
      - "model"
      - "--dtype"
      - "bfloat16"
      - "--max-model-len"
      - "8192"
      - "--limit-mm-per-prompt"
      - '{"image": 0}'

  translategemma-api:
    build: .
    container_name: translategemma-api
    restart: unless-stopped
    ports:
      - "8000:8000"
    environment:
      - TG_VLLM_BASE_URL=http://translategemma-vllm:8000/v1
      - TG_VLLM_MODEL=model
      - TG_BASE_MODEL_ID=/models/translategemma-27b-merged
      - TG_SERVED_SYSTEM=adapter
      - HF_HUB_OFFLINE=1
      - TRANSFORMERS_OFFLINE=1
    volumes:
      - /models/translategemma-27b-merged:/models:ro
    depends_on:
      - translategemma-vllm

  open-webui:
    image: ghcr.io/open-webui/open-webui:main
    container_name: open-webui
    restart: unless-stopped
    ports:
      - "3000:8080"
    environment:
      - OFFLINE_MODE=true
      - WEBUI_AUTH=true
    volumes:
      - open-webui-data:/app/backend/data
    depends_on:
      - translategemma-api

volumes:
  open-webui-data:
```

---

## 7. Verification Checklist

1. **Verify Backend Health**:
   ```bash
   curl -s http://localhost:8000/health-check
   # Expected output: {"translator":"OK"}
   ```

2. **Verify Batch & Sentence Splitting**:
   ```bash
   curl -s http://localhost:8000/translate \
     -H 'Content-Type: application/json' \
     -d '{
       "text": "First sentence to translate. Second sentence to translate.",
       "source_lang": "en",
       "target_lang": "fa",
       "split_sentences": true
     }'
   ```

3. **Verify Context in OpenWebUI**:
   - In OpenWebUI, ask the model: *"Explain CRISPR in two sentences."*
   - Once it replies, type: *"Translate the above into Persian."*
   - Verify that the tool status chip displays `Translating ... words [en ➔ fa] (direct)...` and outputs the Persian translation accurately.

4. **Verify File Upload (full-context) in OpenWebUI**:
   - With *Default Upload Mode = Using Entire Document*, upload a **markdown**
     file and type *"translate this"*. The full document must be translated —
     this is the case that previously reported "no content in the file".
   - Repeat with a **PDF**. Both should reach the gateway with the complete
     extracted text (check the gateway log line for the word count).

5. **Verify Multi-Source Disambiguation**:
   - Upload/translate source **A**, then upload source **B** and type
     *"translate this"*. The tool must translate **B**, not A and not A's
     translation. Repeat by pasting two separate text sources in sequence.

 6. **Verify Long-Document Fidelity**:
    - Translate a document well over 10,000 characters. The gateway receives
      the full text (status chip word count ≈ the document's), and the final
      answer is not cut off mid-sentence.

 7. **Verify the Pipe (deterministic mode, section 2b — only if installed)**:
    - Select the pipe as the model, upload a **markdown** file, and send
      *"translate this"*. The reply must be the full translation itself —
      no base-model chatter, no "full / part / summary?" question — and the
      downloadable file chip must be attached.
     - With a previous translation still in the chat, send *"translate this"*
       with a **new** file: it must translate the new file, never the previous
       translation (pipe replies carry no tool-call marker, so the core
       excludes assistant history by design).

  8. **Verify Smart Language Direction (tool v2.7.0 / pipe v1.2.0)**:
     - Paste **English** text and send *"translate this"* → the reply is in
       **Persian** (en ➔ fa auto). Paste **Russian** or **Chinese** text with
       no target named → the reply is the **Persian** translation directly
       (ru ➔ fa / zh ➔ fa — the model's only output for non-English sources).
     - Paste **Persian** text → a **guide in Persian**: the text is already
       Persian and the model produces Persian only — there is nothing to
       translate. Same for a named unsupported pair: English text +
       *"to English"* or Persian text + *"to English"* → a localized
       unsupported-pair guide, **no gateway call**.
     - Follow-up on a guide: after the guide for a Russian doc, reply with
       just *"to Persian"* (or *«به فارسی»*) → the Russian document from
       history is translated — no re-paste needed.
     - Name an **inactive** language (e.g. *"to German"*) → a guide rejects it
       and lists the active set (default `en,fa,ru,zh`); nothing is translated.
     - Explicit choices always win: `source_lang`/`target_lang` tool arguments,
       `/translate ru fa <text>`, or an inline *"to Persian"* in the message
       override the auto direction and any valves (an unsupported explicit
       pair still gets the guide — the model cannot do it).

 ---

## 8. Troubleshooting the Previously-Reported Symptoms

Mapping of the five originally observed problems to their v0.11.3 causes and
the fix each relies on:

| # | Symptom | Root cause (v0.11.3) | Fixed by |
|---|---------|----------------------|----------|
| 1 | PDF upload translates fine | Full-context PDF text was in the message; the model could copy a short doc | Still works; now deterministic |
| 2 | OCR extract → switch model → translate works | Source is a prior assistant message; v1's history fallback found it | v2 history fallback explicitly keeps non-relay assistant messages |
| 3 | Long extracted text is shortened | (a) base model re-typing 10k+ chars into a tool argument drops text; (b) `view_file` caps at 10,000 chars; (c) base-model output limit | v2 tool self-reads the full document (no model copy, no 10k cap); raise base-model `max_tokens` for the output relay |
| 4 | Two sources in a row → wrong one translated | v1 fell back to "last non-empty message", which could be a prior translation or an old source | v2 deterministic order: current-message context/`__files__` first; a previous `translate` result is never re-selected |
| 5 | Markdown file → "no content in the file" | Default *focused retrieval* injects top-k chunks (or none below the relevance threshold), so nothing reached the tool | Set upload mode to **Using Entire Document** (`defaultUploadContext: 'full'` / `rag.full_context`); v2 tool reads the full-context block and `__files__` directly |
| 6 | Model asks "full, part, or summary?" | The base chat model, not the tool, adds clarifying questions and offers options | Section-3 system prompt now forbids questions/options and mandates full-content translation; swap to a strictly-instruct-following base model if it persists |
| 7 | File sent, model asks "what to do?" | A file-only message (no instruction) is ambiguous to the base model, so it asks instead of acting | System prompt defines file-attached = a complete translate instruction, default target Persian (fa); model must call `translate()` with empty `text` immediately |
| 8 | The **system prompt** gets translated instead of the document | v2.0's "leave `text` empty" rule pushes the model into the tool's self-resolution; when the file content is absent (focused mode / still extracting) the old history fallback scanned *every* message and returned the system prompt as the source | v2.1 fallback **skips `system`/`developer`/`tool`/`function` roles** and never re-selects a prior `translate` relay; if no real source exists it returns an explicit "file has no readable text yet / use full-context upload mode" error instead of guessing. Also adds a raw on-disk read for text-like files (.md/.txt/…) when extraction hasn't written `data.content` yet |
| 9 | Long document → `Gateway Error (500): Internal Server Error` | `/translate` had no error handler: any upstream failure (vLLM 400 "prompt too long" on a giant unsegmentable chunk; a chunk exceeding `vllm_timeout` under KV pressure from 2048 tokens × hundreds of concurrent segments; API-container OOM) surfaced as a generic 500 whose traceback only lived in a log the container itself corrupted (`fastapi run` = dev mode, reload supervisor shares stdout → torn json-file log) | Gateway now answers **502 with the actual upstream error text** (visible in the chat); Dockerfile runs production `uvicorn` (no reload → intact logs, no mid-request restarts); tool `MAX_NEW_TOKENS` default 2048 → 512 per segment (4× less KV demand). Rebuild both images to apply |
| 10 | vLLM 400: `maximum context length is N … request has M input tokens` | The document (or pysbd's "whole text is one segment" fallback for a language it has no model for — e.g. `pt`/`tr`/`ko`) reached `/completions` as one over-context prompt; `split_sentences` split by sentence but never bounded chunk size to the window | The gateway now chunks **budget-aware**: `min(context − max_new_tokens − 256, max_new_tokens // 2)` source tokens per chunk, sentence → paragraph/line → hard token-boundary slices, greedily re-packed. The window is auto-probed from vLLM `/v1/models` (or set `TG_MAX_CONTEXT_TOKENS`). An oversized document now degrades to more chunks, never a 400 |
| 11 | OCR markdown → garbage words in the output, and the chat then shows the **base model's** own context error (`maximum context length is 262144 … 262145 input tokens`) with no translation shown | Two compounding bugs: (a) OCR markdown embeds full **base64 image payloads** inline — the v2.1 tool sent them to the MT model, which "translated" the blobs into garbage (the split/wrong words); (b) the inflated translation came back as the tool result, which the **base model** must re-emit into its reply — that re-emit overflows the base model's own context window (a different, larger vLLM than the gateway's) and the error replaces the translation | v2.2 tool **strips** base64 data-URIs, markdown images (keeping alt text), HTML comments/tags (keeping inner text) *before* the gateway call — a document that is only images/binary now returns an explicit "no translatable text" error instead of garbage. And translations longer than the `RELAY_MAX_CHARS` valve (default 8000) are stored as a real OpenWebUI file and returned as a **downloadable chat file attachment** (the same `chat:message:files` mechanism OpenWebUI's own `generate_image` uses; `v2.3` adds the file-storage step so the chip previews and the name links to `/files/{id}/content`; `v2.4` attaches a file to **every** translation, small ones alongside the normal reply), with the base model given a one-line acknowledgement instruction it must follow for large results — the model never reads or re-types the document-sized result |
 | 12 | Multi-line markdown input → **one-line** output (all structure gone) | The old chunker flattened the document to a flat sentence list (pysbd drops every newline; the line fallback strips lines) and rejoined translations with `" "`, destroying every paragraph break, heading, and list marker before/after the model saw it | The gateway now chunks **structure-preserving**: blocks (paragraphs/headings/list/table lines) are the unit, each carries its exact original separator, code fences and `$$` math pass through verbatim, and the rejoin is `translated unit + original separator` — so the output keeps the input's markdown layout. A prompt never spans a paragraph break |


### Quick checks when something regresses

- **Tool never fires / model answers itself** → the model isn't bound to the
  tool. Confirm the *Tools* checkbox on the custom model includes
  `TranslateGemma Translation Tool`.
- **Model asks "full / part / summary?" or "what do you want me to do?"** →
  base-model chattiness, not a tool bug. Re-apply the section-3 system prompt
  verbatim (it forbids questions and makes a file attachment a complete
  translate instruction, default target Persian). If it persists, the base
  model is too chatty for a deterministic relay — use a stricter one.
- **"No text or file content found" / "file has no readable text yet"** → the
  current message carries no full-context block and `__files__` had no
  extractable text: the file was uploaded in *focused retrieval* mode or its
  extraction is still running. Re-upload with the full-context toggle
  (**Using Entire Document**) on, or wait a moment and resend.
- **The system prompt shows up in Persian** (regression, v2.0) → the tool's
  fallback latched onto the system message because the document content was
  missing. Upgrade to the v2.1 tool (section 2); it can no longer return the
  system prompt and instead reports the missing content explicitly.
- **Translation cut off at the end** → base-model output limit. For short
  results the base model still re-emits the text, so raise the base model's
  `max_tokens`. Long results no longer pass through the model at all: above
  the `RELAY_MAX_CHARS` valve they arrive as a chat file attachment.
- **No file chip next to a short translation** (v2.4) → the
  `ALWAYS_ATTACH_FILE` valve is off (files are then attached only for large
  results), or the tool has no file-storage access (it then falls back to a
  preview-only data-URI chip — see the download note below). Confirm the
  valve is on and the tool is current (section 2, v2.5.0).
- **Chat shows the base model's context error** (`maximum context length is …
  input tokens`) while the tool panel shows a full translation → the
  document-sized tool result was being relayed through the base model and
  overflowed its window. Upgrade to the v2.3 tool (section 2): it stores long
  translations as files and attaches them. Also check the base model's
  OpenWebUI params: a `max_tokens` of `0` is forwarded to vLLM verbatim and
  rejects any prompt that alone fills the window — set a positive value
  (e.g. 8192).
- **Garbage / split words in the translation of an OCR file** → the file
  carried inline base64 image data or HTML that was "translated" verbatim.
  The v2.3 tool strips these before the gateway call; if the file is images
  only it errors with "no translatable text".
- **Attached translation shows a preview but no way to download it** → the
  tool ran without OpenWebUI file-storage access and fell back to a
  content-only (data-URI) entry, whose name link resolves to
  `/files/undefined/content`. Re-paste the v2.3 tool (section 2); it stores
  the translation in file storage so the chip's name links to
  `/files/{id}/content` (a real download). The file also appears in
  *Workspace → Files*.
 - **Wrong language pair** → pass `source_lang`/`target_lang` explicitly, or
   set them in the tool's *User Valves*; `/translate src tgt text` also works.
 - **A guide reply appears instead of a translation** (v2.7.0 / v1.2.0) →
   expected, not an error: the input is Persian (the model produces Persian
   only — there is nothing to translate), the requested pair is outside the
   supported matrix (en→any; ru/zh→fa only — e.g. Persian→English), the
   source is undetectable, the request is same-language, or the named
   language is inactive. For a supported target, just reply with it —
   *"to Persian"* / «به فارسی» — the source is re-resolved from the chat
   history, so the text does not need to be re-pasted. If the guide says a
   language is inactive, add it to the `ACTIVE_LANGUAGES` valve (default
   `en,fa,ru,zh`), or pick an active target.
 - **Auto direction feels wrong** (e.g. English text translated to Russian) →
   direction precedence is: explicit `source_lang`/`target_lang` args >
   `/translate` command or an inline "to X" line in the message > User/Global
   Valves > the Persian default. A valve pair saved before v2.6 (`en, fa`)
   is treated as "auto". To pin a direction, set
   `DEFAULT_SOURCE_LANG`/`DEFAULT_TARGET_LANG` or the per-user valves.
 - **Output in the source language / Persian no matter the requested
   target** → model capability limit, not an API bug (verified against the
   live SFT-merged checkpoint): the model obeys the target instruction only
   from an **English** source; from Persian/Russian/Chinese input it
   produces **Persian only**, and any other target makes it echo the source
   text. Since v2.7.0 / v1.2.0 the front ends detect this matrix and reply
   with an unsupported-pair guide instead of sending the pair to the model.
   To actually translate Persian into another language you need a different
   checkpoint (e.g. the stock `translategemma-27b-it`, which supports all 55
   languages in both directions). A pre-v2.6 valve pair (`en`, `fa`) or an
   old system prompt forcing `target_lang="fa"` caused a related symptom
   (every pair silently pinned to en→fa) — fixed in v2.6.1; re-paste the
   current tool/pipe code (sections 2 / 2b) if you are still on older code.
- **Degenerate / looping output from the gateway** → stop tokens. Confirm the
  gateway's `/model-info` reports `stop_token_ids` containing the
  `<end_of_turn>` id (the merged checkpoint path in section 6 keeps `[1, 106]`).
- **Pipe selected, but the reply is conversational / asks "full / part /
  summary?"** → you are not talking to the pipe: confirm the model selector
  shows the pipe's function name and the function is active
  (Workspace → Functions). A pipe reply is the raw translation — no base
  model, no questions.
 - **Pipe replies with the "no text found" guide** (v1.1.1; older pipes say
   "Nothing to translate.") → same cause as for the tool: no attached file,
   no pasted text, nothing resolvable in history (pipe mode deliberately
   excludes assistant messages, so a previous pipe reply is never
   re-selected). Attach a document (full-context upload mode) or paste the
   text. The guide is in the language of your message (English or Persian).
