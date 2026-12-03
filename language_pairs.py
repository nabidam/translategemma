"""Language-pair resolution and row-level language auditing.

Training, analysis, and evaluation all resolve a row's direction through
:func:`resolve_language_pair`. A row may carry its own ``src_lang``/``tgt_lang``
column values; when they are missing or blank the config-level pair
(``data.source_lang``/``data.target_lang``) is used, but only because
``data.allow_config_language_fallback`` defaults to true. Every caller audits
the rows first, so a fallback is always counted and logged instead of silently
mislabeling a mixed corpus.

Set ``data.allow_config_language_fallback: false`` to require both codes on
every row: the audit then fails with ``path:line`` before tokenization.
"""

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_SOURCE_LANG_COLUMN = "src_lang"
DEFAULT_TARGET_LANG_COLUMN = "tgt_lang"
DEFAULT_ALLOW_CONFIG_FALLBACK = True
# Enough to identify the offending region without flooding a multi-million-row log.
MAX_FALLBACK_LINES_LOGGED = 10


def language_columns(data_cfg):
    """Return the configured (source, target) language-column names."""
    return (
        data_cfg.get("source_lang_column", DEFAULT_SOURCE_LANG_COLUMN),
        data_cfg.get("target_lang_column", DEFAULT_TARGET_LANG_COLUMN),
    )


def allow_config_language_fallback(data_cfg):
    return bool(
        data_cfg.get(
            "allow_config_language_fallback", DEFAULT_ALLOW_CONFIG_FALLBACK
        )
    )


def _language_code(value):
    """Return a normalized non-blank code, or None for missing dataframe values."""
    if not isinstance(value, str):
        return None
    value = value.strip()
    return value or None


def resolve_language_pair(example, data_cfg, allow_fallback=None):
    """Resolve a row's language codes, falling back to the config-level pair.

    ``allow_fallback`` overrides the config (the audit passes its own value so
    callers cannot disagree about the mode). A missing code with fallback
    disabled raises immediately; with fallback enabled it is replaced by the
    config value, and a missing config value is still an error.
    """
    source_column, target_column = language_columns(data_cfg)
    if allow_fallback is None:
        allow_fallback = allow_config_language_fallback(data_cfg)
    source_lang = _language_code(example.get(source_column))
    target_lang = _language_code(example.get(target_column))
    if source_lang is None and allow_fallback:
        source_lang = _language_code(data_cfg.get("source_lang"))
    if target_lang is None and allow_fallback:
        target_lang = _language_code(data_cfg.get("target_lang"))
    if source_lang is None:
        raise ValueError(
            f"Each row needs a non-blank {source_column!r}, or data.source_lang "
            "must provide a fallback (data.allow_config_language_fallback: true)."
        )
    if target_lang is None:
        raise ValueError(
            f"Each row needs a non-blank {target_column!r}, or data.target_lang "
            "must provide a fallback (data.allow_config_language_fallback: true)."
        )
    return source_lang, target_lang


@dataclass
class LanguageAudit:
    """Counts produced while validating a corpus's row-level language codes."""

    rows: int = 0
    pair_counts: Counter = field(default_factory=Counter)
    fallback_rows: int = 0
    fallback_lines: list = field(default_factory=list)
    source_column: str = DEFAULT_SOURCE_LANG_COLUMN
    target_column: str = DEFAULT_TARGET_LANG_COLUMN
    fallback_source_lang: str = None
    fallback_target_lang: str = None

    def format_pairs(self):
        return ", ".join(
            f"{source}->{target}: {count}"
            for (source, target), count in self.pair_counts.most_common()
        ) or "none"


def audit_language_rows(rows, data_cfg, path=None, max_recorded=MAX_FALLBACK_LINES_LOGGED):
    """Validate an iterable of ``(line_number, record)`` and return the audit.

    Raises when a code is missing and fallback is disabled, when the fallback
    config value is itself missing, or when a row is not a mapping. The audit
    never drops rows: training and evaluation must see the same corpus.
    """
    source_column, target_column = language_columns(data_cfg)
    allow_fallback = allow_config_language_fallback(data_cfg)
    fallback_source = _language_code(data_cfg.get("source_lang"))
    fallback_target = _language_code(data_cfg.get("target_lang"))
    audit = LanguageAudit(
        source_column=source_column,
        target_column=target_column,
        fallback_source_lang=fallback_source,
        fallback_target_lang=fallback_target,
    )
    location_prefix = f"{path}" if path is not None else "row"
    for line_number, record in rows:
        if not isinstance(record, dict):
            raise ValueError(f"{location_prefix}:{line_number} is not a JSON object")
        source_lang = _language_code(record.get(source_column))
        target_lang = _language_code(record.get(target_column))
        missing = source_lang is None or target_lang is None
        if missing:
            if not allow_fallback:
                missing_columns = [
                    name
                    for name, value in (
                        (source_column, source_lang),
                        (target_column, target_lang),
                    )
                    if value is None
                ]
                raise ValueError(
                    f"{location_prefix}:{line_number} is missing a non-blank "
                    f"{', '.join(missing_columns)} and "
                    "data.allow_config_language_fallback is false. Fill the "
                    "code(s) or enable the fallback."
                )
            if (source_lang is None and fallback_source is None) or (
                target_lang is None and fallback_target is None
            ):
                raise ValueError(
                    f"{location_prefix}:{line_number} is missing "
                    f"{source_column!r}/{target_column!r} and the config has no "
                    "data.source_lang/data.target_lang fallback."
                )
            audit.fallback_rows += 1
            if len(audit.fallback_lines) < max_recorded:
                audit.fallback_lines.append(line_number)
            source_lang = source_lang or fallback_source
            target_lang = target_lang or fallback_target
        audit.rows += 1
        audit.pair_counts[(source_lang, target_lang)] += 1
    return audit


def audit_jsonl(path, data_cfg, max_recorded=MAX_FALLBACK_LINES_LOGGED):
    """Audit a JSONL file, reporting errors with the real file and line number."""
    def rows():
        with Path(path).open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(f"{path}:{line_number} is not valid JSON: {error}") from error
                yield line_number, record

    return audit_language_rows(rows(), data_cfg, path=path, max_recorded=max_recorded)


def log_language_audit(audit, logger, path=None):
    """Log the audit at INFO, or WARNING when the config fallback was used."""
    location = f"{path}: " if path is not None else ""
    pairs = audit.format_pairs()
    if audit.fallback_rows:
        first_lines = ", ".join(str(line) for line in audit.fallback_lines)
        omitted = audit.fallback_rows - len(audit.fallback_lines)
        suffix = f" (+{omitted} more)" if omitted else ""
        logger.warning(
            "%s%s rows across pairs [%s]; %s row(s) had an incomplete "
            "%s/%s and used the config fallback %s->%s. First rows: %s%s. "
            "Set data.allow_config_language_fallback: false to require both "
            "codes on every row.",
            location,
            audit.rows,
            pairs,
            audit.fallback_rows,
            audit.source_column,
            audit.target_column,
            audit.fallback_source_lang,
            audit.fallback_target_lang,
            first_lines,
            suffix,
        )
    else:
        logger.info(
            "%s%s rows across pairs [%s]; every row carries %s/%s.",
            location,
            audit.rows,
            pairs,
            audit.source_column,
            audit.target_column,
        )
