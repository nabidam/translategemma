"""Tests for scripts/probe_direction_matrix.py (pure logic; no server needed)."""

import importlib.util
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_probe():
    spec = importlib.util.spec_from_file_location(
        "probe_direction_matrix", PROJECT_ROOT / "scripts" / "probe_direction_matrix.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


probe = _load_probe()


class TestScriptCensus:
    def test_latin(self):
        assert probe.dominant_script("The quick brown fox jumps over the lazy dog.") == "latin"

    def test_arabic_persian(self):
        assert probe.dominant_script("زبان فارسی یکی از زیباترین زبان‌های جهان است.") == "arabic"

    def test_cyrillic(self):
        assert probe.dominant_script("Новая система визуализации больницы.") == "cyrillic"

    def test_cjk(self):
        assert probe.dominant_script("医院的新成像系统将诊断时间减少了一半。") == "cjk"

    def test_latin_noise_around_cjk(self):
        # Digits, punctuation and a few latin words must not flip the verdict.
        text = "医院的新成像系统将诊断时间减少了一半。(50%) after the audit"
        assert probe.dominant_script(text) == "cjk"

    def test_empty_and_unknown(self):
        assert probe.dominant_script("12345 !!!") is None
        assert probe.dominant_script("") is None

    def test_tie_is_mixed(self):
        # Equal latin and cyrillic character counts -> no dominant script.
        text = "abcd" + "абвг"
        assert probe.dominant_script(text) is None


class TestJudgeCell:
    def test_pass(self):
        assert probe.judge_cell("en", "fa", "سیستم تصویربرداری جدید بیمارستان.") == ("PASS", "arabic")

    def test_echo_is_the_failure_mode(self):
        # fa->en answering in Persian: the exact "always wrong direction" bug.
        verdict, detail = probe.judge_cell("fa", "en", "زبان فارسی یکی از زیباترین زبان‌های جهان است.")
        assert verdict == "ECHO"
        assert "arabic" in detail

    def test_wrong_third_language(self):
        # ru->zh answering in Persian: the exact ru->zh cell the live probe
        # found (a third script, neither source nor target).
        verdict, detail = probe.judge_cell("ru", "zh", "سیستم تصویربرداری جدید بیمارستان.")
        assert verdict == "WRONG"
        assert "arabic" in detail

    def test_mixed(self):
        # Equal latin and cyrillic character counts -> no dominant script.
        verdict, _ = probe.judge_cell("en", "ru", "abcd абвг")
        assert verdict == "MIXED"

    def test_empty(self):
        assert probe.judge_cell("en", "fa", "  x  ")[0] == "EMPTY"


class TestSupportedPair:
    def test_matrix(self):
        assert probe.supported_pair("en", "fa")
        assert probe.supported_pair("en", "ru")
        assert probe.supported_pair("en", "zh")
        assert probe.supported_pair("ru", "fa")
        assert probe.supported_pair("zh", "fa")
        assert not probe.supported_pair("fa", "en")
        assert not probe.supported_pair("fa", "ru")
        assert not probe.supported_pair("ru", "en")
        assert not probe.supported_pair("ru", "zh")
        assert not probe.supported_pair("zh", "en")


class TestRendering:
    # The official template's user-turn shape (abridged language table, but
    # the same structure, assertion and instruction wording as the real one).
    TEMPLATE = """
{%- set languages = {
    "en": "English",
    "fa": "Persian",
    "ru": "Russian",
    "zh": "Chinese",
} -%}
{{ bos_token }}
{%- if (messages[0]['role'] != 'user') -%}
    {{ raise_exception("Conversations must start with a user prompt.") }}
{%- endif -%}
{%- for message in messages -%}
    {%- if (message['role'] == 'user') -%}
        {%- set content = message["content"][0] -%}
        {%- set source_lang_code = content["source_lang_code"] | replace("_", "-")  -%}
        {%- set source_lang = languages[source_lang_code] -%}
        {%- set target_lang_code = content["target_lang_code"] | replace("_", "-") -%}
        {%- set target_lang = languages[target_lang_code] -%}
        {{ '<start_of_turn>user\nYou are a professional ' + source_lang + ' (' + source_lang_code + ') to ' +
           target_lang + ' (' + target_lang_code + ') translator.' }}
        {{
            'Please translate the following ' + source_lang + ' text into ' + target_lang + ':\n\n\n' +
            content["text"] | trim
        }}
    {%- endif -%}
    {{ '<end_of_turn>\n' }}
{%- endfor -%}
{%- if add_generation_prompt -%}
    {{'<start_of_turn>model\n'}}
{%- endif -%}
"""

    def test_render_cell_instruction(self):
        env = probe.build_template_env(self.TEMPLATE, "<bos>")
        template = env.from_string(self.TEMPLATE)
        rendered = probe.render_cell(template, "en", "ru")
        assert rendered.startswith("<bos><start_of_turn>user")
        assert "You are a professional English (en) to Russian (ru) translator." in rendered
        assert "Please translate the following English text into Russian:" in rendered
        assert probe.SAMPLE_TEXTS["en"] in rendered
        assert rendered.endswith("<end_of_turn>\n<start_of_turn>model\n")

    def test_render_cell_changes_with_target(self):
        env = probe.build_template_env(self.TEMPLATE, "<bos>")
        template = env.from_string(self.TEMPLATE)
        fa = probe.render_cell(template, "en", "fa")
        ru = probe.render_cell(template, "en", "ru")
        assert fa != ru
        assert "into Persian" in fa and "into Russian" in ru

    def test_template_schema_assertion_raises(self):
        # The real template raises when the content part is malformed; the
        # probe's environment must surface that as an error, not a silent "".
        env = probe.build_template_env(self.TEMPLATE, "<bos>")
        template = env.from_string(self.TEMPLATE)
        with pytest.raises(RuntimeError):
            template.render(messages=[{"role": "model", "content": "x"}], add_generation_prompt=True)
