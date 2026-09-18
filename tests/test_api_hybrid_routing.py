"""Hybrid serving in api/: one vLLM upstream, stock base + the SFT adapter as
a LoRA module, routed per direction.

Pins the contract from docs/2026-09-17_finetune_direction_forgetting_analysis.md
(Option C): en→fa goes to the adapter (the one verified direction), every
other direction — including fa→en, which the adapter cannot do — goes to the
base. `TG_VLLM_MODEL_ADAPTER` unset must be exactly today's single-model
behaviour.
"""

import asyncio
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "api") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "api"))

from fastapi import HTTPException  # noqa: E402
from pydantic import ValidationError  # noqa: E402

from config import Settings, System  # noqa: E402
from schemas import TranslationOptions  # noqa: E402
from translator import TranslationEngine  # noqa: E402
from main import _resolve  # noqa: E402


def hybrid_settings():
    return Settings(
        vllm_model="translategemma",
        vllm_adapter_model="tg-fa",
        served_system="base",
    )


def single_settings(served_system="adapter"):
    return Settings(vllm_model="translategemma", served_system=served_system)


class TestSettingsValidation:
    def test_hybrid_requires_base_label(self):
        with pytest.raises(ValidationError, match="TG_SERVED_SYSTEM"):
            Settings(vllm_adapter_model="tg-fa", served_system="adapter")

    def test_hybrid_with_base_is_valid(self):
        settings = hybrid_settings()
        assert settings.vllm_adapter_model == "tg-fa"
        assert settings.served_system is System.BASE

    def test_empty_adapter_model_is_unset(self):
        settings = Settings(vllm_adapter_model="", served_system="base")
        assert settings.vllm_adapter_model is None

    def test_single_system_unchanged(self):
        assert single_settings("adapter").served_system is System.ADAPTER
        assert single_settings("base").vllm_adapter_model is None

    def test_adapter_model_reads_the_documented_env_name(self, monkeypatch):
        # Regression: the field name derives TG_VLLM_ADAPTER_MODEL, but the
        # documented name (api/.env.example, runbook, prod .env) is
        # TG_VLLM_MODEL_ADAPTER — the first cutover was silently ignored.
        monkeypatch.setenv("TG_VLLM_MODEL_ADAPTER", "tg-fa")
        monkeypatch.setenv("TG_SERVED_SYSTEM", "base")
        settings = Settings()
        assert settings.vllm_adapter_model == "tg-fa"


class TestRouteSystem:
    def test_only_en_to_fa_goes_to_the_adapter(self):
        settings = hybrid_settings()
        assert settings.route_system("en", "fa") is System.ADAPTER

    def test_fa_to_en_goes_to_the_base(self):
        # The adapter cannot do fa→en (it echoes Persian); "bidirectional
        # EN-FA" only works through this routing.
        assert hybrid_settings().route_system("fa", "en") is System.BASE

    def test_other_pairs_go_to_the_base(self):
        settings = hybrid_settings()
        for source, target in [("ru", "fa"), ("zh", "fa"), ("en", "ru"), ("ru", "zh"), ("zh", "en")]:
            assert settings.route_system(source, target) is System.BASE

    def test_without_adapter_every_direction_is_the_served_system(self):
        adapter_settings = single_settings("adapter")
        assert adapter_settings.route_system("en", "fa") is System.ADAPTER
        assert adapter_settings.route_system("fa", "en") is System.ADAPTER
        base_settings = single_settings("base")
        assert base_settings.route_system("en", "fa") is System.BASE


class FakeProcessor:
    class _Tokenizer:
        def __call__(self, texts, add_special_tokens=False):
            if isinstance(texts, str):
                texts = [texts]
            return {"input_ids": [[1, 2] for _ in texts]}

        def decode(self, token_ids):
            return "x"

    def __init__(self):
        self.tokenizer = self._Tokenizer()


def make_engine(settings):
    engine = TranslationEngine(settings)
    engine.processor = FakeProcessor()
    engine._client = object()  # is_loaded only checks it is not None
    return engine


class TestModelNameSelection:
    def test_hybrid_adapter_uses_the_module_name(self):
        engine = make_engine(hybrid_settings())
        assert engine._model_name_for(System.ADAPTER) == "tg-fa"

    def test_hybrid_base_uses_the_base_name(self):
        engine = make_engine(hybrid_settings())
        assert engine._model_name_for(System.BASE) == "translategemma"

    def test_single_system_uses_one_name_for_everything(self):
        engine = make_engine(single_settings("adapter"))
        assert engine._model_name_for(System.ADAPTER) == "translategemma"
        assert engine._model_name_for(System.BASE) == "translategemma"


class TestSystemAllowed:
    def test_hybrid_allows_both(self):
        engine = make_engine(hybrid_settings())
        assert engine._system_allowed(System.ADAPTER)
        assert engine._system_allowed(System.BASE)

    def test_single_adapter_upstream_rejects_base(self):
        engine = make_engine(single_settings("adapter"))
        assert not engine._system_allowed(System.BASE)
        assert engine._system_allowed(System.ADAPTER)

    def test_single_base_upstream_rejects_adapter(self):
        engine = make_engine(single_settings("base"))
        assert not engine._system_allowed(System.ADAPTER)


def _capture_post(monkeypatch, engine, payloads):
    async def fake_post(path, payload):
        payloads.append(payload)
        return {
            "choices": [
                {"text": f"t{i}", "index": i, "finish_reason": "stop"}
                for i in range(len(payload["prompt"]))
            ]
        }

    monkeypatch.setattr(engine, "_post", fake_post)


def _run(coro):
    return asyncio.new_event_loop().run_until_complete(coro)


class TestCompletePayload:
    def test_complete_sends_the_given_model_name(self, monkeypatch):
        engine = make_engine(hybrid_settings())
        payloads = []
        _capture_post(monkeypatch, engine, payloads)
        texts = _run(engine._complete([[1], [2]], 64, "tg-fa"))
        assert texts == ["t0", "t1"]
        assert payloads[0]["model"] == "tg-fa"
        assert payloads[0]["prompt"] == [[1], [2]]


class TestTranslateEndToEnd:
    def _engine(self, monkeypatch, settings):
        engine = make_engine(settings)
        # Skip real rendering/tokenization; capture what generation gets.
        monkeypatch.setattr(
            engine, "_encode", lambda segments, system, src, tgt: [[1, 2] for _ in segments]
        )
        payloads = []
        _capture_post(monkeypatch, engine, payloads)
        return engine, payloads

    def test_hybrid_en_fa_uses_the_adapter(self, monkeypatch):
        engine, payloads = self._engine(monkeypatch, hybrid_settings())
        out = _run(engine.translate(["text"], System.ADAPTER, "en", "fa", 64, False))
        assert out == ["t0"]
        assert payloads[0]["model"] == "tg-fa"

    def test_hybrid_fa_en_uses_the_base(self, monkeypatch):
        engine, payloads = self._engine(monkeypatch, hybrid_settings())
        out = _run(engine.translate(["متن"], System.BASE, "fa", "en", 64, False))
        assert out == ["t0"]
        assert payloads[0]["model"] == "translategemma"

    def test_single_adapter_upstream_still_rejects_base(self, monkeypatch):
        engine, _ = self._engine(monkeypatch, single_settings("adapter"))
        with pytest.raises(ValueError, match="not what this upstream serves"):
            _run(engine.translate(["text"], System.BASE, "fa", "en", 64, False))


class TestResolve:
    def test_hybrid_routes_without_an_assertion(self):
        settings = hybrid_settings()
        resolved = _resolve(TranslationOptions(source_lang="en", target_lang="fa"), settings)
        assert resolved.system is System.ADAPTER
        resolved = _resolve(TranslationOptions(source_lang="fa", target_lang="en"), settings)
        assert resolved.system is System.BASE

    def test_hybrid_assertion_must_agree_with_the_route(self):
        settings = hybrid_settings()
        with pytest.raises(HTTPException) as exc:
            _resolve(
                TranslationOptions(system="adapter", source_lang="fa", target_lang="en"),
                settings,
            )
        assert exc.value.status_code == 400
        assert "base" in exc.value.detail

    def test_hybrid_assertion_agreeing_with_the_route_passes(self):
        settings = hybrid_settings()
        resolved = _resolve(
            TranslationOptions(system="base", source_lang="fa", target_lang="en"), settings
        )
        assert resolved.system is System.BASE

    def test_single_system_rejects_the_other_system(self):
        settings = single_settings("adapter")
        with pytest.raises(HTTPException) as exc:
            _resolve(TranslationOptions(system="base", source_lang="en", target_lang="fa"), settings)
        assert exc.value.status_code == 400

    def test_single_system_default_unchanged(self):
        settings = single_settings("adapter")
        resolved = _resolve(TranslationOptions(source_lang="en", target_lang="ru"), settings)
        assert resolved.system is System.ADAPTER
        assert resolved.source_lang == "en"
        assert resolved.target_lang == "ru"
