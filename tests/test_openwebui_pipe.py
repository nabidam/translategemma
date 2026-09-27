"""Exercise the OpenWebUI translation pipe (scripts/openwebui_pipe.py) — the
deterministic pseudo-model front end generated from scripts/translation_core.py.

v0.11.3 specifics these tests pin down (verified against the v0.11.3 source,
backend/open_webui/functions.py::generate_function_chat_completion):
- The pipe is called as ``pipe(body, __user__, __chat_id__, __message_id__,
  __files__, __event_emitter__, ...)``; only parameters present in the
  method signature are passed.
- ``__files__`` is ``metadata['files']`` — the same item list the tool's
  ``__files__`` receives (frontend file dicts), so resolution and file
  reading behave exactly as in the tool.
- With ``stream=True`` (the chat default) a returned sync generator is
  consumed line by line; each plain-string line is wrapped by the framework
  into an OpenAI delta chunk. The pipe must therefore yield plain text.
- A plain string return is wrapped into a single chunk (stream) or a full
  completion (non-stream) by the framework.
- Pipe replies are plain assistant messages (no tool-call marker), so the
  core's history fallback must run with include_assistant_history=False or
  "translate this" re-translates the previous pipe reply.
"""

import asyncio
import importlib.util
import sys
import types
from pathlib import Path

import pytest

MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "openwebui_pipe.py"


# ---------------------------------------------------------------------------
# Hermetic stubs (same as the tool suite): requests + pydantic come from the
# OpenWebUI container in production.
# ---------------------------------------------------------------------------


def _install_stubs(monkeypatch):
    class _FieldInfo:
        def __init__(self, default=None, **kwargs):
            self.default = default

    def Field(default=None, **kwargs):
        return _FieldInfo(default)

    class BaseModel:
        def __init__(self, **kwargs):
            for name, value in vars(type(self)).items():
                if name.startswith("_") or not isinstance(value, _FieldInfo):
                    continue
                setattr(self, name, kwargs.get(name, value.default))

    pydantic_stub = types.ModuleType("pydantic")
    pydantic_stub.BaseModel = BaseModel
    pydantic_stub.Field = Field
    monkeypatch.setitem(sys.modules, "pydantic", pydantic_stub)

    requests_stub = types.ModuleType("requests")
    requests_stub.post = None  # tests replace it
    monkeypatch.setitem(sys.modules, "requests", requests_stub)


def _load_pipe(monkeypatch):
    _install_stubs(monkeypatch)
    spec = importlib.util.spec_from_file_location("owui_pipe_under_test", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_capturing_backend(module, calls, translation="TRANSLATION_OUTPUT"):
    """`translation` may be a str or a callable(payload) -> str, so one
    stub can answer the main call and the per-row table-cell calls
    differently."""
    def fake_post(url, json=None, timeout=None):
        json_body = dict(json)
        calls.append(json_body)
        value = translation(json_body) if callable(translation) else translation

        class FakeResp:
            status_code = 200

            def json(self):
                return {"translation": value}

        return FakeResp()

    module.requests.post = fake_post


def _chats_stub(monkeypatch, captured):
    class FakeChats:
        @staticmethod
        async def add_message_files_by_id_and_message_id(chat_id, message_id, files):
            captured.append((chat_id, message_id, files))
            return files

    chats_mod = types.ModuleType("open_webui.models.chats")
    chats_mod.Chats = FakeChats
    models_mod = types.ModuleType("open_webui.models")
    open_webui_mod = types.ModuleType("open_webui")
    monkeypatch.setitem(sys.modules, "open_webui", open_webui_mod)
    monkeypatch.setitem(sys.modules, "open_webui.models", models_mod)
    monkeypatch.setitem(sys.modules, "open_webui.models.chats", chats_mod)


def _run_pipe(module, valves=None, body=None, **kwargs):
    pipe = module.Pipe()
    if valves:
        for key, value in valves.items():
            setattr(pipe.valves, key, value)
    if body is None:
        body = {"messages": [], "stream": False}
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(pipe.pipe(body=body, **kwargs))
    finally:
        loop.close()


def user_msg(text):
    return {"role": "user", "content": [{"type": "text", "text": text}]}


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestReplyShape:
    def test_message_text_non_stream_returns_translation(self, monkeypatch):
        module = _load_pipe(monkeypatch)
        calls = []
        _make_capturing_backend(module, calls)
        sentence = "The quick brown fox jumps over the lazy dog."
        body = {"messages": [user_msg(sentence)], "stream": False}
        out = _run_pipe(module, body=body)
        assert out == "TRANSLATION_OUTPUT"
        # Short single line: direct mode.
        assert calls[0]["text"] == sentence
        assert calls[0]["split_sentences"] is False

    def test_stream_returns_text_generator(self, monkeypatch):
        module = _load_pipe(monkeypatch)
        calls = []
        long_doc = "\n\n".join(f"Paragraph {i} of the document. " * 40 for i in range(3))
        _make_capturing_backend(module, calls, translation=long_doc)
        body = {"messages": [user_msg(long_doc)], "stream": True}
        out = _run_pipe(module, body=body)
        assert not isinstance(out, str)
        chunks = list(out)
        assert all(isinstance(c, str) and c for c in chunks)
        assert "".join(chunks) == long_doc

    def test_stream_chunks_bounded(self, monkeypatch):
        module = _load_pipe(monkeypatch)
        _make_capturing_backend(
            module, [], translation="word " * 2000
        )  # one 10k-char line, no paragraph breaks
        body = {"messages": [user_msg("some input text")], "stream": True}
        chunks = list(_run_pipe(module, body=body))
        assert "".join(chunks) == "word " * 2000
        assert all(len(c) <= 1500 for c in chunks)


class TestResolution:
    def test_system_prompt_never_translated(self, monkeypatch):
        module = _load_pipe(monkeypatch)
        calls = []
        _make_capturing_backend(module, calls)
        messages = [
            {"role": "system", "content": "You are a helpful assistant with secrets."},
            user_msg("translate this"),
        ]
        out = _run_pipe(module, body={"messages": messages, "stream": False})
        assert "Nothing to translate" in out
        assert calls == []

    def test_nothing_to_translate_error(self, monkeypatch):
        module = _load_pipe(monkeypatch)
        calls = []
        _make_capturing_backend(module, calls)
        out = _run_pipe(module, body={"messages": [user_msg("translate this")], "stream": False})
        assert "Nothing to translate" in out
        # The no-text reply is now a guide that teaches the language syntax.
        assert "to English" in out and "/translate en fa <text>" in out
        assert calls == []

    def test_no_text_guide_localized_persian(self, monkeypatch):
        module = _load_pipe(monkeypatch)
        out = _run_pipe(module, body={"messages": [user_msg("متن بالا را ترجمه کن")], "stream": False})
        assert "ترجمه" in out
        assert "به انگلیسی" in out

    def test_unreadable_file_error(self, monkeypatch):
        module = _load_pipe(monkeypatch)
        calls = []
        _make_capturing_backend(module, calls)
        captured = []
        _chats_stub(monkeypatch, captured)
        out = _run_pipe(
            module,
            body={"messages": [user_msg("translate this")], "stream": False},
            __files__=[{"type": "file", "id": "f1", "name": "doc.md"}],
        )
        assert "The attached file (doc.md) has no readable text yet" in out
        assert "Using Entire Document" in out
        assert calls == []
        assert captured == []

    def test_attached_file_item_resolved(self, monkeypatch):
        module = _load_pipe(monkeypatch)
        calls = []
        _make_capturing_backend(module, calls)
        files = [
            {
                "type": "file",
                "id": "f1",
                "name": "doc.md",
                "file": {"data": {"content": "First paragraph of the document."}},
            }
        ]
        out = _run_pipe(
            module,
            body={"messages": [user_msg("translate this")], "stream": False},
            __files__=files,
        )
        assert out == "TRANSLATION_OUTPUT"
        assert calls[0]["text"] == "First paragraph of the document."

    def test_previous_pipe_reply_not_retranslated(self, monkeypatch):
        # Pipe-mode regression: the previous reply is plain assistant text
        # with no tool-call marker, so the tool-mode relay detection cannot
        # see it. include_assistant_history=False is what keeps "translate
        # this" latching onto the original user sentence instead.
        module = _load_pipe(monkeypatch)
        calls = []
        _make_capturing_backend(module, calls)
        messages = [
            user_msg("The quick brown fox jumps over the lazy dog."),
            {"role": "assistant", "content": "سگ قهوه‌ای تیز از روی لاک‌پشت تنبل می‌پرد."},
            user_msg("translate this"),
        ]
        _run_pipe(module, body={"messages": messages, "stream": False})
        assert calls[0]["text"] == "The quick brown fox jumps over the lazy dog."

    def test_translate_command_overrides_languages(self, monkeypatch):
        module = _load_pipe(monkeypatch)
        calls = []
        _make_capturing_backend(module, calls)
        messages = [user_msg("/translate en ru some words to translate")]
        _run_pipe(module, body={"messages": messages, "stream": False})
        assert calls[0]["source_lang"] == "en"
        assert calls[0]["target_lang"] == "ru"
        assert calls[0]["text"] == "some words to translate"

    def test_translate_command_single_code_is_target(self, monkeypatch):
        module = _load_pipe(monkeypatch)
        calls = []
        _make_capturing_backend(module, calls)
        messages = [user_msg("/translate fa some words to translate")]
        _run_pipe(module, body={"messages": messages, "stream": False})
        assert calls[0]["source_lang"] == "en"  # detected
        assert calls[0]["target_lang"] == "fa"
        assert calls[0]["text"] == "some words to translate"


class TestDirection:
    """Smart default direction against the deployed model's capability
    matrix: source auto-detected; target defaults to Persian (en -> any
    active target, non-en -> fa only). Unsupported pairs and Persian
    input (nothing to translate) get a localized guide instead of a
    silently echoed source."""

    RU_DOC = "Это довольно длинное русское предложение для надёжного определения языка."
    FA_DOC = "زبان فارسی یکی از زیباترین زبان‌های جهان است و دارای آواهای منحصربه‌فردی می‌باشد."
    EN_DOC = "The quick brown fox jumps over the lazy dog."

    def test_english_input_flips_to_persian(self, monkeypatch):
        module = _load_pipe(monkeypatch)
        calls = []
        _make_capturing_backend(module, calls)
        _run_pipe(module, body={"messages": [user_msg(self.EN_DOC)], "stream": False})
        assert calls[0]["source_lang"] == "en"
        assert calls[0]["target_lang"] == "fa"

    def test_persian_input_gets_same_language_guide_no_call(self, monkeypatch):
        # The target defaults to Persian (product default), so Persian
        # input with no named target is a same-language guide (in the
        # user's language — the message is Persian), never a silent echo.
        module = _load_pipe(monkeypatch)
        calls = []
        _make_capturing_backend(module, calls)
        out = _run_pipe(module, body={"messages": [user_msg(self.FA_DOC)], "stream": False})
        assert calls == []
        assert "از پیش فارسی" in out

    def test_persian_input_to_english_translates(self, monkeypatch):
        # Hybrid serving (2026-09-18): fa→en routes to the stock base —
        # the former "always Persian" echo is fixed, so this translates.
        module = _load_pipe(monkeypatch)
        calls = []
        _make_capturing_backend(module, calls)
        out = _run_pipe(module, body={"messages": [user_msg(self.FA_DOC + " to English")], "stream": False})
        assert out == "TRANSLATION_OUTPUT"
        assert calls[0]["source_lang"] == "fa"
        assert calls[0]["target_lang"] == "en"

    def test_russian_input_translates_to_persian(self, monkeypatch):
        # The target defaults to Persian for every source (product
        # default): no guide, it just translates ru→fa.
        module = _load_pipe(monkeypatch)
        calls = []
        _make_capturing_backend(module, calls)
        out = _run_pipe(module, body={"messages": [user_msg(self.RU_DOC)], "stream": False})
        assert out == "TRANSLATION_OUTPUT"
        assert calls[0]["text"] == self.RU_DOC
        assert calls[0]["source_lang"] == "ru"
        assert calls[0]["target_lang"] == "fa"

    def test_persian_user_message_translates_russian_doc(self, monkeypatch):
        # A bare Persian "translate the above" on a Russian doc: the doc's
        # script decides the source; the target defaults to Persian.
        module = _load_pipe(monkeypatch)
        calls = []
        _make_capturing_backend(module, calls)
        messages = [user_msg(self.RU_DOC), user_msg("متن بالا را ترجمه کن")]
        out = _run_pipe(module, body={"messages": messages, "stream": False})
        assert out == "TRANSLATION_OUTPUT"
        assert calls[0]["source_lang"] == "ru"
        assert calls[0]["target_lang"] == "fa"

    def test_followup_to_english_translates(self, monkeypatch):
        # The stateless answer to a guide: just "to English" — the Russian
        # doc comes back from history and is translated ru→en (hybrid
        # serving, 2026-09-18; the pre-2.8 behaviour was the
        # unsupported-pair guide).
        module = _load_pipe(monkeypatch)
        calls = []
        _make_capturing_backend(module, calls)
        messages = [
            user_msg(self.RU_DOC),
            {"role": "assistant", "content": "guide..."},
            user_msg("to English"),
        ]
        out = _run_pipe(module, body={"messages": messages, "stream": False})
        assert out == "TRANSLATION_OUTPUT"
        assert calls[0]["source_lang"] == "ru"
        assert calls[0]["target_lang"] == "en"

    def test_followup_persian_directive_to_english_translates(self, monkeypatch):
        # A Persian "به انگلیسی" follow-up is parsed as a directive like
        # its English twin: the Russian doc is translated ru→en.
        module = _load_pipe(monkeypatch)
        calls = []
        _make_capturing_backend(module, calls)
        messages = [
            user_msg(self.RU_DOC),
            {"role": "assistant", "content": "guide..."},
            user_msg("به انگلیسی"),
        ]
        out = _run_pipe(module, body={"messages": messages, "stream": False})
        assert out == "TRANSLATION_OUTPUT"
        assert calls[0]["source_lang"] == "ru"
        assert calls[0]["target_lang"] == "en"

    def test_inline_target_with_pasted_text(self, monkeypatch):
        module = _load_pipe(monkeypatch)
        calls = []
        _make_capturing_backend(module, calls)
        messages = [user_msg("hello world there to Persian")]
        _run_pipe(module, body={"messages": messages, "stream": False})
        assert calls[0]["text"] == "hello world there to Persian"
        assert calls[0]["target_lang"] == "fa"

    def test_inactive_language_guide(self, monkeypatch):
        module = _load_pipe(monkeypatch)
        calls = []
        _make_capturing_backend(module, calls)
        out = _run_pipe(
            module, body={"messages": [user_msg("to German")], "stream": False}
        )
        assert calls == []
        assert "German" in out and "not an active language" in out

    def test_same_language_guide(self, monkeypatch):
        module = _load_pipe(monkeypatch)
        calls = []
        _make_capturing_backend(module, calls)
        messages = [user_msg(self.EN_DOC), user_msg("to English")]
        out = _run_pipe(module, body={"messages": messages, "stream": False})
        assert calls == []
        assert "already in English" in out

    def test_user_valve_target_beats_flip(self, monkeypatch):
        module = _load_pipe(monkeypatch)
        calls = []
        _make_capturing_backend(module, calls)
        _run_pipe(
            module,
            body={"messages": [user_msg(self.EN_DOC)], "stream": False},
            __user__={"id": "u1", "valves": {"target_lang": "ru"}},
        )
        assert calls[0]["target_lang"] == "ru"

    def test_user_valve_target_zh_translates(self, monkeypatch):
        # Hybrid serving (2026-09-18): a personal default target (ru→zh)
        # is a supported pair — it translates, no guide.
        module = _load_pipe(monkeypatch)
        calls = []
        _make_capturing_backend(module, calls)
        out = _run_pipe(
            module,
            body={"messages": [user_msg(self.RU_DOC)], "stream": False},
            __user__={"id": "u1", "valves": {"target_lang": "zh"}},
        )
        assert out == "TRANSLATION_OUTPUT"
        assert calls[0]["source_lang"] == "ru"
        assert calls[0]["target_lang"] == "zh"

    def test_system_fallback_target_silences_guide(self, monkeypatch):
        module = _load_pipe(monkeypatch)
        calls = []
        _make_capturing_backend(module, calls)
        _run_pipe(
            module,
            valves={"DEFAULT_TARGET_LANG": "fa"},
            body={"messages": [user_msg(self.RU_DOC)], "stream": False},
        )
        assert calls[0]["source_lang"] == "ru"
        assert calls[0]["target_lang"] == "fa"

    def test_legacy_en_fa_defaults_read_as_auto(self, monkeypatch):
        # Pre-2.6 saved valves (en, fa) must not force an English source on
        # Persian text — the legacy pair is the "auto" marker. Persian
        # input then lands in the same-language guide, not a Persian echo.
        module = _load_pipe(monkeypatch)
        calls = []
        _make_capturing_backend(module, calls)
        out = _run_pipe(
            module,
            valves={"DEFAULT_SOURCE_LANG": "en", "DEFAULT_TARGET_LANG": "fa"},
            body={"messages": [user_msg(self.FA_DOC)], "stream": False},
        )
        assert calls == []
        assert "از پیش فارسی" in out

    def test_user_valves_dict_shape(self, monkeypatch):
        module = _load_pipe(monkeypatch)
        calls = []
        _make_capturing_backend(module, calls)
        messages = [user_msg("The quick brown fox jumps over the lazy dog.")]
        _run_pipe(
            module,
            body={"messages": messages, "stream": False},
            __user__={"id": "u1", "valves": {"target_lang": "ru"}},
        )
        assert calls[0]["target_lang"] == "ru"

    def test_legacy_user_valve_pair_reads_as_auto(self, monkeypatch):
        # Personal valves saved in the pre-2.6 era kept the old default
        # pair (en, fa); read literally they pin EVERY message — Persian
        # and Russian input included — to English→Persian.
        module = _load_pipe(monkeypatch)
        calls = []
        _make_capturing_backend(module, calls)
        user = {"id": "u1", "valves": {"source_lang": "en", "target_lang": "fa"}}
        out = _run_pipe(
            module,
            body={"messages": [user_msg(self.FA_DOC)], "stream": False},
            __user__=user,
        )
        assert calls == []
        assert "از پیش فارسی" in out
        # Russian input with the legacy pair must fall to the supported
        # ru→fa default, not a silent en→fa pin.
        calls.clear()
        out = _run_pipe(
            module,
            body={"messages": [user_msg(self.RU_DOC)], "stream": False},
            __user__=user,
        )
        assert out == "TRANSLATION_OUTPUT"
        assert calls[0]["source_lang"] == "ru"
        assert calls[0]["target_lang"] == "fa"

    def test_user_valve_name_normalized(self, monkeypatch):
        # A personal valve saved with a language name, not a code, maps to
        # the code instead of being rejected as inactive.
        module = _load_pipe(monkeypatch)
        calls = []
        _make_capturing_backend(module, calls)
        _run_pipe(
            module,
            body={"messages": [user_msg(self.EN_DOC)], "stream": False},
            __user__={"id": "u1", "valves": {"target_lang": "Persian"}},
        )
        assert calls[0]["source_lang"] == "en"
        assert calls[0]["target_lang"] == "fa"


class TestDelivery:
    def test_success_attached_to_message(self, monkeypatch):
        module = _load_pipe(monkeypatch)
        calls = []
        _make_capturing_backend(module, calls)
        captured = []
        _chats_stub(monkeypatch, captured)
        _run_pipe(
            module,
            body={
                "messages": [user_msg("The quick brown fox jumps over the lazy dog.")],
                "stream": False,
            },
            __chat_id__="chat-1",
            __message_id__="msg-1",
            __user__={"id": "u1"},
        )
        assert len(captured) == 1
        chat_id, message_id, files = captured[0]
        assert (chat_id, message_id) == ("chat-1", "msg-1")
        entry = files[0]
        assert entry["name"] == "translation-fa.md"
        assert entry["type"] == "file"

    def test_attach_file_valve_off_skips_attachment(self, monkeypatch):
        module = _load_pipe(monkeypatch)
        calls = []
        _make_capturing_backend(module, calls)
        captured = []
        _chats_stub(monkeypatch, captured)
        out = _run_pipe(
            module,
            valves={"ATTACH_FILE": False},
            body={
                "messages": [user_msg("The quick brown fox jumps over the lazy dog.")],
                "stream": False,
            },
            __chat_id__="chat-1",
            __message_id__="msg-1",
            __user__={"id": "u1"},
        )
        assert out == "TRANSLATION_OUTPUT"
        assert captured == []

    def test_gateway_error_not_attached(self, monkeypatch):
        module = _load_pipe(monkeypatch)
        captured = []
        _chats_stub(monkeypatch, captured)

        class FakeResp:
            status_code = 502
            text = "upstream is down"

        module.requests.post = lambda url, json=None, timeout=None: FakeResp()
        out = _run_pipe(
            module,
            body={
                "messages": [user_msg("The quick brown fox jumps over the lazy dog.")],
                "stream": False,
            },
            __chat_id__="chat-1",
            __message_id__="msg-1",
            __user__={"id": "u1"},
        )
        assert out.startswith("Gateway Error (502):")
        assert captured == []

    def test_connection_error_not_attached(self, monkeypatch):
        # Regression: connection failures arrive as "Translation
        # connection error:" — a prefix the old error check missed, so a
        # file containing the error text got attached.
        module = _load_pipe(monkeypatch)
        captured = []
        _chats_stub(monkeypatch, captured)

        def boom(url, json=None, timeout=None):
            raise ConnectionError("connection refused")

        module.requests.post = boom
        out = _run_pipe(
            module,
            body={
                "messages": [user_msg("The quick brown fox jumps over the lazy dog.")],
                "stream": False,
            },
            __chat_id__="chat-1",
            __message_id__="msg-1",
            __user__={"id": "u1"},
        )
        assert out == "Translation connection error: connection refused"
        assert captured == []

    def test_empty_translation_not_attached(self, monkeypatch):
        # A 200 with an empty body is a failure too: no file, a visible
        # error instead of an empty reply.
        module = _load_pipe(monkeypatch)
        captured = []
        _chats_stub(monkeypatch, captured)

        class FakeResp:
            status_code = 200

            def json(self):
                return {"translation": ""}

        module.requests.post = lambda url, json=None, timeout=None: FakeResp()
        out = _run_pipe(
            module,
            body={
                "messages": [user_msg("The quick brown fox jumps over the lazy dog.")],
                "stream": False,
            },
            __chat_id__="chat-1",
            __message_id__="msg-1",
            __user__={"id": "u1"},
        )
        assert out == "The translator returned no text (empty response)."
        assert captured == []

    def test_status_events_emitted(self, monkeypatch):
        module = _load_pipe(monkeypatch)
        calls = []
        _make_capturing_backend(module, calls)
        events = []

        async def emitter(event):
            events.append(event)

        _run_pipe(
            module,
            body={
                "messages": [user_msg("The quick brown fox jumps over the lazy dog.")],
                "stream": False,
            },
            __event_emitter__=emitter,
        )
        # Two status chips plus the file-attachment event (ATTACH_FILE on).
        assert [e["type"] for e in events] == ["status", "status", "chat:message:files"]
        assert events[0]["data"]["done"] is False
        assert "Translating 9 words [en" in events[0]["data"]["description"]
        assert events[1]["data"]["done"] is True
        assert events[2]["data"]["files"][0]["name"] == "translation-fa.md"

    def test_stored_as_real_downloadable_file(self, monkeypatch):
        module = _load_pipe(monkeypatch)
        calls = []
        _make_capturing_backend(module, calls)

        class FakeFiles:
            @staticmethod
            async def insert_new_file(user_id, form):
                class Record:
                    id = form.id

                    def model_dump(self):
                        return {
                            "id": form.id,
                            "filename": form.filename,
                            "data": form.data,
                        }

                return Record()

        class FakeFileForm:
            def __init__(self, **kwargs):
                self.__dict__.update(kwargs)

        class FakeStorage:
            @staticmethod
            def upload_file(contents, filename, tags):
                return contents.read(), f"files/{filename}"

        files_mod = types.ModuleType("open_webui.models.files")
        files_mod.Files = FakeFiles
        files_mod.FileForm = FakeFileForm
        storage_mod = types.ModuleType("open_webui.storage.provider")
        storage_mod.Storage = FakeStorage
        models_mod = types.ModuleType("open_webui.models")
        storage_pkg = types.ModuleType("open_webui.storage")
        open_webui_mod = types.ModuleType("open_webui")
        monkeypatch.setitem(sys.modules, "open_webui", open_webui_mod)
        monkeypatch.setitem(sys.modules, "open_webui.models", models_mod)
        monkeypatch.setitem(sys.modules, "open_webui.models.files", files_mod)
        monkeypatch.setitem(sys.modules, "open_webui.storage", storage_pkg)
        monkeypatch.setitem(sys.modules, "open_webui.storage.provider", storage_mod)

        captured = []

        class FakeChats:
            @staticmethod
            async def add_message_files_by_id_and_message_id(chat_id, message_id, files):
                captured.append(files)
                return files

        chats_mod = types.ModuleType("open_webui.models.chats")
        chats_mod.Chats = FakeChats
        monkeypatch.setitem(sys.modules, "open_webui.models.chats", chats_mod)

        _run_pipe(
            module,
            body={
                "messages": [user_msg("The quick brown fox jumps over the lazy dog.")],
                "stream": False,
            },
            __chat_id__="chat-1",
            __message_id__="msg-1",
            __user__={"id": "u1"},
        )
        entry = captured[0][0]
        assert entry["id"] == entry["url"]  # file id: /files/{id}/content
        assert entry["file"]["data"]["content"] == "TRANSLATION_OUTPUT"


class TestStructureProtection:
    """OCR markdown with hosted image URLs and markdown tables (the other
    OpenWebUI model's output) must keep its exact image tags and table
    structure in the translated reply — pre-2.8 the pipe replaced each
    image tag with the (translated) alt text ("image" -> "تصویر") and lost
    the URL, and the MT model flattened tables into a run-on line."""

    def test_hosted_image_preserved_in_reply(self, monkeypatch):
        module = _load_pipe(monkeypatch)
        calls = []
        _make_capturing_backend(
            module,
            calls,
            translation="گزارش اینجا شروع می‌شود. [[IMG:1]] و اینجا تمام می‌شود.",
        )
        # The reported bug's shape: the OCR model's English markdown output
        # (hosted image URLs) is fed to the pipe; the target defaults to
        # Persian.
        doc = (
            "The report starts here.\n"
            "![image](http://192.168.100.10:7072/images/someimage.png)\n"
            "And it ends here."
        )
        out = _run_pipe(module, body={"messages": [user_msg(doc)], "stream": False})
        sent = calls[0]["text"]
        # The model sees the placeholder, never the URL or the alt word.
        assert "192.168.100.10" not in sent
        assert "![image]" not in sent
        assert "[[IMG:1]]" in sent
        # The exact tag is back in the reply, in the same place.
        assert out == (
            "گزارش اینجا شروع می‌شود. "
            "![image](http://192.168.100.10:7072/images/someimage.png) "
            "و اینجا تمام می‌شود."
        )

    def test_localized_token_restored_in_reply(self, monkeypatch):
        # The live model localizes the token's inside (measured 2026-09-18):
        # "[[IMG:1]]" came back as "[[ تصویر : 1 ]]". The number-anchored
        # restore still puts the exact tag back.
        module = _load_pipe(monkeypatch)
        calls = []
        _make_capturing_backend(
            module,
            calls,
            translation="گزارش اینجا شروع می‌شود. [[ تصویر : 1 ]] و اینجا تمام می‌شود.",
        )
        doc = (
            "The report starts here.\n"
            "![image](http://192.168.100.10:7072/images/someimage.png)\n"
            "And it ends here."
        )
        out = _run_pipe(module, body={"messages": [user_msg(doc)], "stream": False})
        assert out == (
            "گزارش اینجا شروع می‌شود. "
            "![image](http://192.168.100.10:7072/images/someimage.png) "
            "و اینجا تمام می‌شود."
        )

    def test_base64_image_not_sent_to_model(self, monkeypatch):
        module = _load_pipe(monkeypatch)
        calls = []
        _make_capturing_backend(module, calls)
        blob = "iVBORw0KGgo" * 100
        # English doc: the target defaults to Persian, so it translates
        # (no same-language no-op) and the image is protected.
        doc = f"Before the chart.\n![chart](data:image/png;base64,{blob})\nAfter the chart."
        _run_pipe(module, body={"messages": [user_msg(doc)], "stream": False})
        sent = calls[0]["text"]
        assert "iVBORw0KGgo" not in sent
        assert "data:image" not in sent
        assert "[[IMG:1]]" in sent

    def test_image_only_document_guides_without_call(self, monkeypatch):
        module = _load_pipe(monkeypatch)
        calls = []
        _make_capturing_backend(module, calls)
        blob = "iVBORw0KGgo" * 100
        out = _run_pipe(
            module,
            body={"messages": [user_msg(f"![](data:image/png;base64,{blob})")], "stream": False},
        )
        assert calls == []
        assert "Nothing to translate" in out

    def test_table_preserved_in_reply(self, monkeypatch):
        # Measured on the user's OCR sample (2026-09-18): the MT model
        # flattened the 5-column table into ONE run-on line and mangled
        # "10^(20)" to "10 20". Tables are protected like images and
        # restored verbatim (cell text stays in the source language).
        module = _load_pipe(monkeypatch)
        calls = []
        table = (
            "| Model | BLEU / EN-DE | BLEU / EN-FR |\n"
            "| --- | --- | --- |\n"
            "| ByteNet [18] | 23.75 |  |\n"
            "| Transformer (big) | **28.4** | **41.8** |"
        )
        _make_capturing_backend(
            module,
            calls,
            translation="جدول ۲.\n\n[[ جدول : 1 ]]\n\nپاراگراف بعد.",
        )
        doc = "Table 2 caption.\n\n" + table + "\n\nNext paragraph."
        out = _run_pipe(module, body={"messages": [user_msg(doc)], "stream": False})
        sent = calls[0]["text"]
        assert "ByteNet" not in sent
        assert "[[TBL:1]]" in sent
        assert out == "جدول ۲.\n\n" + table + "\n\nپاراگراف بعد."


class TestTableCellTranslation:
    """Valve TRANSLATE_TABLE_CELLS (off by default): per-row cell
    translation — the rows of each table go to the gateway in one call,
    joined by blank lines, and are rebuilt locally with verbatim fallback."""

    def test_valve_off_table_verbatim_single_call(self, monkeypatch):
        module = _load_pipe(monkeypatch)
        calls = []
        table = "| Model | BLEU |\n| --- | --- |\n| Base EN | 27.3 |"
        _make_capturing_backend(module, calls, translation="مستند\n\n[[TBL:1]]")
        out = _run_pipe(
            module, body={"messages": [user_msg("doc\n\n" + table)], "stream": False}
        )
        assert out == "مستند\n\n" + table
        assert len(calls) == 1

    def test_valve_on_rows_translated(self, monkeypatch):
        module = _load_pipe(monkeypatch)
        calls = []
        table = "| Model | BLEU |\n| --- | --- |\n| Base EN | 27.3 |"

        def respond(payload):
            if payload["text"].startswith("|"):
                return payload["text"].replace("Base EN", "پایه")
            return "مستند\n\n[[TBL:1]]"

        _make_capturing_backend(module, calls, translation=respond)
        out = _run_pipe(
            module,
            valves={"TRANSLATE_TABLE_CELLS": True},
            body={"messages": [user_msg("doc\n\n" + table)], "stream": False},
        )
        assert out == "مستند\n\n| Model | BLEU |\n| --- | --- |\n| پایه | 27.3 |"
        # One main call + one per-table call carrying both text rows.
        assert len(calls) == 2
        assert calls[1]["text"] == "| Model | BLEU |\n\n| Base EN | 27.3 |"

    def test_valve_on_row_mangled_falls_back(self, monkeypatch):
        module = _load_pipe(monkeypatch)
        calls = []
        table = "| a | b |\n| --- | --- |\n| 1 EN | 2 EN |"

        def respond(payload):
            if payload["text"].startswith("|"):
                return "a b merged"
            return "مستند\n\n[[TBL:1]]"

        _make_capturing_backend(module, calls, translation=respond)
        out = _run_pipe(
            module,
            valves={"TRANSLATE_TABLE_CELLS": True},
            body={"messages": [user_msg("doc\n\n" + table)], "stream": False},
        )
        assert out == "مستند\n\n" + table
