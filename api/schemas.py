"""Request and response schemas for the TranslateGemma serving API."""

from pydantic import BaseModel, Field

from config import System

EXAMPLE_SOURCE = "The model relies on multi-query attention to process the genome sequence."
EXAMPLE_TARGET = "این مدل برای پردازش توالی ژنوم بر توجه چندپرسشی تکیه می‌کند."


class TranslationOptions(BaseModel):
    """Per-request overrides. Every field falls back to the server settings."""

    system: System | None = Field(
        default=None,
        description=(
            "Assert which system answers: 'base' or 'adapter'. The deployment "
            "routes each direction to a system (single-model upstreams answer "
            "everything as TG_SERVED_SYSTEM; hybrid upstreams serve en→fa with "
            "the adapter and every other direction with the base), so this "
            "selects nothing -- it fails the request with 400 when it disagrees "
            "with the system serving the requested direction, rather than "
            "silently answering as the other system. Omit it to accept whatever "
            "this deployment serves."
        ),
    )
    source_lang: str | None = Field(
        default=None, description="Source language code, e.g. 'en'. Defaults to TG_SOURCE_LANG."
    )
    target_lang: str | None = Field(
        default=None, description="Target language code, e.g. 'fa'. Defaults to TG_TARGET_LANG."
    )
    max_new_tokens: int | None = Field(
        default=None,
        gt=0,
        le=4096,
        description="Generation length cap. Defaults to TG_MAX_NEW_TOKENS.",
    )
    split_sentences: bool | None = Field(
        default=None,
        description=(
            "Structure-preserving chunk: split into blocks (paragraphs, "
            "headings, list/table lines), translate each, rejoin exactly with "
            "the original separators. Code fences and $$ math pass through "
            "verbatim. Every prompt is bounded by the upstream context window "
            "and the output budget, so an oversized document is always legal. "
            "Defaults to TG_SPLIT_SENTENCES. Leave off for single segments: "
            "the adapter was trained on whole segments."
        ),
    )


class Prompt(TranslationOptions):
    """A single text to translate."""

    text: str = Field(min_length=1)

    model_config = {
        "json_schema_extra": {
            "examples": [{"text": EXAMPLE_SOURCE, "source_lang": "en", "target_lang": "fa"}]
        }
    }


class BatchPrompt(TranslationOptions):
    """Several texts translated in one request, dispatched concurrently to vLLM."""

    texts: list[str] = Field(min_length=1)

    model_config = {
        "json_schema_extra": {
            "examples": [{"texts": [EXAMPLE_SOURCE], "source_lang": "en", "target_lang": "fa"}]
        }
    }


class TranslationResponse(BaseModel):
    translation: str
    system: System
    source_lang: str
    target_lang: str

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "translation": EXAMPLE_TARGET,
                    "system": "adapter",
                    "source_lang": "en",
                    "target_lang": "fa",
                }
            ]
        }
    }


class BatchTranslationResponse(BaseModel):
    translations: list[str]
    system: System
    source_lang: str
    target_lang: str

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "translations": [EXAMPLE_TARGET],
                    "system": "adapter",
                    "source_lang": "en",
                    "target_lang": "fa",
                }
            ]
        }
    }


class HealthResponse(BaseModel):
    """Kept key-compatible with the NLLB API so existing probes keep working."""

    translator: str

    model_config = {"json_schema_extra": {"examples": [{"translator": "OK"}]}}


class ModelInfoResponse(BaseModel):
    """What is actually served, so a translation can be attributed to a checkpoint.

    Reports only what this process knows first-hand. How the upstream was loaded
    (dtype, attention kernel, quantization) is vLLM's business and is not
    restated here: a gateway-side copy of those flags could disagree with the
    server that actually generated the text.
    """

    base_model_id: str
    served_system: System
    # The vLLM model names the two systems answer under. adapter_model is the
    # LoRA module name in a hybrid deployment (null when the upstream is a
    # single model): a response's `system` plus these names attributes the
    # text to the exact weights that generated it.
    vllm_model: str
    adapter_model: str | None = None
    adapter_path: str | None
    # The vLLM that generated the text, as "vllm:<base url>".
    upstream: str
    # Which rendering served_system is queried with -- the pair is prompted
    # differently on purpose (see prompting.py).
    use_training_rendering: bool
    stop_token_ids: list[int]
    stop_tokens: list[str]
    default_source_lang: str
    default_target_lang: str
    max_new_tokens: int
    do_sample: bool
    batch_size: int
    # The upstream context length the chunks are bounded by (probed, configured,
    # or the conservative fallback). Reported so a 400 "request has N input
    # tokens" can be checked against it at a glance.
    max_context_tokens: int
