import pytest

from kolega_code.cli.provider_registry import (
    DEEPSEEK_DEFAULT_MODEL,
    UI_DEFAULT_MODEL,
    UI_DEFAULT_PROVIDER,
    agent_role_provider_options,
    default_model_for_provider,
    get_ui_model,
    ui_model_options,
    ui_provider_options,
    ui_thinking_effort_options,
)
from kolega_code.config import ModelProvider
from kolega_code.llm.specs import MODEL_SPECS, get_model_specs


def test_mistral_native_models_are_discoverable_and_medium_35_is_default() -> None:
    assert ("Mistral AI", "mistral") in ui_provider_options()
    assert ("Mistral AI", "mistral") in agent_role_provider_options()
    options = ui_model_options("mistral")
    assert options[0] == ("Mistral Medium 3.5", "mistral-medium-3-5")
    assert default_model_for_provider(ModelProvider.MISTRAL) == "mistral-medium-3-5"
    assert {
        ("Mistral Medium 3.5", "mistral-medium-3-5"),
        ("Mistral Small 4", "mistral-small-2603"),
        ("Mistral Large 4", "mistral-large-4"),
        ("Mistral Large 3", "mistral-large-2512"),
    } <= set(options)
    assert [model for _label, model in options] == [model for provider, model in MODEL_SPECS if provider == "mistral"]
    assert len(options) == 21
    assert len({label for label, _model in options}) == len(options)

    for label, model in options:
        assert label != model
        option = get_ui_model("mistral", model)
        assert option is not None
        assert option.provider_label == "Mistral AI"
        assert option.api_key_env == "MISTRAL_API_KEY"
        assert option.context_length == get_model_specs("mistral", model)["context_length"]
        assert option.max_completion_tokens > 0
        assert option.model_label == label
    assert get_ui_model("mistral", "not-a-catalog-model") is None


def test_mistral_thinking_and_vision_selectors_follow_native_capabilities() -> None:
    assert ui_thinking_effort_options("mistral", "mistral-medium-3-5") == [("None", "none"), ("High", "high")]
    options = ui_model_options("mistral")
    vision_options = ui_model_options("mistral", vision_only=True)
    assert ("Mistral Medium 3.5", "mistral-medium-3-5") in vision_options
    assert vision_options == [
        (label, model) for label, model in options if get_model_specs("mistral", model).get("supports_vision")
    ]
    assert {model for _label, model in options} - {model for _label, model in vision_options} == {
        "codestral-2508",
        "codestral-latest",
        "mistral-code-latest",
    }
    for _label, model in options:
        option = get_ui_model("mistral", model)
        assert option is not None
        # Large 3 and the Ministral/Codestral families expose no native effort
        # control, and Large 4 lost its "none" level; the effort selector must
        # follow the catalog, not the id.
        if model in {"mistral-large-4", "mistral-large-4-0", "mistral-large-latest"}:
            assert ui_thinking_effort_options("mistral", model) == [
                ("Low", "low"),
                ("Medium", "medium"),
                ("High", "high"),
            ]
            assert option.default_thinking_effort == "high"
        elif get_model_specs("mistral", model).get("thinking_effort"):
            assert ui_thinking_effort_options("mistral", model) == [("None", "none"), ("High", "high")]
            assert option.default_thinking_effort == "none"
        else:
            assert ui_thinking_effort_options("mistral", model) == []
            assert option.default_thinking_effort is None


def test_kimi_k3_is_first_and_default_for_moonshot():
    assert ui_model_options(ModelProvider.MOONSHOT.value)[0] == ("Kimi K3", "kimi-k3")
    assert default_model_for_provider(ModelProvider.MOONSHOT) == "kimi-k3"
    assert ui_thinking_effort_options("moonshot", "kimi-k3") == [("Max", "max")]
    assert (UI_DEFAULT_PROVIDER, UI_DEFAULT_MODEL) == ("moonshot", "kimi-k3")


def test_moonshot_exposes_kimi_k31_pro():
    options = dict(ui_model_options(ModelProvider.MOONSHOT.value))

    assert options["Kimi K3.1 Pro"] == "kimi-k3.1-pro"
    assert options["Kimi K3.1 Pro (High-Speed)"] == "kimi-k3.1-pro-highspeed"
    assert ui_thinking_effort_options("moonshot", "kimi-k3.1-pro") == [
        ("Low", "low"),
        ("High", "high"),
        ("Max", "max"),
    ]
    assert ui_thinking_effort_options("moonshot", "kimi-k3.1-pro-highspeed") == [
        ("Low", "low"),
        ("High", "high"),
        ("Max", "max"),
    ]


def test_opus_5_is_selectable_and_default_for_anthropic() -> None:
    options = ui_model_options(ModelProvider.ANTHROPIC.value)

    assert options[:3] == [
        ("Claude Fable 5", "claude-fable-5"),
        ("Claude Opus 5", "claude-opus-5"),
        ("Claude Opus 4.8", "claude-opus-4-8"),
    ]
    assert default_model_for_provider(ModelProvider.ANTHROPIC) == "claude-opus-5"
    assert ui_thinking_effort_options("anthropic", "claude-opus-5") == [
        ("Low", "low"),
        ("Medium", "medium"),
        ("High", "high"),
        ("Extra high", "xhigh"),
        ("Max", "max"),
    ]
    # The Claude 5.1/5.5 generation is appended, so the provider-switch fallback
    # (options[0]) stays on Claude Fable 5.
    assert dict(options)["Claude Opus 5.5"] == "claude-opus-5-5"
    assert dict(options)["Claude Sonnet 5.5"] == "claude-sonnet-5-5"
    assert dict(options)["Claude Fable 5.1"] == "claude-fable-5-1"
    assert dict(options)["Claude Fable 5.2"] == "claude-fable-5-2"
    assert ui_thinking_effort_options("anthropic", "claude-sonnet-5-5") == [
        ("Low", "low"),
        ("Medium", "medium"),
        ("High", "high"),
        ("Extra high", "xhigh"),
        ("Max", "max"),
    ]


def test_kimi_coding_exposes_plan_specific_k3_models():
    assert ui_model_options(ModelProvider.KIMI_CODING.value) == [
        ("Kimi K3 (256K)", "k3"),
        ("Kimi K3-256K", "k3-256k"),
        ("Kimi for Coding", "kimi-for-coding"),
        ("Kimi for Coding (HighSpeed)", "kimi-for-coding-highspeed"),
        ("Kimi K3.1 Pro (256K)", "k3.1-pro"),
        ("Kimi K3.1 Pro (HighSpeed)", "k3.1-pro-highspeed"),
    ]
    assert default_model_for_provider(ModelProvider.KIMI_CODING) == "kimi-for-coding"
    assert ui_thinking_effort_options("kimi_coding", "k3") == [("Max", "max")]
    assert ui_thinking_effort_options("kimi_coding", "k3.1-pro") == [
        ("Low", "low"),
        ("High", "high"),
        ("Max", "max"),
    ]


def test_zai_exposes_glm_models_and_defaults_to_glm_53() -> None:
    assert ui_model_options(ModelProvider.ZAI.value) == [
        ("GLM-5.3", "glm-5.3"),
        ("GLM-5.3 Flash", "glm-5.3-flash"),
        ("GLM-5.2", "glm-5.2"),
        ("GLM-5.1", "glm-5.1"),
        ("GLM-5.4", "glm-5.4"),
    ]
    assert default_model_for_provider(ModelProvider.ZAI) == "glm-5.3"
    assert ui_thinking_effort_options("zai", "glm-5.3") == [("High", "high"), ("Max", "max")]


def test_astra_is_first_and_sol_is_default_for_openai_providers() -> None:
    expected = [
        ("GPT-6 Astra", "gpt-6-astra"),
        ("GPT-5.6 Sol", "gpt-5.6-sol"),
        ("GPT-5.6 Terra", "gpt-5.6-terra"),
        ("GPT-5.6 Luna", "gpt-5.6-luna"),
    ]

    for provider in (ModelProvider.OPENAI, ModelProvider.OPENAI_CHATGPT):
        assert ui_model_options(provider.value)[:4] == expected
        assert default_model_for_provider(provider) == "gpt-5.6-sol"
        assert ui_thinking_effort_options(provider.value, "gpt-6-astra") == [
            ("Low", "low"),
            ("Medium", "medium"),
            ("High", "high"),
            ("Extra high", "xhigh"),
            ("Max", "max"),
        ]

    assert ui_thinking_effort_options("openai", "gpt-5.6-sol") == [
        ("None", "none"),
        ("Low", "low"),
        ("Medium", "medium"),
        ("High", "high"),
        ("Extra high", "xhigh"),
        ("Max", "max"),
    ]

    # GPT-6 Sol / Luna / 6.1 Sol / 6.1 Terra / 6.2 Sol / 6.2 Astra are
    # appended, so the [:4] fallback head and the gpt-5.6-sol default above are
    # unchanged.
    for provider in (ModelProvider.OPENAI, ModelProvider.OPENAI_CHATGPT):
        options = dict(ui_model_options(provider.value))
        assert options["GPT-6 Sol"] == "gpt-6-sol"
        assert options["GPT-6 Luna"] == "gpt-6-luna"
        assert options["GPT-6.1 Sol"] == "gpt-6.1-sol"
        assert options["GPT-6.1 Terra"] == "gpt-6.1-terra"
        assert options["GPT-6.2 Sol"] == "gpt-6.2-sol"
        assert options["GPT-6.2 Astra"] == "gpt-6.2-astra"
        vision_options = dict(ui_model_options(provider.value, vision_only=True))
        assert vision_options["GPT-6.2 Sol"] == "gpt-6.2-sol"
        assert vision_options["GPT-6.2 Astra"] == "gpt-6.2-astra"
        for model in ("gpt-6.2-sol", "gpt-6.2-astra"):
            assert ui_thinking_effort_options(provider.value, model) == [
                ("Low", "low"),
                ("Medium", "medium"),
                ("High", "high"),
                ("Extra high", "xhigh"),
                ("Max", "max"),
            ]
    assert ui_thinking_effort_options("openai", "gpt-6.1-sol") == [
        ("Low", "low"),
        ("Medium", "medium"),
        ("High", "high"),
        ("Extra high", "xhigh"),
        ("Max", "max"),
    ]
    assert ui_thinking_effort_options("openai", "gpt-6.1-terra") == [
        ("None", "none"),
        ("Low", "low"),
        ("Medium", "medium"),
        ("High", "high"),
        ("Extra high", "xhigh"),
        ("Max", "max"),
    ]
    assert ui_thinking_effort_options("openai", "gpt-6-luna") == [
        ("None", "none"),
        ("Low", "low"),
        ("Medium", "medium"),
        ("High", "high"),
        ("Extra high", "xhigh"),
        ("Max", "max"),
    ]


def test_google_models_include_38_and_use_it_as_default() -> None:
    options = ui_model_options(ModelProvider.GOOGLE.value)

    assert options[:4] == [
        ("Gemini 3.8 Flash", "gemini-3.8-flash"),
        ("Gemini 3.7 Flash", "gemini-3.7-flash"),
        ("Gemini 3.6 Flash", "gemini-3.6-flash"),
        ("Gemini 3.5 Flash-Lite", "gemini-3.5-flash-lite"),
    ]
    assert default_model_for_provider(ModelProvider.GOOGLE) == "gemini-3.8-flash"
    assert ui_thinking_effort_options("google", "gemini-3.8-flash") == [
        ("Low", "low"),
        ("Medium", "medium"),
        ("High", "high"),
    ]
    assert ui_thinking_effort_options("google", "gemini-3.7-flash") == [
        ("Low", "low"),
        ("Medium", "medium"),
        ("High", "high"),
    ]
    assert ui_thinking_effort_options("google", "gemini-3.6-flash") == [
        ("Minimal", "minimal"),
        ("Low", "low"),
        ("Medium", "medium"),
        ("High", "high"),
    ]
    assert ui_thinking_effort_options("google", "gemini-3.5-flash-lite") == [
        ("Minimal", "minimal"),
        ("Low", "low"),
        ("Medium", "medium"),
        ("High", "high"),
    ]

    vision_options = dict(ui_model_options(ModelProvider.GOOGLE.value, vision_only=True))
    assert vision_options["Gemini 3.8 Flash"] == "gemini-3.8-flash"
    assert vision_options["Gemini 3.7 Flash"] == "gemini-3.7-flash"
    assert vision_options["Gemini 3.6 Flash"] == "gemini-3.6-flash"
    assert vision_options["Gemini 3.5 Flash-Lite"] == "gemini-3.5-flash-lite"


@pytest.mark.parametrize(
    "provider,model,label,efforts,default_effort,context,output,default_model",
    [
        (
            "google",
            "gemini-4-argon",
            "Gemini 4 Argon",
            ("low", "medium", "high"),
            "medium",
            1048576,
            65536,
            "gemini-3.8-flash",
        ),
        (
            "google",
            "gemini-4-hydrogen",
            "Gemini 4 Hydrogen",
            ("low", "medium", "high", "xhigh"),
            "high",
            1048576,
            65536,
            "gemini-3.8-flash",
        ),
        (
            "google",
            "gemini-4-carbon",
            "Gemini 4 Carbon",
            ("low", "medium", "high"),
            "medium",
            1048576,
            65536,
            "gemini-3.8-flash",
        ),
        (
            "google",
            "gemini-4-neon",
            "Gemini 4 Neon",
            ("low", "medium", "high", "xhigh"),
            "high",
            1048576,
            65536,
            "gemini-3.8-flash",
        ),
        ("xai", "grok-4.7", "Grok 4.7", ("low", "medium", "high", "xhigh"), "medium", 500000, 32768, "grok-4.5"),
    ],
)
def test_latest_native_models_are_selectable_without_changing_provider_defaults(
    provider: str,
    model: str,
    label: str,
    efforts: tuple[str, ...],
    default_effort: str,
    context: int,
    output: int,
    default_model: str,
) -> None:
    assert (label, model) in ui_model_options(provider)
    assert dict(ui_model_options(provider, vision_only=True))[label] == model
    assert default_model_for_provider(ModelProvider(provider)) == default_model
    option = get_ui_model(provider, model)
    assert option is not None
    assert option.model_label == label
    assert option.context_length == context
    assert option.max_completion_tokens == output
    assert option.thinking_efforts == efforts
    assert option.default_thinking_effort == default_effort
    assert [value for _label, value in ui_thinking_effort_options(provider, model)] == list(efforts)


def test_fireworks_ui_model_options_include_serverless_catalog():
    options = dict(ui_model_options("fireworks"))

    assert options["Kimi K3"] == "accounts/fireworks/models/kimi-k3"
    assert options["GLM-5.2"] == "accounts/fireworks/models/glm-5p2"
    assert options["GLM-5.1"] == "accounts/fireworks/models/glm-5p1"
    assert options["Kimi K2.7 Code"] == "accounts/fireworks/models/kimi-k2p7-code"
    assert options["DeepSeek V4 Pro"] == "accounts/fireworks/models/deepseek-v4-pro"
    assert options["DeepSeek V4 Flash"] == "accounts/fireworks/models/deepseek-v4-flash"
    assert options["MiniMax M3"] == "accounts/fireworks/models/minimax-m3"
    assert options["Qwen 3.7 Plus"] == "accounts/fireworks/models/qwen3p7-plus"
    assert options["Ember-1"] == "accounts/fireworks/models/ember-1"
    assert "Gemma 4 31B IT" not in options


def test_fireworks_default_model_is_glm_52():
    assert default_model_for_provider(ModelProvider.FIREWORKS) == "accounts/fireworks/models/glm-5p2"


def test_vision_only_model_options_follow_catalog_capabilities():
    fireworks = dict(ui_model_options("fireworks", vision_only=True))

    assert fireworks == {
        "Kimi K3": "accounts/fireworks/models/kimi-k3",
        "Kimi K2.7 Code": "accounts/fireworks/models/kimi-k2p7-code",
        "MiniMax M3": "accounts/fireworks/models/minimax-m3",
        "Ember-1": "accounts/fireworks/models/ember-1",
    }
    assert dict(ui_model_options("deepseek", vision_only=True)) == {
        "DeepSeek V4.1 Flash": "deepseek-flash",
    }


def test_deepseek_v41_flash_is_the_default() -> None:
    # The released V4.1 Flash is the provider default now that DeepSeek routes every
    # other first-party id to it. Settings falls back to the first option when
    # switching providers, so catalog order and PROVIDER_DEFAULT_MODEL must agree.
    assert ui_model_options("deepseek")[0] == ("DeepSeek V4.1 Flash", "deepseek-flash")
    assert default_model_for_provider(ModelProvider.DEEPSEEK) == DEEPSEEK_DEFAULT_MODEL == "deepseek-flash"
    assert dict(ui_model_options("deepseek"))["DeepSeek V4 Pro"] == "deepseek-v4-pro"


def test_ollama_cloud_smoke_model_is_available_without_live_call():
    options = ui_model_options("ollama_cloud")
    default = default_model_for_provider(ModelProvider.OLLAMA_CLOUD)

    assert default in {model for _label, model in options}
    assert get_model_specs(ModelProvider.OLLAMA_CLOUD.value, default)["max_completion_tokens"] > 0


def test_thinking_machines_models_are_selectable_and_inkling_is_default():
    options = ui_model_options(ModelProvider.THINKING_MACHINES.value)

    assert options == [
        ("Inkling", "thinkingmachines/Inkling"),
        ("Inkling Small", "thinkingmachines/Inkling-Small"),
        ("Inkling 2 Small", "thinkingmachines/Inkling-2-Small"),
        ("Inkling 2 Mini", "thinkingmachines/Inkling-2-Mini"),
    ]
    assert default_model_for_provider(ModelProvider.THINKING_MACHINES) == "thinkingmachines/Inkling"
    assert ui_thinking_effort_options("thinking_machines", "thinkingmachines/Inkling") == [
        ("None", "none"),
        ("Low", "low"),
        ("Medium", "medium"),
        ("High", "high"),
        ("Extra high", "xhigh"),
        ("Max", "max"),
    ]
    assert ui_thinking_effort_options("thinking_machines", "thinkingmachines/Inkling-Small") == [
        ("None", "none"),
        ("Low", "low"),
        ("Medium", "medium"),
        ("High", "high"),
        ("Extra high", "xhigh"),
        ("Max", "max"),
    ]
    assert ui_thinking_effort_options("thinking_machines", "thinkingmachines/Inkling-2-Small") == [
        ("None", "none"),
        ("Low", "low"),
        ("Medium", "medium"),
        ("High", "high"),
        ("Extra high", "xhigh"),
        ("Max", "max"),
    ]


def test_thinking_machines_models_support_vision():
    assert ui_model_options("thinking_machines", vision_only=True) == [
        ("Inkling", "thinkingmachines/Inkling"),
        ("Inkling Small", "thinkingmachines/Inkling-Small"),
        ("Inkling 2 Small", "thinkingmachines/Inkling-2-Small"),
        ("Inkling 2 Mini", "thinkingmachines/Inkling-2-Mini"),
    ]


def test_tinker_provider_lists_catalogued_bases_and_defaults_to_qwen3_8b():
    options = ui_model_options(ModelProvider.TINKER.value)

    assert options
    assert default_model_for_provider(ModelProvider.TINKER) == "Qwen/Qwen3-8B"


def test_tinker_inkling_bases_expose_named_effort_options(monkeypatch: pytest.MonkeyPatch):
    from kolega_code.cli import provider_registry
    from kolega_code.llm.specs import ThinkingEffortSpec

    model = "synthetic/Inkling-Test"
    monkeypatch.setitem(
        MODEL_SPECS,
        ("tinker", model),
        {
            "context_length": 65536,
            "max_completion_tokens": 32768,
            "input_budget": "window_minus_output",
            "default_temperature": 1.0,
            "supports_vision": True,
            "thinking_effort": ThinkingEffortSpec(
                options=("none", "low", "medium", "high", "xhigh", "max"),
                default="high",
                mode="tinker_native_effort",
            ),
        },
    )
    monkeypatch.setattr(
        provider_registry,
        "UI_MODEL_OPTIONS",
        [*provider_registry.UI_MODEL_OPTIONS, provider_registry._model_option(ModelProvider.TINKER, model)],
    )
    # Inkling bases expose the named effort set through the native renderer.
    assert ui_thinking_effort_options("tinker", model) == [
        ("None", "none"),
        ("Low", "low"),
        ("Medium", "medium"),
        ("High", "high"),
        ("Extra high", "xhigh"),
        ("Max", "max"),
    ]


def test_tinker_checkpoint_paths_resolve_through_wildcard_and_other_entry():
    from kolega_code.cli.tui.custom_model import CUSTOM_MODEL_SENTINEL, settings_model_options

    option = get_ui_model("tinker", "tinker://run-1:train:0/sampler_weights/000080")
    assert option is not None
    assert option.model == "tinker://run-1:train:0/sampler_weights/000080"
    assert option.api_key_env == "TINKER_API_KEY"
    assert option.context_length == 65536
    assert option.thinking_efforts == ()
    # The Settings picker offers the typed-id "Other…" entry for tinker.
    assert settings_model_options("tinker")[-1] == ("Other…", CUSTOM_MODEL_SENTINEL)


def test_dashscope_includes_qwen4_max_with_vision_and_effort() -> None:
    options = dict(ui_model_options(ModelProvider.DASHSCOPE.value))
    assert options["Qwen 4 Max"] == "qwen4-max"
    assert ui_model_options(ModelProvider.DASHSCOPE.value, vision_only=True) == [("Qwen 4 Max", "qwen4-max")]
    assert default_model_for_provider(ModelProvider.DASHSCOPE) == "qwen3-coder-plus"
