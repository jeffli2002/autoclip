from pathlib import Path

from backend.core.llm_manager import LLMManager
from backend.core.llm_providers import LLMProviderFactory, ProviderType


def test_deepseek_provider_is_registered_with_official_base_url():
    provider = LLMProviderFactory.create_provider(
        ProviderType.DEEPSEEK,
        "test_key",
        "deepseek-v4-flash",
    )

    assert str(provider.client.base_url).rstrip("/") == "https://api.deepseek.com"
    assert provider.get_available_models()[0].name == "deepseek-v4-flash"


def test_llm_manager_reads_deepseek_api_key(tmp_path: Path):
    manager = LLMManager(settings_file=tmp_path / "settings.json")
    manager.update_settings(
        {
            "llm_provider": "deepseek",
            "deepseek_api_key": "test_deepseek_key",
            "model_name": "deepseek-v4-flash",
        }
    )

    assert manager._get_api_key_for_provider(ProviderType.DEEPSEEK) == "test_deepseek_key"
    assert manager.get_current_provider_info()["display_name"] == "DeepSeek"


def test_openai_compatible_connection_test_accepts_any_non_empty_response(monkeypatch):
    provider = LLMProviderFactory.create_provider(
        ProviderType.DEEPSEEK,
        "test_key",
        "deepseek-v4-flash",
    )

    class Response:
        content = "OK"

    def fake_call(prompt, **kwargs):
        return Response()

    monkeypatch.setattr(provider, "call", fake_call)

    assert provider.test_connection() is True
