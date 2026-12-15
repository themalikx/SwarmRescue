from swarm_rescue.config import LLMSettings, load_settings


def test_missing_settings_are_named(monkeypatch, tmp_path):
    for k in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL", "VLM_MODEL"):
        monkeypatch.delenv(k, raising=False)
    s = load_settings(tmp_path / "missing.env")
    assert s.llm.missing() == ["LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL", "VLM_MODEL"]
    assert s.mission.n_drones >= 3


def test_the_placeholder_key_counts_as_missing():
    s = LLMSettings(base_url="http://x/v1", api_key="put-your-key-here", model="m", vlm_model="v")
    assert s.missing() == ["LLM_API_KEY"]
