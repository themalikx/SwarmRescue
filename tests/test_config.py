from swarm_rescue.config import load_settings


def test_defaults_to_mock(monkeypatch, tmp_path):
    monkeypatch.delenv("LLM_BACKEND", raising=False)
    s = load_settings(tmp_path / "missing.env")
    assert s.llm.backend == "mock"
    assert s.mission.n_drones >= 3
