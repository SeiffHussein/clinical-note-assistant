"""Smoke tests for settings: defaults, env overrides and secret handling.

`_env_file=None` makes each test ignore any real .env on the developer's machine.
"""

from cna.config import PROJECT_ROOT, Settings


def test_defaults_without_env(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    s = Settings(_env_file=None)
    assert s.llm_provider == "gemini"
    assert s.gemini_api_key is None
    assert s.seed == 42


def test_paths_live_under_project_root():
    s = Settings(_env_file=None)
    assert (PROJECT_ROOT / "pyproject.toml").exists()
    for path in (s.raw_dir, s.processed_dir, s.labels_dir, s.models_dir, s.reports_dir):
        assert path.is_relative_to(PROJECT_ROOT)


def test_env_overrides_and_empty_values_are_ignored(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "fake")
    monkeypatch.setenv("GEMINI_MODEL", "")  # empty -> keep default
    s = Settings(_env_file=None)
    assert s.llm_provider == "fake"
    assert s.gemini_model == Settings.model_fields["gemini_model"].default


def test_api_key_is_not_leaked_in_repr(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "super-secret-value")
    s = Settings(_env_file=None)
    assert "super-secret-value" not in repr(s)
    assert s.gemini_api_key.get_secret_value() == "super-secret-value"
