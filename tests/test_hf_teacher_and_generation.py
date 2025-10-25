import os
import pytest


@pytest.mark.xfail(reason="transformers not installed or heavy model; optional")
def test_hf_teacher_client_loads_and_caches(tmp_path, monkeypatch):
    # Ensure models/ cache directory is writable
    monkeypatch.setenv("SELFPLAY_MODELS_DIR", str(tmp_path / "models"))
    try:
        from model.hf_client import HFClient, get_models_root  # type: ignore
    except Exception:
        pytest.xfail("transformers not available")
    c = HFClient.get_cached("sshleifer/tiny-gpt2")
    root = get_models_root()
    assert os.path.exists(str(root))


@pytest.mark.xfail(reason="generation API not yet integrated; placeholder")
def test_generation_kv_cache_and_sampling_entropy_changes():
    # Placeholder to be replaced once generation API is added to student model.
    assert True


