import os
import pytest


@pytest.mark.skipif(os.environ.get("DISTILL_KIT_RUN_HF_TESTS") != "1", reason="optional HF smoke test")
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


def test_get_models_root_without_env_uses_repo_or_anchor(tmp_path, monkeypatch):
    monkeypatch.delenv("SELFPLAY_MODELS_DIR", raising=False)
    monkeypatch.chdir(tmp_path)
    from model.hf_client import get_models_root

    root = get_models_root(anchor=tmp_path)

    assert root == tmp_path.resolve() / "models"
    assert root.exists()


