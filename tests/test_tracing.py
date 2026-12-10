from neurobase import tracing


def test_tracing_is_off_without_keys(monkeypatch):
    monkeypatch.setattr(tracing, "client", lambda: None)
    assert tracing.callbacks() == []
    with tracing.observe("anything") as observation:
        assert observation is None
    tracing.shutdown()
