from __future__ import annotations

import pytest

import ortdoctor
from conftest import CPU_PROVIDERS
from ortdoctor import ProviderMismatch, assert_providers
from ortdoctor.environment import Environment
from ortdoctor.report import CPU, CUDA


class FakeSession:
    def __init__(self, providers):
        self._providers = providers

    def get_providers(self):
        return list(self._providers)


def test_passes_when_the_provider_is_in_use():
    session = FakeSession([CUDA, CPU])
    assert assert_providers(session, "cuda") is None
    assert_providers(session, "CUDAExecutionProvider", "cpu")


def test_raises_when_the_session_fell_back():
    session = FakeSession([CPU])
    with pytest.raises(ProviderMismatch) as exc:
        assert_providers(session, "cuda")
    assert str(exc.value) == (
        "session is running on CPUExecutionProvider, but CUDAExecutionProvider was required. "
        "Run `ortdoctor` in this environment for the cause and the fix."
    )
    assert exc.value.missing == [CUDA]
    assert exc.value.providers == [CPU]


def test_is_an_assertion_error():
    with pytest.raises(AssertionError):
        assert_providers(FakeSession([CPU]), "cuda")


def test_names_every_missing_provider():
    with pytest.raises(ProviderMismatch) as exc:
        assert_providers(FakeSession([CPU]), "tensorrt", "cuda", "cpu")
    assert exc.value.missing == ["TensorrtExecutionProvider", CUDA]


def test_bad_arguments():
    with pytest.raises(ValueError, match="at least one provider"):
        assert_providers(FakeSession([CPU]))
    with pytest.raises(ValueError, match="unknown provider"):
        assert_providers(FakeSession([CPU]), "gpu")


def test_explain_adds_the_diagnosis(machine, monkeypatch):
    machine.install_ort("onnxruntime", "1.30.0", cuda=None)
    machine.session([CPU], available=CPU_PROVIDERS)
    monkeypatch.setattr(Environment, "current", classmethod(lambda cls: machine.env()))
    with pytest.raises(ProviderMismatch) as exc:
        assert_providers(FakeSession([CPU]), "cuda", explain=True)
    text = str(exc.value)
    assert text.startswith("session is running on CPUExecutionProvider")
    assert "Problem: This ONNX Runtime build has no CUDA provider" in text
    assert "python -m pip install 'onnxruntime-gpu>=1.19,<1.27'" in text


def test_explain_never_hides_the_assertion(monkeypatch):
    def boom(cls):
        raise RuntimeError("no environment")

    monkeypatch.setattr(Environment, "current", classmethod(boom))
    with pytest.raises(ProviderMismatch, match="could not examine the environment"):
        assert_providers(FakeSession([CPU]), "cuda", explain=True)


def test_public_names():
    assert set(ortdoctor.__all__) == {"ProviderMismatch", "__version__", "assert_providers"}
