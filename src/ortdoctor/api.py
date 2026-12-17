"""The Python helper: assert that a session got the provider you asked for."""

from __future__ import annotations

from typing import Any

from . import facts


class ProviderMismatch(AssertionError):
    """A session is not running on a provider it was required to use."""

    def __init__(self, message: str, *, missing: list[str], providers: list[str]) -> None:
        super().__init__(message)
        self.missing = missing
        self.providers = providers


def assert_providers(session: Any, *required: str, explain: bool = False) -> None:
    """Raise :class:`ProviderMismatch` unless ``session`` uses every provider named.

    ``session`` is an ``onnxruntime.InferenceSession``, or anything else with a
    ``get_providers()`` method. Names can be short (``"cuda"``) or full
    (``"CUDAExecutionProvider"``).

    With ``explain=True`` the error message also has ortdoctor's diagnosis of
    the current environment. That creates a test session in a child process,
    so it takes a few seconds.
    """
    if not required:
        raise ValueError(
            "name at least one provider, for example assert_providers(session, 'cuda')"
        )
    wanted = [facts.provider_name(name) for name in required]
    providers = list(session.get_providers())
    missing = [name for name in wanted if name not in providers]
    if not missing:
        return
    message = (
        f"session is running on {', '.join(providers) or 'no provider'}, "
        f"but {', '.join(missing)} was required."
    )
    if explain:
        message += "\n\n" + _explain(missing[0])
    else:
        message += " Run `ortdoctor` in this environment for the cause and the fix."
    raise ProviderMismatch(message, missing=missing, providers=providers)


def _explain(provider: str) -> str:
    from .collect import collect
    from .diagnose import diagnose
    from .environment import Environment
    from .render import render_report

    try:
        report = collect(Environment.current(), provider=provider)
        diagnose(report)
        return render_report(report)
    except Exception as exc:  # the assertion must still be raised
        return f"(ortdoctor could not examine the environment: {type(exc).__name__}: {exc})"
