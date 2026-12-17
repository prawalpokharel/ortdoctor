"""Command line: ``ortdoctor``, ``ortdoctor check`` and ``ortdoctor explain``."""

from __future__ import annotations

import argparse
import codecs
import sys
from pathlib import Path

from . import facts
from .collect import collect
from .diagnose import diagnose, diagnose_log
from .environment import Environment, EnvironmentError_
from .render import render_json, render_report
from .report import CUDA

EXIT_OK = 0
EXIT_PROBLEM = 1
EXIT_USAGE = 2

_DESCRIPTION = """\
Explain why ONNX Runtime fell back to the CPU, and print the fix.

  ortdoctor                                examine this environment
  ortdoctor check model.onnx --require cuda   fail unless the model gets the provider
  ortdoctor explain error.log              explain an error message from another machine
"""


def _version() -> str:
    from . import __version__

    return __version__


def _common(parser: argparse.ArgumentParser, *, top: bool) -> None:
    default = None if top else argparse.SUPPRESS
    flag = False if top else argparse.SUPPRESS
    parser.add_argument(
        "--python",
        metavar="EXE",
        default=default,
        help="examine this Python interpreter in place of the one running ortdoctor",
    )
    parser.add_argument("--json", action="store_true", default=flag, help="print JSON")
    parser.add_argument(
        "--no-verify",
        action="store_true",
        default=flag,
        help="do not try the candidate fixes: no extra sessions are created",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ortdoctor",
        description=_DESCRIPTION,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"ortdoctor {_version()}")
    _common(parser, top=True)
    parser.add_argument(
        "--no-session",
        action="store_true",
        help="do not import ONNX Runtime or create a session. ortdoctor still reads files, "
        "runs ldconfig -p and nvidia-smi, and starts the examined interpreter to ask the "
        "loader for each library",
    )
    sub = parser.add_subparsers(dest="command", metavar="{check,explain}")

    check = sub.add_parser(
        "check",
        help="exit with status 1 unless a model's session gets the provider",
        description="Create a session for MODEL and exit with status 1 unless it gets the "
        "required provider. Meant for CI.",
    )
    check.add_argument("model", metavar="MODEL", help="path to an .onnx file")
    check.add_argument(
        "--require",
        metavar="PROVIDER",
        default="cuda",
        help="provider the session must get: cuda (the default), tensorrt, coreml, ... or a "
        "full name such as CUDAExecutionProvider",
    )
    check.add_argument(
        "--quiet",
        action="store_true",
        help="print one line only, and create the session once: nothing else is examined",
    )
    _common(check, top=False)

    explain = sub.add_parser(
        "explain",
        help="explain an ONNX Runtime error message",
        description="Explain ONNX Runtime log text from a file or from standard input. "
        "Nothing on this machine is examined.",
    )
    explain.add_argument(
        "file", metavar="FILE", nargs="?", default="-", help="a text file, or - for standard input"
    )
    explain.add_argument(
        "--json", action="store_true", default=argparse.SUPPRESS, help="print JSON"
    )
    return parser


def _environment(python: str | None) -> Environment:
    return Environment.for_python(python) if python else Environment.current()


def _doctor(args: argparse.Namespace) -> int:
    env = _environment(args.python)
    report = collect(env, session=not args.no_session, verify=not args.no_verify)
    diagnose(report)
    _write(render_json(report) if args.json else render_report(report))
    return EXIT_OK if report.ok else EXIT_PROBLEM


def _check(args: argparse.Namespace) -> int:
    try:
        provider = facts.provider_name(args.require)
    except ValueError as exc:
        _say(f"ortdoctor: {exc}")
        return EXIT_USAGE
    model = Path(args.model)
    if not model.is_file():
        _say(f"ortdoctor: no such model file: {args.model}")
        return EXIT_USAGE
    env = _environment(args.python)
    # --quiet prints one line, so the model's session is all it needs. Without
    # --json nothing else would be shown.
    brief = args.quiet and not args.json
    report = collect(
        env,
        provider=provider,
        model=str(model.resolve()),
        verify=not (brief or args.no_verify),
        ask_loader=not brief,
    )
    report.model = args.model
    diagnose(report)
    if args.json:
        _write(render_json(report))
    elif args.quiet or report.got_provider:
        got = ", ".join(report.probe.session_providers or []) or "no session"
        state = "ok" if report.got_provider else "FAILED"
        _write(f"{state}: {args.model}: required {provider}, session has {got}\n")
        if report.got_provider and not args.quiet:
            warnings = [f for f in report.findings if f.severity != "info"]
            if warnings:
                _write("\n" + render_report(report, facts=False))
    else:
        _write(render_report(report))
    return EXIT_OK if report.got_provider else EXIT_PROBLEM


_BOMS = (
    # UTF-32 first: its little-endian mark starts with the UTF-16 one.
    (codecs.BOM_UTF32_LE, "utf-32"),
    (codecs.BOM_UTF32_BE, "utf-32"),
    (codecs.BOM_UTF8, "utf-8-sig"),
    (codecs.BOM_UTF16_LE, "utf-16"),
    (codecs.BOM_UTF16_BE, "utf-16"),
)


def decode_log(raw: bytes) -> str:
    """Log bytes as text, whatever wrote them.

    Windows PowerShell 5.1 writes ``>`` redirects as UTF-16 with a byte order
    mark, so the mark decides first. Text without a mark is UTF-16 when every
    other byte is zero, and UTF-8 otherwise. Nothing here raises: bytes that
    are not valid become the replacement character.
    """
    for mark, encoding in _BOMS:
        if raw.startswith(mark):
            return raw.decode(encoding, errors="replace")
    sample = raw[:4096]
    pairs = len(sample) // 2
    if pairs >= 8:
        even, odd = sample[0::2].count(0), sample[1::2].count(0)
        if odd * 10 >= pairs * 6 and even * 20 <= pairs:
            return raw.decode("utf-16-le", errors="replace")
        if even * 10 >= pairs * 6 and odd * 20 <= pairs:
            return raw.decode("utf-16-be", errors="replace")
    return raw.decode("utf-8", errors="replace")


def _explain(args: argparse.Namespace) -> int:
    # Bytes are read, not text: a log can hold anything, and the terminal's
    # encoding would stop at the first byte that is not valid in it.
    if args.file == "-":
        if sys.stdin is None:
            _say("ortdoctor: standard input is closed. Give a file name, or pipe the log in.")
            return EXIT_USAGE
        raw = getattr(sys.stdin, "buffer", None)
        text = sys.stdin.read() if raw is None else decode_log(raw.read())
    else:
        try:
            text = decode_log(Path(args.file).read_bytes())
        except OSError as exc:
            _say(f"ortdoctor: cannot read {args.file}: {exc.strerror or exc}")
            return EXIT_USAGE
    report = diagnose_log(text)
    _write(render_json(report) if args.json else render_report(report))
    return EXIT_PROBLEM if report.findings else EXIT_OK


def _write(text: str) -> None:
    """Print ``text``. With standard output closed there is nowhere to print to."""
    if sys.stdout is not None:
        sys.stdout.write(text)


def _say(message: str) -> None:
    """Print a message for the person on standard error, unless that is closed."""
    if sys.stderr is not None:
        print(message, file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "check":
            if args.no_session:
                parser.error("check always creates a session: --no-session does not apply")
            return _check(args)
        if args.command == "explain":
            return _explain(args)
        return _doctor(args)
    except EnvironmentError_ as exc:
        _say(f"ortdoctor: {exc}")
        return EXIT_USAGE
    except BrokenPipeError:
        return EXIT_PROBLEM


__all__ = ["CUDA", "build_parser", "main"]
