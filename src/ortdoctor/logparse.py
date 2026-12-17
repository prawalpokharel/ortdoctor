"""Pull the cause out of what ONNX Runtime printed.

ONNX Runtime reports a failed provider on its own logger and then quietly
creates the session on the CPU. The useful part is one line among several
long ones. The patterns here were written against log lines copied from
public issue threads; ``tests/fixtures/logs`` has each one with its source.
"""

from __future__ import annotations

import re
import string
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field

# Every search here reads the text once, however the text is built: a log can
# be one long line of JSON or megabytes of base64. Three rules keep it so.
#
# 1. A phrase is found by its fixed text with str.find. The variable part
#    beside it is read up to the fixed text before or after it, and never
#    further than a set number of characters, so no character is read for two
#    phrases.
# 2. Every repeat in a regular expression has an upper bound.
# 3. Each list is filled without repeats and stops at _ITEM_LIMIT items, so
#    memory does not grow with the text.
_COLOUR = re.compile(r"\x1b\[[0-9;]{0,32}[A-Za-z]")
# "Failed to load library <provider library> with error: <name>: cannot open
# shared object file: No such file or directory"
_FAILED_TEXT = "Failed to load library "
_WITH_ERROR = " with error: "
_CANNOT_OPEN_TEXT = ": cannot open shared object file"
_NO_SUCH_FILE_TEXT = _CANNOT_OPEN_TEXT + ": No such file or directory"
_UNDEFINED_SYMBOL_TEXT = ": undefined symbol: "
_NAME_CHARS = string.ascii_letters + string.digits + "_+.-"
_SONAME = re.compile(r".+\.so(?:\.\d+)*")  # only ever tried on a name of _NAME_LIMIT or less
_NAME_LIMIT = 255  # the longest file name most file systems allow
_PATH_LIMIT = 4096
_EXCERPT_LIMIT = 400  # the longest phrase key_lines quotes from one line
_ITEM_LIMIT = 64  # the most libraries, failures or symbols kept from one log
_LINES_READ = 4096  # the most lines key_lines reads for its few phrases
# CTranslate2 words the same failure differently; it is the same loader problem.
_NOT_FOUND_OR_LOADED = re.compile(
    r"Library (?P<name>[A-Za-z0-9_+.\-]{1,255}) is not found or cannot be loaded"
)
_REQUIRE = re.compile(r"Require cuDNN (?P<cudnn>\d{1,4})\.\* and CUDA (?P<cuda>\d{1,4})\.\*")
_NOT_AVAILABLE = re.compile(
    r"Specified provider '(?P<provider>\w{1,100})' is not in available provider names\.\s{0,8}"
    r"Available providers: '(?P<available>[^'\n]{0,2000})'"
)
# "CUDA failure 100: <message> ; GPU=0 ; hostname=... ; file=... ; line=282 ; expr=cuInit(0);"
_GPU_START = re.compile(r"(?P<api>CUDA|CUBLAS|CUDNN|CUFFT) failure (?P<code>\d{1,9}): ")
_GPU_MARK = " ; GPU="
_GPU_AFTER_MARK = re.compile(r"-?\d{1,20} ; hostname=")
_GPU_EXPR = " ; expr="
_LOADLIBRARY = re.compile(
    r"LoadLibrary failed with error (?P<code>\d{1,9}) \"[^\"\n]{0,500}\" when trying to load "
    r"\"(?P<path>[^\"\n]{1,4096})\""
)
_FALLBACK_START = "Falling back to ["
_FALLBACK_END = "] and retrying"
_QUOTED = re.compile(r"'([^'\n]{1,255})'")
# "version `GLIBCXX_3.4.30' not found (required by <library>)"
_VERSION_MARK = "' not found (required by "
_PLUGIN = re.compile(
    r"Failed to register bundled CUDA plugin EP from (?P<path>\S{1,4096}?): (?P<why>.*)"
)
_NO_ATTRIBUTE = re.compile(r"module 'onnxruntime' has no attribute '(?P<attr>\w{1,200})'")
_CREATE_FAILED = re.compile(r"Failed to create (?P<provider>\w{1,64}?ExecutionProvider)")


@dataclass(frozen=True)
class MissingLibrary:
    name: str
    while_loading: str | None  # the library that asked for it, when the log says


@dataclass(frozen=True)
class GpuFailure:
    api: str  # CUDA, CUBLAS, CUDNN or CUFFT
    code: int
    message: str
    expr: str


@dataclass
class ParsedLog:
    missing: list[MissingLibrary] = field(default_factory=list)
    required_cuda: int | None = None
    required_cudnn: int | None = None
    not_available: dict[str, list[str]] = field(default_factory=dict)
    gpu_failures: list[GpuFailure] = field(default_factory=list)
    loadlibrary: list[tuple[int, str]] = field(default_factory=list)
    fell_back_to: list[str] = field(default_factory=list)
    undefined_symbols: list[tuple[str, str]] = field(default_factory=list)
    version_not_found: list[tuple[str, str]] = field(default_factory=list)
    plugin_failure: str | None = None
    missing_attribute: str | None = None
    failed_providers: list[str] = field(default_factory=list)
    cuda_path_set_but_failed: bool = False
    key_lines: list[str] = field(default_factory=list)

    @property
    def recognised(self) -> bool:
        return bool(
            self.missing
            or self.not_available
            or self.gpu_failures
            or self.loadlibrary
            or self.undefined_symbols
            or self.version_not_found
            or self.plugin_failure
            or self.missing_attribute
            or self.cuda_path_set_but_failed
        )


def _keep(items: dict, key, value=None) -> bool:
    """Add ``key`` unless it is there or ``items`` is full. False: stop looking for more."""
    if key not in items:
        if len(items) >= _ITEM_LIMIT:
            return False
        items[key] = value
    return len(items) < _ITEM_LIMIT


def plain(text: str | None) -> str:
    """The text without terminal colour codes. ONNX Runtime colours its log lines."""
    return _COLOUR.sub("", text or "")


def _shortened(text: str) -> str:
    """``text``, cut where it is longer than anything worth quoting from a log."""
    if len(text) <= _EXCERPT_LIMIT:
        return text
    return text[:_EXCERPT_LIMIT].rstrip() + " ..."


def _marks(text: str, fixed: str) -> Iterator[tuple[int, int, int]]:
    """Each place ``fixed`` is at, in order.

    Gives the end of the one before it (0 for the first), its own start, and
    the start of the next one (the end of the text for the last). What is read
    for one mark stays between those two, which is what keeps a search linear.
    """
    before = 0
    at = text.find(fixed)
    while at >= 0:
        following = text.find(fixed, at + len(fixed))
        yield before, at, len(text) if following < 0 else following
        before = at + len(fixed)
        at = following


def _lines_with(text: str, mark: re.Pattern[str]) -> Iterator[str]:
    """Each line of ``text`` that has a match of ``mark``, once and in order."""
    done = -1
    for m in mark.finditer(text):
        if m.start() < done:
            continue
        start = text.rfind("\n", 0, m.start()) + 1
        end = text.find("\n", m.end())
        done = len(text) if end < 0 else end
        yield text[start:done].rstrip("\r")


def _any_of(*fixed: str) -> re.Pattern[str]:
    return re.compile("|".join(re.escape(text) for text in fixed))


def _word_before(text: str, end: int, limit: int, floor: int = 0) -> str:
    """The run of non-space characters that ends at ``end``.

    It is at most ``limit`` long and does not start before ``floor``.
    """
    chunk = text[max(floor, end - limit, 0) : end]
    if not chunk or chunk[-1].isspace():
        return ""
    return chunk.rsplit(None, 1)[-1]


def _word_after(text: str, start: int, limit: int, ceiling: int | None = None) -> str:
    """The run of non-space characters from ``start``, not past ``ceiling``."""
    end = start + limit if ceiling is None else min(start + limit, ceiling)
    chunk = text[start:end]
    if not chunk or chunk[0].isspace():
        return ""
    return chunk.split(None, 1)[0]


def _name_at_end(word: str) -> str:
    """The file name ``word`` ends with: its last run of name characters."""
    return word[len(word.rstrip(_NAME_CHARS)) :]


def _soname_at_end(word: str) -> str | None:
    """``libcublasLt.so.12`` from a word that ends with it, else ``None``."""
    name = _name_at_end(word)
    return name if _SONAME.fullmatch(name) else None


def _failed_to_load(text: str) -> Iterator[tuple[str, str]]:
    """ONNX Runtime's own report of a library it could not load.

    Gives the missing library and the library that asked for it, from each
    "Failed to load library <asker> with error: <missing>: cannot open shared
    object file".
    """
    for _before, at, following in _marks(text, _FAILED_TEXT):
        begin = at + len(_FAILED_TEXT)
        asker = _word_after(text, begin, _PATH_LIMIT, following)
        detail = begin + len(asker) + len(_WITH_ERROR)
        if not asker or not text.startswith(_WITH_ERROR, begin + len(asker)):
            continue
        line_end = text.find("\n", detail, following)
        if line_end < 0:
            line_end = following
        floor = detail
        found = text.find(_CANNOT_OPEN_TEXT, floor, line_end)
        while found >= 0:
            name = _soname_at_end(_word_before(text, found, _NAME_LIMIT, floor))
            if name:
                yield name, asker
                break
            floor = found + len(_CANNOT_OPEN_TEXT)
            found = text.find(_CANNOT_OPEN_TEXT, floor, line_end)


def _cannot_open(text: str) -> Iterator[str]:
    """Each library named in front of "cannot open shared object file"."""
    for before, at, _following in _marks(text, _CANNOT_OPEN_TEXT):
        name = _soname_at_end(_word_before(text, at, _NAME_LIMIT, before))
        if name:
            yield name


def _not_found_or_loaded(text: str) -> Iterator[str]:
    for m in _NOT_FOUND_OR_LOADED.finditer(text):
        if _SONAME.fullmatch(m.group("name")):
            yield m.group("name")


def _undefined_symbols(text: str) -> Iterator[tuple[str, str]]:
    for before, at, following in _marks(text, _UNDEFINED_SYMBOL_TEXT):
        lib = _word_before(text, at, _PATH_LIMIT, before)
        symbol = _word_after(text, at + len(_UNDEFINED_SYMBOL_TEXT), _PATH_LIMIT, following)
        if lib and symbol:
            yield lib, symbol


def _gpu_failure_spans(line: str) -> Iterator[tuple[re.Match[str], int, str | None]]:
    """Each "<API> failure <code>: <message> ; GPU=" on one line.

    Gives the match of the start, where the message ends, and the ``expr``
    value when the rest of ONNX Runtime's line follows before the next one.
    """
    at = 0
    for _before, mark, following in _marks(line, _GPU_MARK):
        start = _GPU_START.search(line, at, mark)
        at = mark + len(_GPU_MARK)
        if start is None:
            continue
        value = None
        if _GPU_AFTER_MARK.match(line, at, following):
            expr = line.find(_GPU_EXPR, at, following)
            end = line.find(";", expr + len(_GPU_EXPR), following) if expr >= 0 else -1
            if end >= 0:
                value = line[expr + len(_GPU_EXPR) : end]
                at = end + 1
        yield start, mark, value


def _gpu_failures(line: str) -> Iterator[GpuFailure]:
    for start, mark, expr in _gpu_failure_spans(line):
        if expr is not None:
            yield GpuFailure(
                api=start.group("api"),
                code=int(start.group("code")),
                message=_shortened(line[start.end() : mark].strip()),
                expr=_shortened(expr.strip()),
            )


def _gpu_failure_excerpt(line: str) -> str | None:
    for start, mark, _value in _gpu_failure_spans(line):
        return line[start.start() : mark]
    return None


def _version_spans(line: str) -> Iterator[tuple[int, int, str, str]]:
    """Each "version `X' not found (required by LIB)": start, end, X and LIB."""
    for before, at, following in _marks(line, _VERSION_MARK):
        floor = max(before, at - _NAME_LIMIT)
        start = max(line.rfind("version `", floor, at), line.rfind("version '", floor, at))
        if start < 0:
            continue
        version = line[start + len("version `") : at]
        lib_at = at + len(_VERSION_MARK)
        close = line.find(")", lib_at, min(following, lib_at + _PATH_LIMIT))
        if not version or "'" in version or close <= lib_at:
            continue
        yield start, close + 1, version, line[lib_at:close]


def _version_excerpt(line: str) -> str | None:
    for start, end, _version, _lib in _version_spans(line):
        return line[start:end]
    return None


def _fell_back_to(line: str) -> Iterator[str]:
    """The providers named in "Falling back to ['A', 'B'] and retrying"."""
    for _before, at, following in _marks(line, _FALLBACK_START):
        begin = at + len(_FALLBACK_START)
        close = line.find("]", begin, min(following, begin + _PATH_LIMIT))
        if close >= 0 and line.startswith(_FALLBACK_END, close):
            for m in _QUOTED.finditer(line, begin, close):
                yield m.group(1)


def _no_such_file_excerpt(line: str) -> str | None:
    at = line.find(_NO_SUCH_FILE_TEXT)
    if at < 0:
        return None
    name = _name_at_end(_word_before(line, at, _NAME_LIMIT))
    return name + _NO_SUCH_FILE_TEXT if name else None


def _undefined_symbol_excerpt(line: str) -> str | None:
    for lib, symbol in _undefined_symbols(line):
        return f"{lib}{_UNDEFINED_SYMBOL_TEXT}{symbol}"
    return None


_PER_LINE = (
    (_any_of(_GPU_MARK), _gpu_failures, "gpu_failures"),
    (_any_of(_FALLBACK_START), _fell_back_to, "fell_back_to"),
    (
        _any_of(_VERSION_MARK),
        lambda line: (found[2:] for found in _version_spans(line)),
        "version_not_found",
    ),
)


def parse_log(text: str | None) -> ParsedLog:
    text = plain(text)
    out = ParsedLog()

    # What ONNX Runtime itself said it could not load comes first, so that no
    # number of other "cannot open" lines in the same log can push it out.
    missing: dict[str, str | None] = {}
    for name, asker in _failed_to_load(text):
        if not _keep(missing, name, asker):
            break
    for names in (_cannot_open(text), _not_found_or_loaded(text)):
        if len(missing) >= _ITEM_LIMIT:
            break
        for name in names:
            if not _keep(missing, name):
                break
    out.missing = [MissingLibrary(name, asker) for name, asker in missing.items()]

    m = _REQUIRE.search(text)
    if m:
        out.required_cuda, out.required_cudnn = int(m.group("cuda")), int(m.group("cudnn"))

    for m in _NOT_AVAILABLE.finditer(text):
        available = [p.strip() for p in m.group("available").split(",") if p.strip()]
        if not _keep(out.not_available, m.group("provider"), available):
            break

    out.loadlibrary = _first(
        (int(m.group("code")), m.group("path")) for m in _LOADLIBRARY.finditer(text)
    )
    out.undefined_symbols = _first(_undefined_symbols(text))

    # These three read on to a closing mark, so each is kept to its own line.
    for mark, extract, field_name in _PER_LINE:
        setattr(
            out,
            field_name,
            _first(item for line in _lines_with(text, mark) for item in extract(line)),
        )

    m = _PLUGIN.search(text)
    if m:
        out.plugin_failure = _shortened(m.group("why").strip())
    m = _NO_ATTRIBUTE.search(text)
    if m:
        out.missing_attribute = m.group("attr")
    out.failed_providers = _first(m.group("provider") for m in _CREATE_FAILED.finditer(text))
    out.cuda_path_set_but_failed = "CUDA_PATH is set but CUDA wasnt able to be loaded" in text

    out.key_lines = key_lines(text)
    return out


def _first(items: Iterable) -> list:
    """The first ``_ITEM_LIMIT`` different items. Stops reading once it has them."""
    kept: dict = {}
    for item in items:
        if not _keep(kept, item):
            break
    return list(kept)


_EXCERPTS = (
    re.compile(r"Failed to load library \S{1,4096} with error: .*"),
    _gpu_failure_excerpt,
    re.compile(
        r"Failed to create \w{1,64}?ExecutionProvider\."
        r"(?: Require cuDNN \d{1,4}\.\* and CUDA \d{1,4}\.\*\.)?"
    ),
    re.compile(
        r"Specified provider '\w{1,100}' is not in available provider names\.\s{0,8}"
        r"Available providers: '[^'\n]{0,2000}'"
    ),
    re.compile(
        r"LoadLibrary failed with error \d{1,9} \"[^\"\n]{0,500}\" when trying to load "
        r"\"[^\"\n]{1,4096}\""
    ),
    _no_such_file_excerpt,
    re.compile(r"Library [A-Za-z0-9_+.\-]{1,255} is not found or cannot be loaded"),
    _undefined_symbol_excerpt,
    _version_excerpt,
    re.compile(r"Failed to register bundled CUDA plugin EP from .*"),
    re.compile(r"module 'onnxruntime' has no attribute '\w{1,200}'"),
    re.compile(r"CUDA_PATH is set but CUDA wasnt able to be loaded"),
)
# Fixed text that one of the excerpts above needs. Only lines with one of these
# are looked at, so a long log without them costs one pass.
_FAILED_LINE = _any_of(_FAILED_TEXT)
_WORTH_A_LOOK = _any_of(
    _FAILED_TEXT,
    _GPU_MARK,
    "Failed to create ",
    "Specified provider '",
    "LoadLibrary failed with error ",
    _NO_SUCH_FILE_TEXT,
    " is not found or cannot be loaded",
    _UNDEFINED_SYMBOL_TEXT,
    _VERSION_MARK,
    "Failed to register bundled CUDA plugin EP from ",
    "module 'onnxruntime' has no attribute '",
    "CUDA_PATH is set but CUDA wasnt able to be loaded",
)


def _excerpt(raw: str) -> str | None:
    """The phrase worth quoting from one line, or ``None``."""
    for pattern in _EXCERPTS:
        if callable(pattern):
            found = pattern(raw)
        else:
            m = pattern.search(raw)
            found = m.group(0) if m else None
        if found:
            return re.sub(r"\s+", " ", _shortened(found)).strip().strip("`")
    return None


def key_lines(text: str, limit: int = 4) -> list[str]:
    """The few phrases that carry the cause, without timestamps and C++ paths.

    ONNX Runtime's own "Failed to load library" lines come first, whatever
    else the log has before them.
    """
    text = plain(text)
    out: dict[str, None] = {}
    for mark in (_FAILED_LINE, _WORTH_A_LOOK):
        for read, raw in enumerate(_lines_with(text, mark)):
            if len(out) >= limit or read >= _LINES_READ:
                break
            phrase = _excerpt(raw)
            if phrase:
                out.setdefault(phrase)
    return list(out)[:limit]


def tail(text: str | None, lines: int = 12) -> list[str]:
    """The last ``lines`` lines of ``text`` that are not blank."""
    text = text or ""
    rows: list[str] = []
    end = len(text)
    while end > 0 and len(rows) < lines:
        start = text.rfind("\n", 0, end)
        row = plain(text[start + 1 : end]).rstrip()
        if row.strip():
            rows.append(row)
        end = start
    return rows[::-1]
