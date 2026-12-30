"""Shared internal formatting, script-safe JSON escaping, and atomic HTML writer."""

from __future__ import annotations

from fractions import Fraction
import json
from math import isfinite
import os
from pathlib import Path
import tempfile
from typing import Any

__all__ = [
    "fmt_num",
    "fmt_compact",
    "fmt_exact",
    "fmt_fraction",
    "escape_json_for_script",
    "write_html_atomic",
]


def _require_finite_float(val: object) -> float:
    if type(val) not in (int, float):
        raise ValueError(f"expected finite numeric value, got {val!r}")
    try:
        out = float(val)
    except OverflowError as exc:
        raise ValueError(f"numeric value outside binary64 range: {val!r}") from exc
    if not isfinite(out):
        raise ValueError(f"expected finite numeric value, got {val!r}")
    return out


def fmt_num(val: float | None, *, scale: float = 1.0) -> str:
    """Format an optional finite scalar for offline HTML tables/cards with strict validation."""
    if val is None:
        return "n/a"
    v = _require_finite_float(val) * _require_finite_float(scale)
    if not isfinite(v):
        raise ValueError(f"scaled numeric value is nonfinite: {v!r}")
    if abs(v) < 1e-300:
        return "0"
    return f"{v:.4g}"


def fmt_compact(val: float) -> str:
    """Format a finite float with 6 significant digits for axis ticks and cards."""
    return f"{_require_finite_float(val):.6g}"


def fmt_exact(val: float) -> str:
    """Format a finite float with full round-trip binary64 precision."""
    return repr(_require_finite_float(val))


def fmt_fraction(val: Fraction) -> str:
    """Format any exact Fraction as valid scientific/decimal text without OverflowError."""
    if not isinstance(val, Fraction):
        raise TypeError(f"expected Fraction, got {type(val).__name__!r}")
    try:
        return fmt_compact(float(val))
    except OverflowError:
        sign = "-" if val < 0 else ""
        a = abs(val)
        exp10 = int((a.numerator.bit_length() - a.denominator.bit_length()) * 0.3010299956639812)
        scaled = a / (Fraction(10) ** exp10) if exp10 >= 0 else a * (Fraction(10) ** (-exp10))
        while scaled >= 10:
            scaled /= 10
            exp10 += 1
        while scaled < 1:
            scaled *= 10
            exp10 -= 1
        return f"{sign}{float(scaled):.5g}e{exp10:+d}"


def escape_json_for_script(payload: dict[str, Any], *, compact: bool = True) -> str:
    """Serialize strict finite JSON safely for embedding inside an HTML <script> tag."""
    separators = (",", ":") if compact else None
    text = json.dumps(payload, allow_nan=False, separators=separators)
    return (
        text.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _coerce_text_path(path: str | os.PathLike[str]) -> Path:
    if not isinstance(path, (str, os.PathLike)):
        raise TypeError("path must be a str or os.PathLike[str]")
    raw = os.fspath(path)
    if not isinstance(raw, str):
        raise TypeError("path must resolve to str, not bytes")
    return Path(raw)


def write_html_atomic(path: str | os.PathLike[str], html: str) -> Path:
    """Atomically write UTF-8 HTML text to ``path``, creating parent directories as needed."""
    dest = _coerce_text_path(path)
    if not isinstance(html, str):
        raise TypeError("html must be a str")
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".csim_tmp_", suffix=".tmp", dir=dest.parent)
    fd_owned = True
    try:
        stream = os.fdopen(fd, "w", encoding="utf-8")
        fd_owned = False
        with stream:
            stream.write(html)
        os.replace(tmp, dest)
    finally:
        if fd_owned:
            try:
                os.close(fd)
            except OSError:
                pass
        if os.path.exists(tmp):
            os.unlink(tmp)
    return dest
