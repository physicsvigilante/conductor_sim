"""Shared internal 3D Euclidean vector primitives for conductor_sim."""

from __future__ import annotations

from math import fsum, hypot, isfinite

from .model import Vector3

__all__ = [
    "add",
    "sub",
    "scale",
    "dot",
    "dot_exact_sum",
    "cross",
    "norm",
    "unit",
]


def add(a: Vector3, b: Vector3) -> Vector3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def sub(a: Vector3, b: Vector3) -> Vector3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def scale(a: Vector3, factor: float) -> Vector3:
    return (a[0] * factor, a[1] * factor, a[2] * factor)


def dot(a: Vector3, b: Vector3) -> float:
    return fsum((a[0] * b[0], a[1] * b[1], a[2] * b[2]))


def dot_exact_sum(a: Vector3, b: Vector3) -> float:
    return fsum((a[0] * b[0], a[1] * b[1], a[2] * b[2]))


def cross(a: Vector3, b: Vector3) -> Vector3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def norm(a: Vector3) -> float:
    return hypot(a[0], a[1], a[2])


def unit(a: Vector3, label: str = "vector") -> Vector3:
    x, y, z = a[0], a[1], a[2]
    if not (isfinite(x) and isfinite(y) and isfinite(z)):
        raise ValueError(f"{label} must be finite and non-zero")
    max_abs = max(abs(x), abs(y), abs(z))
    if max_abs == 0.0:
        raise ValueError(f"{label} must be finite and non-zero")
    if max_abs < 1e-300:
        s = float(1 << 100)
        x, y, z = x * s, y * s, z * s
    elif max_abs > 1e300:
        s = 2.0 ** -100
        x, y, z = x * s, y * s, z * s
    length = hypot(x, y, z)
    return (x / length, y / length, z / length)
