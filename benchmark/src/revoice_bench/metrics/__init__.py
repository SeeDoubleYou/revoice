"""Each metric module exposes `evaluate(clip, dub, ctx) -> MetricResult`."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Check:
    value: float | None
    threshold: float
    op: str  # "<=" or ">="

    @property
    def passed(self) -> bool | None:
        if self.value is None:
            return None
        return self.value <= self.threshold if self.op == "<=" else self.value >= self.threshold

    def to_dict(self) -> dict:
        return {"value": self.value, "threshold": self.threshold, "op": self.op, "pass": self.passed}


@dataclass
class MetricResult:
    name: str
    status: str = "ok"  # ok | skipped | error
    backend: str = ""
    summary: dict[str, Any] = field(default_factory=dict)
    checks: dict[str, Check] = field(default_factory=dict)
    per_segment: list[dict] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool | None:
        res = [c.passed for c in self.checks.values() if c.passed is not None]
        if self.status != "ok" or not res:
            return None
        return all(res)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "status": self.status,
            "backend": self.backend,
            "pass": self.passed,
            "summary": self.summary,
            "checks": {k: c.to_dict() for k, c in self.checks.items()},
            "per_segment": self.per_segment,
            "notes": self.notes,
        }


def skipped(name: str, why: str) -> MetricResult:
    return MetricResult(name=name, status="skipped", notes=[why])


def r(x: float | None, nd: int = 3) -> float | None:
    return None if x is None else round(float(x), nd)
