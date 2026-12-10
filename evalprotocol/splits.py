"""Disjoint paired splits.

Selection bias is prevented structurally: the instances used to design or
select an algorithm must not be the instances used to report it.  Overlapping
seed ranges are rejected rather than warned about.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping, Sequence


@dataclass(frozen=True)
class SplitSpec:
    name: str
    seeds: Sequence[int]


@dataclass(frozen=True)
class SplitPlan:
    splits: Mapping[str, SplitSpec]

    @classmethod
    def from_ranges(cls, ranges: Mapping[str, Sequence[int]]) -> "SplitPlan":
        """Build a plan from ``{"dev": [start, count], ...}``."""
        specs = {}
        for name, value in ranges.items():
            start, count = int(value[0]), int(value[1])
            if count <= 0:
                raise ValueError(f"split {name}: count must be positive")
            specs[name] = SplitSpec(name, list(range(start, start + count)))
        plan = cls(specs)
        plan.validate()
        return plan

    def validate(self) -> None:
        seen: Dict[int, str] = {}
        for name, spec in self.splits.items():
            if not spec.seeds:
                raise ValueError(f"split {name} is empty")
            if len(set(spec.seeds)) != len(spec.seeds):
                raise ValueError(f"split {name} contains duplicate seeds")
            for seed in spec.seeds:
                if seed in seen:
                    raise ValueError(
                        f"seed {seed} appears in both {seen[seed]} and {name}; "
                        "splits must be disjoint")
                seen[seed] = name

    def seeds_of(self, name: str) -> List[int]:
        return list(self.splits[name].seeds)

    def describe(self) -> str:
        return "; ".join(
            f"{name}: {spec.seeds[0]}..{spec.seeds[-1]} ({len(spec.seeds)})"
            for name, spec in self.splits.items())
