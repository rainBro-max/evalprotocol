"""Loader for the UCI UJIIndoorLoc WiFi fingerprinting data set.

Source
------
J. Torres-Sospedra et al., *UJIIndoorLoc: A new multi-building and
multi-floor database for WLAN fingerprint-based indoor localization
problems*, UCI Machine Learning Repository, dataset 310.
https://archive.ics.uci.edu/dataset/310/ujiindoorloc

Structure
---------
Each row is one fingerprint: 520 WAP RSSI values (``100`` encodes "not
detected"), a UTM easting/northing pair in metres and the building/floor/space
label.  Samples are grouped into spatial units ``(building, floor, space)``; a
group becomes one paired instance when it holds at least two distinct
measurement positions.  The first half of the positions (by coordinate) forms
the *public* fingerprint library, and the remaining positions are the sealed
queries whose coordinates are the truth.  Library and query positions never
overlap, so a nearest-neighbour lookup cannot return the answer by
construction; the library is the calibration data an engineer would have
collected before testing.
"""
from __future__ import annotations

import csv
import hashlib
import os
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from ..types import Instance

UJI_ZIP_URL = "https://archive.ics.uci.edu/static/public/310/ujiindoorloc.zip"
UJI_FILES = {
    "trainingData.csv": (42725381, "45ca0128bd12019c"),
    "validationData.csv": (2381949, "5f90c536648cd657"),
}
CITATION = ("J. Torres-Sospedra et al., UJIIndoorLoc: A new multi-building and "
            "multi-floor database for WLAN fingerprint-based indoor "
            "localization problems, UCI Machine Learning Repository, "
            "dataset 310, doi:10.24432/C5MS59, 2014.")
DEFAULT_DATA_DIR = (Path(__file__).resolve().parents[2] / "data" / "public" /
                    "ujiindoorloc")
N_WAP = 520
MISSING_RSS = -110.0


def _ensure_uji(root: Path, download: bool) -> None:
    root.mkdir(parents=True, exist_ok=True)
    missing = []
    for name, (size, prefix) in UJI_FILES.items():
        path = root / name
        good = path.exists() and path.stat().st_size == size and \
            hashlib.sha256(path.read_bytes()).hexdigest().startswith(prefix)
        if not good:
            missing.append(name)
    if not missing:
        return
    if not download:
        raise FileNotFoundError("UJIIndoorLoc files missing; pass download=True")
    payload = None
    for _ in range(3):
        try:
            payload = urllib.request.urlopen(UJI_ZIP_URL, timeout=180).read()
            if payload:
                break
        except Exception:  # noqa: BLE001 - transient network failure
            payload = None
    if not payload:
        raise RuntimeError("could not download UJIIndoorLoc archive")
    tmp = root / "_uji.zip"
    tmp.write_bytes(payload)
    with zipfile.ZipFile(tmp) as zf:
        for name in missing:
            member = f"UJIndoorLoc/{name}"
            if member not in zf.namelist():
                raise RuntimeError(f"{member} missing from archive")
            (root / name).write_bytes(zf.read(member))
    tmp.unlink(missing_ok=True)
    for name in missing:
        size, prefix = UJI_FILES[name]
        if (root / name).stat().st_size != size or \
                not hashlib.sha256((root / name).read_bytes()).hexdigest().startswith(prefix):
            raise RuntimeError(f"checksum mismatch for {name}")


@dataclass
class UjiSample:
    rss: Tuple[float, ...]
    xy: Tuple[float, float]
    timestamp: int
    user: str
    phone: str


@dataclass
class UjiGroup:
    key: str
    building: int
    floor: int
    space: int
    samples: List[UjiSample]


@dataclass
class UjiData:
    groups: Dict[str, UjiGroup]
    sha256: Dict[str, str] = field(default_factory=dict)
    n_rows: int = 0


def _read_rows(root: Path, name: str) -> List[Dict[str, str]]:
    with open(root / name, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def load_uji(data_dir: Optional[os.PathLike] = None,
             download: bool = True,
             split_by: str = "space") -> UjiData:
    """Load UJIIndoorLoc and group rows into spatial units.

    ``split_by`` selects the grouping unit: ``"space"`` gives
    ``(building, floor, space)`` groups; ``"floor"`` gives
    ``(building, floor)`` groups.
    """
    root = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
    _ensure_uji(root, download)
    digests = {n: hashlib.sha256((root / n).read_bytes()).hexdigest()
               for n in UJI_FILES}
    rows = _read_rows(root, "trainingData.csv") + _read_rows(root, "validationData.csv")
    if not rows:
        raise ValueError("no UJIIndoorLoc rows parsed")

    # The release stores coordinates as UTM easting/northing in metres
    # (LONGITUDE ~ -7.7e3, LATITUDE ~ 4.865e6), not as degrees.
    rss_cols = [f"WAP{i:03d}" for i in range(1, N_WAP + 1)]
    groups: Dict[str, UjiGroup] = {}
    for idx, r in enumerate(rows):
        b, f, s = int(r["BUILDINGID"]), int(r["FLOOR"]), int(r["SPACEID"])
        key = f"B{b}F{f}S{s}" if split_by == "space" else f"B{b}F{f}"
        rss = tuple(MISSING_RSS if float(r[c]) >= 100.0 else float(r[c])
                    for c in rss_cols)
        xy = (float(r["LONGITUDE"]), float(r["LATITUDE"]))
        sample = UjiSample(rss, xy, int(float(r["TIMESTAMP"])), r["USERID"],
                           r["PHONEID"])
        if key not in groups:
            groups[key] = UjiGroup(key, b, f, s, [])
        groups[key].samples.append(sample)

    for g in groups.values():
        g.samples.sort(key=lambda s: s.timestamp)
    return UjiData(groups, digests, len(rows))


def _position_key(sample: UjiSample) -> Tuple[float, float]:
    return (round(sample.xy[0], 1), round(sample.xy[1], 1))


def _positions(group: UjiGroup) -> Dict[Tuple[float, float], List[UjiSample]]:
    pos: Dict[Tuple[float, float], List[UjiSample]] = {}
    for s in group.samples:
        pos.setdefault(_position_key(s), []).append(s)
    return pos


def uji_splits(data: UjiData, min_positions: int = 2, min_queries: int = 3
               ) -> Tuple[List[str], Dict[int, str]]:
    """Split spatial groups into dev/validation/test and return usable keys.

    A spatial unit is usable when it contains at least two distinct
    measurement positions, so that the public library (first half of the
    positions) and the sealed queries (second half) never share a coordinate.
    Without that separation a nearest-neighbour lookup could return the
    query's own location and the error would be zero by construction.
    """
    keys = []
    for key in sorted(data.groups):
        pos = _positions(data.groups[key])
        if len(pos) < min_positions:
            continue
        ordered = sorted(pos)
        mid = max(1, len(ordered) // 2)
        n_q = sum(len(pos[p]) for p in ordered[mid:])
        if n_q >= min_queries:
            keys.append(key)
    split_of: Dict[int, str] = {}
    n = len(keys)
    for i in range(n):
        split_of[i] = "dev" if i < n // 3 else ("validation" if i < 2 * n // 3 else "test")
    return keys, split_of


def uji_instance_factory(data: UjiData, keys: Sequence[str],
                         split_of: Mapping[int, str]):
    """Build paired instances: one spatial unit -> library + sealed queries."""
    def factory(seed: int, split: str) -> Instance:
        if split_of.get(seed) != split:
            raise ValueError(f"seed {seed} is not assigned to {split}")
        group = data.groups[keys[seed]]
        pos = _positions(group)
        ordered = sorted(pos)
        mid = max(1, len(ordered) // 2)
        lib = [s for p in ordered[:mid] for s in pos[p]]
        qry = [s for p in ordered[mid:] for s in pos[p]]
        library = tuple((s.rss, s.xy) for s in lib)
        queries = tuple(s.rss for s in qry)
        inputs = {"library": library, "queries": queries,
                  "n_wap": N_WAP}
        return Instance(
            seed=seed, split=split, inputs=inputs,
            truth=tuple(s.xy for s in qry),
            valid=tuple(True for _ in qry),
            meta={"group": group.key, "building": group.building,
                  "floor": group.floor, "space": group.space,
                  "n_positions": len(ordered), "n_library": len(lib),
                  "n_queries": len(qry), "source": CITATION})
    return factory
