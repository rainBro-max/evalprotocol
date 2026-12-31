"""Loader for the public Aircraft Cabin Localization (ACL) data set.

Source
------
TUD-ITVS, *Aircraft Cabin Localization (ACL) Dataset*, Zenodo,
doi:10.5281/zenodo.18373850, CC BY 4.0.
https://github.com/TUD-ITVS/ACL-dataset

The released CSV rows contain columns that leak the answer (``true_range``,
``residual_range``, ``ref_x``, ``ref_y``).  This loader deliberately discards
them from the public view: only anchor coordinates and noisy measured ranges
cross into ``ProblemView``.  Sealed truth stays in ``Instance.truth``.
"""
from __future__ import annotations

import ast
import csv
import hashlib
import math
import os
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from ..types import Instance

DATA_FILES = {
    "anchor_positions.csv": (415, "c91fe397ff5992e3"),
    "uwb.csv": (1039123, "6ea2bdb4e41e8444"),
    "uwb_train.csv": (728603, "15eb1bff8e101c8e"),
    "uwb_test.csv": (310565, "9a8852cbd3f15a53"),
}
BLE_FILES = {
    "ble.csv": (4073403, "7debc88556e6f274"),
}
RAW_BASE = ("https://raw.githubusercontent.com/TUD-ITVS/ACL-dataset/"
            "main/data/csv/")
CITATION = ("TUD-ITVS and P. Schwarzbach, Aircraft Cabin Localization (ACL) "
            "Dataset, Zenodo, doi:10.5281/zenodo.18373850, 2026.")

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "public"
LEAKY_COLUMNS = ("true_range", "residual_range", "ref_x", "ref_y")


def _float_list(raw: str) -> List[float]:
    """Parse a stringified list that may contain ``nan`` literals."""
    try:
        return [float(v) for v in ast.literal_eval(raw)]
    except (ValueError, SyntaxError):
        return [float(v) if v.strip().lower() != "nan" else float("nan")
                for v in raw.strip().strip("[]").split(",")]


@dataclass
class ACLMeasurement:
    """One tag position: eight anchor ranges plus sealed coordinates."""

    anchors: Tuple[Tuple[float, float], ...]
    ranges: Tuple[float, ...]
    truth: Tuple[float, float]
    valid: bool
    timestamp: str


@dataclass
class ACLData:
    """Parsed ACL data set, grouped by measurement position.

    ``mess_id`` (T01..T19) is a fixed spot in the cabin measured repeatedly
    over time, not a moving track: every row of one group shares the same
    reference coordinate.  The attribute keeps the name ``trajectories`` for
    backward compatibility; the statistical unit is a position.
    """

    trajectories: Dict[str, List[ACLMeasurement]]
    anchors: Dict[str, Tuple[float, float]]
    data_dir: Path
    sha256: Dict[str, str] = field(default_factory=dict)

    @property
    def n_rows(self) -> int:
        return sum(len(v) for v in self.trajectories.values())

    def trajectory_ids(self) -> List[str]:
        return sorted(self.trajectories)


def _ensure_files(data_dir: Path, download: bool,
                  files: Mapping[str, Tuple[int, str]] = DATA_FILES) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    for name, (size, prefix) in files.items():
        path = data_dir / name
        good = path.exists() and path.stat().st_size == size and \
            hashlib.sha256(path.read_bytes()).hexdigest().startswith(prefix)
        if good:
            continue
        if not download:
            raise FileNotFoundError(
                f"{path} missing or checksum mismatch; pass download=True")
        payload = None
        for _ in range(3):
            try:
                payload = urllib.request.urlopen(RAW_BASE + name,
                                                 timeout=120).read()
                if len(payload) == size and \
                        hashlib.sha256(payload).hexdigest().startswith(prefix):
                    break
                payload = None
            except Exception:  # noqa: BLE001 - transient network failure
                continue
        if payload is None:
            raise RuntimeError(f"could not retrieve verified {name}")
        path.write_bytes(payload)


def _load_technology(root: Path, csv_name: str, technology: str,
                     files: Mapping[str, Tuple[int, str]],
                     download: bool) -> ACLData:
    """Parse one ranging technology (uwb or ble) from the ACL release."""
    _ensure_files(root, download, files)
    digests = {n: hashlib.sha256((root / n).read_bytes()).hexdigest()
               for n in files}

    anchor_xy: Dict[str, Tuple[float, float]] = {}
    with open(root / "anchor_positions.csv", newline="", encoding="utf-8") as fh:
        for row in csv.reader(fh):
            if len(row) < 4 or row[0].strip() != technology:
                continue
            anchor_xy[row[1].strip()] = (float(row[2]), float(row[3]))

    by_traj: Dict[str, List[ACLMeasurement]] = {}
    with open(root / csv_name, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            ids = ast.literal_eval(row["anchors"])
            ranges = _float_list(row["measured_range"])
            coords = [anchor_xy[str(i)] for i in ids]
            truth = (float(row["ref_x"]), float(row["ref_y"]))
            valid = len(ranges) >= 3 and all(math.isfinite(r) for r in ranges)
            meas = ACLMeasurement(tuple(coords), tuple(ranges), truth,
                                  valid, row["timestamp"])
            by_traj.setdefault(row["mess_id"], []).append(meas)
    if not by_traj:
        raise ValueError(f"no ACL {technology} measurements parsed")
    return ACLData(by_traj, anchor_xy, root, digests)


def load_acl(data_dir: Optional[os.PathLike] = None,
             download: bool = True) -> ACLData:
    """Load and checksum-verify the ACL UWB measurements."""
    root = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
    return _load_technology(root, "uwb.csv", "uwb", DATA_FILES, download)


def load_acl_ble(data_dir: Optional[os.PathLike] = None,
                 download: bool = True) -> ACLData:
    """Load and checksum-verify the ACL BLE ranging measurements."""
    root = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
    return _load_technology(root, "ble.csv", "ble", BLE_FILES, download)


def audit_acl_split(data_dir: Optional[os.PathLike] = None) -> Dict[str, Any]:
    """Audit the released train/test files for row-level overlap.

    This is an audit of the *release*, not of the experiments that used it.
    A non-zero overlap means a row in the published test file also appears in
    the published training file.
    """
    root = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
    _ensure_files(root, True)

    def keys(name: str) -> set:
        with open(root / name, newline="", encoding="utf-8") as fh:
            return {(r["mess_id"], r["timestamp"])
                    for r in csv.DictReader(fh)}

    train, test, full = keys("uwb_train.csv"), keys("uwb_test.csv"), keys("uwb.csv")
    return {
        "n_train": len(train), "n_test": len(test), "n_full": len(full),
        "n_overlap": len(train & test),
        "overlap_fraction": len(train & test) / max(1, len(test)),
        "test_subset_of_train": test <= train,
        "trajectories_in_both": len({k[0] for k in train} & {k[0] for k in test}),
        "n_trajectories": len({k[0] for k in full}),
        "sha256": {n: hashlib.sha256((root / n).read_bytes()).hexdigest()
                   for n in ("uwb.csv", "uwb_train.csv", "uwb_test.csv")},
    }


def acl_instance_factory(data: ACLData,
                         split_of: Mapping[int, str]):
    """Create a factory that maps integer seeds to whole measurement positions.

    ``split_of`` maps seed -> split name.  Keeping all repeated measurements
    of one position inside one split prevents the same spot from appearing in
    both the calibration and the test set.
    """
    def factory(seed: int, split: str) -> Instance:
        if split_of.get(seed) != split:
            raise ValueError(f"seed {seed} is not assigned to {split}")
        tid = f"T{seed:02d}"
        rows = data.trajectories.get(tid)
        if not rows:
            raise KeyError(f"unknown ACL trajectory {tid}")
        points = [(r.anchors, r.ranges) for r in rows]
        # Bounds derived only from public anchor coordinates.
        ax = [xy[0] for xy in data.anchors.values()]
        ay = [xy[1] for xy in data.anchors.values()]
        bounds = (min(ax), max(ax), min(ay), max(ay))
        inputs = {"points": points, "bounds": bounds}
        return Instance(
            seed=seed, split=split, inputs=inputs,
            truth=tuple(r.truth for r in rows),
            valid=tuple(r.valid for r in rows),
            meta={"trajectory": tid, "source": CITATION, "n_rows": len(rows)})
    return factory
