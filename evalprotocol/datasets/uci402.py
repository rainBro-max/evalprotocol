"""Loader for the UCI hybrid indoor positioning data set (dataset 402).

Source
------
A. S. ... et al., *Hybrid Indoor Positioning Dataset from WiFi RSSI,
Bluetooth and Magnetometer*, UCI Machine Learning Repository, dataset 402.
https://archive.ics.uci.edu/dataset/402/

Structure
---------
1,539 measurements in 21 zones.  Each row carries a ground-truth position
(``Position X``/``Position Y`` in metres), a zone id and 31 WiFi RSSI
columns (``null`` when the access point was not heard).  The BLE beacon
columns (0/1) are ignored here; only WiFi RSSI enters the public view.
Rows are grouped by zone; the earlier 60% by timestamp form the public
fingerprint library and the remaining 40% are sealed queries.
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

UCI402_ZIP_URL = (
    "https://archive.ics.uci.edu/static/public/402/"
    "hybrid+indoor+positioning+dataset+from+wifi+rssi+bluetooth+and+magnetometer.zip")
UCI402_FILES = {"dataset.csv": (807719, "6eab0c2f0d05ca46")}
CITATION = ("Hybrid Indoor Positioning Dataset from WiFi RSSI, Bluetooth and "
            "Magnetometer, UCI Machine Learning Repository, dataset 402, "
            "doi:10.24432/C55K6K.")
DEFAULT_DATA_DIR = (Path(__file__).resolve().parents[2] / "data" / "public" /
                    "uci402")
RSS_COLS = (14, 45)  # half-open: columns 14..44 are WiFi RSSI
MISSING_RSS = -110.0


def _ensure(root: Path, download: bool) -> None:
    root.mkdir(parents=True, exist_ok=True)
    path = root / "dataset.csv"
    size, prefix = UCI402_FILES["dataset.csv"]
    good = path.exists() and path.stat().st_size == size and \
        hashlib.sha256(path.read_bytes()).hexdigest().startswith(prefix)
    if good:
        return
    if not download:
        raise FileNotFoundError("UCI-402 dataset.csv missing; pass download=True")
    payload = None
    for _ in range(3):
        try:
            payload = urllib.request.urlopen(UCI402_ZIP_URL, timeout=180).read()
            if payload:
                break
        except Exception:  # noqa: BLE001 - transient network failure
            payload = None
    if not payload:
        raise RuntimeError("could not download UCI-402 archive")
    tmp = root / "_uci402.zip"
    tmp.write_bytes(payload)
    with zipfile.ZipFile(tmp) as zf:
        (root / "dataset.csv").write_bytes(zf.read("dataset.csv"))
    tmp.unlink(missing_ok=True)
    if not hashlib.sha256(path.read_bytes()).hexdigest().startswith(prefix):
        raise RuntimeError("checksum mismatch for UCI-402 dataset.csv")


@dataclass
class Uci402Sample:
    rss: Tuple[float, ...]
    xy: Tuple[float, float]
    timestamp: str


@dataclass
class Uci402Group:
    key: str
    name: str
    samples: List[Uci402Sample]


@dataclass
class Uci402Data:
    groups: Dict[str, Uci402Group]
    sha256: Dict[str, str] = field(default_factory=dict)
    n_rows: int = 0
    n_columns: int = 0


def _rss_value(tok: str) -> float:
    tok = tok.strip()
    if tok in ("", "null", "NA", "NaN"):
        return MISSING_RSS
    try:
        return float(tok)
    except ValueError:
        return MISSING_RSS


def load_uci402(data_dir: Optional[os.PathLike] = None,
                download: bool = True) -> Uci402Data:
    root = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
    _ensure(root, download)
    with open(root / "dataset.csv", newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh, delimiter=";"))
    hdr, body = rows[0], rows[1:]
    if len(hdr) < RSS_COLS[1]:
        raise ValueError("unexpected UCI-402 column layout")
    lo, hi = RSS_COLS
    groups: Dict[str, Uci402Group] = {}
    for r in body:
        if len(r) <= hi:
            continue
        zone = r[5].strip()
        if not zone:
            continue
        try:
            x, y = float(r[2]), float(r[3])
        except ValueError:
            continue
        rss = tuple(_rss_value(t) for t in r[lo:hi])
        sample = Uci402Sample(rss, (x, y), r[1].strip())
        if zone not in groups:
            groups[zone] = Uci402Group(zone, r[6].strip(), [])
        groups[zone].samples.append(sample)
    for g in groups.values():
        g.samples.sort(key=lambda s: s.timestamp)
    digests = {"dataset.csv": hashlib.sha256((root / "dataset.csv").read_bytes()).hexdigest()}
    return Uci402Data(groups, digests, len(body), hi - lo)


def uci402_splits(data: Uci402Data, library_fraction: float = 0.6,
                  min_library: int = 6, min_queries: int = 3
                  ) -> Tuple[List[str], Dict[int, str]]:
    keys = []
    for key in sorted(data.groups):
        n = len(data.groups[key].samples)
        n_lib = max(min_library, int(round(library_fraction * n)))
        if n - n_lib >= min_queries:
            keys.append(key)
    split_of: Dict[int, str] = {}
    n = len(keys)
    for i in range(n):
        split_of[i] = "dev" if i < n // 3 else ("validation" if i < 2 * n // 3 else "test")
    return keys, split_of


def uci402_instance_factory(data: Uci402Data, keys: Sequence[str],
                            split_of: Mapping[int, str],
                            library_fraction: float = 0.6,
                            min_library: int = 6):
    def factory(seed: int, split: str) -> Instance:
        if split_of.get(seed) != split:
            raise ValueError(f"seed {seed} is not assigned to {split}")
        group = data.groups[keys[seed]]
        samples = group.samples
        n = len(samples)
        n_lib = max(min_library, int(round(library_fraction * n)))
        lib, qry = samples[:n_lib], samples[n_lib:]
        library = tuple((s.rss, s.xy) for s in lib)
        queries = tuple(s.rss for s in qry)
        inputs = {"library": library, "queries": queries, "n_wap": len(samples[0].rss)}
        return Instance(
            seed=seed, split=split, inputs=inputs,
            truth=tuple(s.xy for s in qry),
            valid=tuple(True for _ in qry),
            meta={"group": group.key, "zone_name": group.name,
                  "n_library": len(lib), "n_queries": len(qry),
                  "source": CITATION})
    return factory
