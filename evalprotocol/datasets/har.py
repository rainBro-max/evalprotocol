"""UCI HAR loader (cross-domain benchmark: 30 subjects, 561 features, 6 classes).

The dataset is used as a *non-localisation* benchmark with a natural replicate
structure: rows are 2.56 s windows and the independent units are the 30
subjects.  Only the standard files are read:

    data/public/har/UCI HAR Dataset/train/X_train.txt  (7352 x 561)
    data/public/har/UCI HAR Dataset/test/X_test.txt    (2947 x 561)
    ... y_train.txt, y_test.txt, subject_train.txt, subject_test.txt

If the archive ``data/public/har/har.zip`` (downloaded from the UCI archive,
id 240) is present but not extracted, it is extracted on first use.
"""
from __future__ import annotations

import os
import zipfile
from typing import Dict, Tuple

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HAR_DIR = os.path.join(HERE, "data", "public", "har")
ROOT = os.path.join(HAR_DIR, "UCI HAR Dataset")

ACTIVITIES = ["WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS",
              "SITTING", "STANDING", "LAYING"]


def _extract() -> None:
    zpath = os.path.join(HAR_DIR, "har.zip")
    if not os.path.exists(zpath):
        raise FileNotFoundError(
            f"{zpath} not found; download UCI archive id 240 into {HAR_DIR}")
    with zipfile.ZipFile(zpath) as zf:
        names = zf.namelist()
        if any(n.startswith("UCI HAR Dataset/") for n in names):
            zf.extractall(HAR_DIR)
        elif any(n.endswith("UCI HAR Dataset.zip") for n in names):
            inner = [n for n in names if n.endswith("UCI HAR Dataset.zip")][0]
            tmp = os.path.join(HAR_DIR, "_inner.zip")
            with open(tmp, "wb") as fh:
                fh.write(zf.read(inner))
            with zipfile.ZipFile(tmp) as z2:
                z2.extractall(HAR_DIR)
            os.remove(tmp)
        else:
            zf.extractall(HAR_DIR)


def available() -> bool:
    return os.path.exists(os.path.join(ROOT, "test", "X_test.txt"))


def load_har() -> Dict[str, np.ndarray]:
    """Return arrays: X_train, y_train, s_train, X_test, y_test, s_test."""
    if not available():
        _extract()
    out: Dict[str, np.ndarray] = {}
    for split in ("train", "test"):
        base = os.path.join(ROOT, split)
        out[f"X_{split}"] = np.loadtxt(os.path.join(base, f"X_{split}.txt"),
                                       dtype=np.float32)
        out[f"y_{split}"] = np.loadtxt(os.path.join(base, f"y_{split}.txt"),
                                       dtype=np.int64) - 1
        out[f"s_{split}"] = np.loadtxt(os.path.join(base, f"subject_{split}.txt"),
                                       dtype=np.int64)
    return out


def splits() -> Tuple[Tuple[np.ndarray, np.ndarray, np.ndarray],
                      Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    d = load_har()
    return ((d["X_train"], d["y_train"], d["s_train"]),
            (d["X_test"], d["y_test"], d["s_test"]))
