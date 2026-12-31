"""Tests for the three additional public data adapters."""
import math

import pytest

from evalprotocol.datasets import (BLE_FILES, load_acl_ble, load_uci402,
                                   load_uji, uci402_instance_factory,
                                   uci402_splits, uji_instance_factory,
                                   uji_splits)
from evalprotocol.examples.multi_dataset import (FP_ALGOS, fp_nn1, fp_wknn,
                                                 fp_ridge)
from evalprotocol.types import Instance


@pytest.fixture(scope="module")
def ble():
    return load_acl_ble(download=False)


@pytest.fixture(scope="module")
def u402():
    return load_uci402(download=False)


@pytest.fixture(scope="module")
def uji():
    return load_uji(download=False)


def test_acl_ble_structure(ble):
    assert ble.n_rows == 11166
    assert len(ble.trajectory_ids()) == 19
    assert len(ble.anchors) == 5
    for name, (_, prefix) in BLE_FILES.items():
        assert ble.sha256[name].startswith(prefix)


def test_acl_ble_public_view_hides_truth(ble):
    from evalprotocol.examples.acl_real import SPLIT_OF
    from evalprotocol.datasets import acl_instance_factory
    inst = acl_instance_factory(ble, SPLIT_OF)(13, "test")
    assert isinstance(inst, Instance)
    assert set(inst.inputs) == {"points", "bounds"}
    anchors, ranges = inst.inputs["points"][0]
    assert len(anchors) == len(ranges)
    assert all(math.isfinite(r) for r in ranges)


def test_uci402_structure(u402):
    assert u402.n_rows == 1539
    assert len(u402.groups) == 21
    assert u402.n_columns == 31


def test_uci402_instance_and_split(u402):
    keys, split_of = uci402_splits(u402)
    assert len(keys) == 21
    assert sum(1 for v in split_of.values() if v == "dev") == 7
    factory = uci402_instance_factory(u402, keys, split_of)
    inst = factory(0, "dev")
    assert set(inst.inputs) == {"library", "queries", "n_wap"}
    assert len(inst.truth) == len(inst.inputs["queries"]) == len(inst.valid)
    # library coordinates are calibration data, not the sealed answers
    assert all(len(xy) == 2 for _, xy in inst.inputs["library"])
    assert "truth" not in inst.inputs


def test_uji_structure_and_split(uji):
    assert uji.n_rows == 21048
    assert len(uji.groups) > 500
    keys, split_of = uji_splits(uji)
    assert len(keys) > 150
    factory = uji_instance_factory(uji, keys, split_of)
    inst = factory(0, "dev")
    assert set(inst.inputs) == {"library", "queries", "n_wap"}
    assert inst.inputs["n_wap"] == 520
    assert len(inst.truth) == len(inst.inputs["queries"])
    assert "truth" not in inst.inputs


def test_fingerprint_algorithms_return_valid_predictions(uji):
    keys, split_of = uji_splits(uji)
    inst = uji_instance_factory(uji, keys, split_of)(0, "dev")

    class _Budget:
        used = 0.0

        def consume(self, n=1.0):
            self.used += n

    from evalprotocol.types import ProblemView
    view = ProblemView(inst.inputs)
    for fn in FP_ALGOS.values():
        b = _Budget()
        out = fn(view, b)
        assert len(out) == len(inst.truth)
        assert all(len(p) == 2 and all(math.isfinite(c) for c in p) for p in out)
        assert b.used > 0
