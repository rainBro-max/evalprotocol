"""Tests for the public ACL data adapter used by the real-data case study."""
import math

import pytest

from evalprotocol.datasets import (DATA_FILES, CITATION, acl_instance_factory,
                                   audit_acl_split, load_acl)
from evalprotocol.examples.acl_real import SPLIT_OF, score
from evalprotocol.types import Instance


@pytest.fixture(scope="module")
def acl():
    return load_acl(download=True)


def test_checksums_and_structure(acl):
    assert acl.n_rows == 2210
    assert len(acl.trajectory_ids()) == 19
    assert set(acl.sha256) == set(DATA_FILES)
    for name, (_, prefix) in DATA_FILES.items():
        assert acl.sha256[name].startswith(prefix)
    assert "10.5281/zenodo.18373850" in CITATION


def test_public_inputs_exclude_truth_columns(acl):
    factory = acl_instance_factory(acl, SPLIT_OF)
    inst = factory(13, "test")
    assert isinstance(inst, Instance)
    assert set(inst.inputs) == {"points", "bounds"}
    for key in ("ref_x", "ref_y", "true_range", "residual_range", "truth"):
        assert key not in inst.inputs
    anchors, ranges = inst.inputs["points"][0]
    assert len(anchors) == len(ranges) == 8
    assert all(math.isfinite(r) for r in ranges)


def test_split_mapping_rejects_wrong_split(acl):
    factory = acl_instance_factory(acl, SPLIT_OF)
    with pytest.raises(ValueError):
        factory(13, "dev")
    assert factory(1, "dev").meta["trajectory"] == "T01"
    assert factory(19, "test").meta["trajectory"] == "T19"


def test_scorer_uses_validity_mask(acl):
    factory = acl_instance_factory(acl, SPLIT_OF)
    inst = factory(13, "test")
    pred = [inst.truth[i] for i in range(len(inst.truth))]
    s = score(inst, pred)
    assert s["rmse"] == pytest.approx(0.0)
    expected_coverage = sum(inst.valid) / len(inst.valid)
    assert s["coverage"] == pytest.approx(expected_coverage)
    # Two rows carry non-finite ranges; conditional RMSE excludes them.
    assert expected_coverage < 1.0
    assert len(s["row_errors"]) == len(inst.truth)


def test_released_split_leakage_is_detected():
    audit = audit_acl_split()
    assert audit["n_test"] == 660
    assert audit["n_overlap"] == 660
    assert audit["test_subset_of_train"] is True
    assert audit["overlap_fraction"] == pytest.approx(1.0)
