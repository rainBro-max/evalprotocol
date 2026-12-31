r"""Reference-implementation baselines from the public scientific Python stack.

Why this module exists
----------------------
An evaluation-methodology paper that only measures the design effect of *its
own* implementations invites the objection that the effect is an artefact of
those implementations.  This module therefore re-runs the same protocol and the
same design-effect analysis with algorithms that are calls into established
public libraries -- ``scipy.optimize.least_squares`` for the ranging cases and
``scikit-learn`` estimators for the fingerprinting cases -- so that the
numerical conclusion does not depend on the authors' solver code.

Provenance (pinned versions; recorded in the output JSON)
---------------------------------------------------------
ranging (ACL UWB / BLE)
    SK_LS      scipy.optimize.least_squares(loss="linear")
    SK_WLS     scipy.optimize.least_squares with residuals divided by range
    SK_HUBER   scipy.optimize.least_squares(loss="huber", f_scale=1.5)
    SK_SOFTL1  scipy.optimize.least_squares(loss="soft_l1", f_scale=1.0)
    SK_CAUCHY  scipy.optimize.least_squares(loss="cauchy", f_scale=1.5)
fingerprinting (UJIIndoorLoc / UCI-402)
    SK_NN1     sklearn.neighbors.KNeighborsRegressor(n_neighbors=1)
    SK_KNN5    sklearn.neighbors.KNeighborsRegressor(n_neighbors=5)
    SK_WKNN    sklearn.neighbors.KNeighborsRegressor(n_neighbors=5,
                                                     weights="distance")
    SK_COS     sklearn.neighbors.NearestNeighbors(metric="cosine")
    SK_RIDGE   sklearn.linear_model.Ridge(alpha scaled to the kernel ridge
                                         rule of the author track)

Each solver charges the budget meter for the function evaluations it actually
performs (``least_squares`` reports ``nfev``; the fingerprint learners are
charged one unit per query, as in the author track).  No module here imports
the author implementations.
"""
from __future__ import annotations

from typing import Any, Callable, Dict

import numpy as np

__all__ = ["PUBLIC_RANGE_ALGOS", "PUBLIC_FP_ALGOS", "provenance"]


def provenance() -> Dict[str, Dict[str, str]]:
    """Library version and exact entry point used by every public baseline."""
    import scipy
    import sklearn

    return {
        "SK_LS": {"library": f"scipy {scipy.__version__}",
                  "call": "scipy.optimize.least_squares(loss='linear')"},
        "SK_WLS": {"library": f"scipy {scipy.__version__}",
                   "call": "scipy.optimize.least_squares(loss='linear', weights=1/r)"},
        "SK_HUBER": {"library": f"scipy {scipy.__version__}",
                     "call": "scipy.optimize.least_squares(loss='huber', f_scale=1.5)"},
        "SK_SOFTL1": {"library": f"scipy {scipy.__version__}",
                      "call": "scipy.optimize.least_squares(loss='soft_l1', f_scale=1.0)"},
        "SK_CAUCHY": {"library": f"scipy {scipy.__version__}",
                      "call": "scipy.optimize.least_squares(loss='cauchy', f_scale=1.5)"},
        "SK_NN1": {"library": f"scikit-learn {sklearn.__version__}",
                   "call": "KNeighborsRegressor(n_neighbors=1)"},
        "SK_KNN5": {"library": f"scikit-learn {sklearn.__version__}",
                    "call": "KNeighborsRegressor(n_neighbors=5, weights='uniform')"},
        "SK_WKNN": {"library": f"scikit-learn {sklearn.__version__}",
                    "call": "KNeighborsRegressor(n_neighbors=5, weights='distance')"},
        "SK_COS": {"library": f"scikit-learn {sklearn.__version__}",
                   "call": "NearestNeighbors(n_neighbors=1, metric='cosine')"},
        "SK_RIDGE": {"library": f"scikit-learn {sklearn.__version__}",
                     "call": "Ridge(alpha=1e-3*trace(L L^T)/n)"},
    }


# --------------------------------------------------------------------------
# Ranging: scipy.optimize.least_squares
# --------------------------------------------------------------------------
def _scipy_range_solve(view, budget, loss: str, f_scale: float,
                       weight_by_range: bool, max_nfev: int = 30):
    from scipy.optimize import least_squares

    out = []
    for anchors, ranges in view.inputs["points"]:
        a = np.asarray(anchors, dtype=float)
        r_all = np.asarray(ranges, dtype=float)
        # A measurement with a non-finite range cannot enter a gradient-based
        # solver; use the finite subset (as any least_squares user would) and
        # fall back to the anchor centroid when fewer than three remain.
        good = np.isfinite(r_all)
        if int(good.sum()) >= 3:
            a, r = a[good], r_all[good]
        else:
            out.append((float(a[:, 0].mean()), float(a[:, 1].mean())))
            budget.consume(1)
            continue
        x0 = a.mean(axis=0)
        scale = np.maximum(r, 0.5) if weight_by_range else np.ones_like(r)

        def resid(p):
            return (np.hypot(p[0] - a[:, 0], p[1] - a[:, 1]) - r) / scale

        res = least_squares(resid, x0, method="trf", loss=loss,
                            f_scale=f_scale, max_nfev=max_nfev)
        budget.consume(max(1, int(res.nfev)))
        out.append((float(res.x[0]), float(res.x[1])))
    return out


# Module-level callables: the runner executes algorithms in a spawned
# process, so every baseline must be importable by name, not a closure.
def sk_ls(view, budget):
    return _scipy_range_solve(view, budget, "linear", 1.0, False)


def sk_wls(view, budget):
    return _scipy_range_solve(view, budget, "linear", 1.0, True)


def sk_huber(view, budget):
    return _scipy_range_solve(view, budget, "huber", 1.5, False)


def sk_softl1(view, budget):
    return _scipy_range_solve(view, budget, "soft_l1", 1.0, False)


def sk_cauchy(view, budget):
    return _scipy_range_solve(view, budget, "cauchy", 1.5, False)


# --------------------------------------------------------------------------
# Fingerprinting: scikit-learn estimators
# --------------------------------------------------------------------------
def _fp_arrays(view):
    lib = view.inputs["library"]
    L = np.asarray([r for r, _ in lib], dtype=float)
    XY = np.asarray([xy for _, xy in lib], dtype=float)
    Q = np.asarray(view.inputs["queries"], dtype=float)
    return L, XY, Q


def _sk_knn_solve(view, budget, k: int, weights: str):
    from sklearn.neighbors import KNeighborsRegressor

    L, XY, Q = _fp_arrays(view)
    budget.consume(len(Q))
    model = KNeighborsRegressor(n_neighbors=min(k, len(XY)),
                                weights=weights, algorithm="brute")
    model.fit(L, XY)
    return [tuple(p) for p in model.predict(Q)]


def sk_nn1(view, budget):
    return _sk_knn_solve(view, budget, 1, "uniform")


def sk_knn5(view, budget):
    return _sk_knn_solve(view, budget, 5, "uniform")


def sk_wknn(view, budget):
    return _sk_knn_solve(view, budget, 5, "distance")


def _sk_cos(view, budget):
    from sklearn.neighbors import NearestNeighbors

    L, XY, Q = _fp_arrays(view)
    budget.consume(len(Q))
    nn = NearestNeighbors(n_neighbors=1, metric="cosine", algorithm="brute")
    nn.fit(L)
    idx = nn.kneighbors(Q, return_distance=False)[:, 0]
    return [tuple(XY[i]) for i in idx]


def _sk_ridge(view, budget):
    from sklearn.linear_model import Ridge

    L, XY, Q = _fp_arrays(view)
    budget.consume(len(Q))
    K = L @ L.T
    alpha = 1e-3 * float(np.trace(K)) / max(1, len(K)) + 1e-9
    model = Ridge(alpha=alpha, fit_intercept=True, solver="cholesky")
    model.fit(L, XY)
    return [tuple(p) for p in model.predict(Q)]


PUBLIC_RANGE_ALGOS: Dict[str, Callable[..., Any]] = {
    "SK_LS": sk_ls,
    "SK_WLS": sk_wls,
    "SK_HUBER": sk_huber,
    "SK_SOFTL1": sk_softl1,
    "SK_CAUCHY": sk_cauchy,
}

PUBLIC_FP_ALGOS: Dict[str, Callable[..., Any]] = {
    "SK_NN1": sk_nn1,
    "SK_KNN5": sk_knn5,
    "SK_WKNN": sk_wknn,
    "SK_COS": _sk_cos,
    "SK_RIDGE": _sk_ridge,
}
