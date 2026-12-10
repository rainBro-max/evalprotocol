"""Truth isolation: static source guard plus optional process-level isolation.

Threat model.  We address accidental leakage and ordinary deliberate leakage
(reading a truth variable, importing file/network modules, reseeding the RNG,
writing the score file).  We do **not** defend against an adversary that
introspects interpreter internals inside the same process.  For that stronger
setting, ``IsolatedExecutor`` runs each algorithm in a child process whose
input queue never receives the truth object; the parent keeps the sealed truth.
"""
from __future__ import annotations

import ast
import copy
import inspect
import multiprocessing as mp
import random
import textwrap
import time
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

from .types import BudgetExceeded, BudgetMeter, ProblemView, TrialResult, TruthIsolationError

FORBIDDEN_IMPORTS = {
    "os", "sys", "subprocess", "socket", "urllib", "requests", "shutil",
    "pathlib", "ctypes", "multiprocessing", "importlib", "pickle", "marshal",
    "code", "codeop", "builtins", "inspect", "gc", "signal", "resource",
}
FORBIDDEN_CALLS = {
    "open", "eval", "exec", "compile", "__import__", "input", "breakpoint",
    "globals", "locals", "vars", "exit", "quit",
}
FORBIDDEN_ATTR_PREFIXES = (
    "truth", "_truth", "vault", "_vault", "instance", "_instance",
    "scorer", "_scorer", "context", "_context",
)
FORBIDDEN_ATTRS = {"__dict__", "__globals__", "__class__", "__subclasses__",
                   "__builtins__", "__getattribute__"}


def scan_source(source: str, extra_forbidden: Sequence[str] = ()) -> None:
    """Reject algorithm source that may reach sealed state or the outside world.

    AST-based rather than substring-based: a comment or string mentioning
    "truth" is harmless, an attribute access ``view.truth`` is not.
    """
    extra = set(extra_forbidden)
    try:
        tree = ast.parse(textwrap.dedent(source))
    except SyntaxError as exc:
        raise TruthIsolationError(f"algorithm source is not valid Python: {exc}")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in FORBIDDEN_IMPORTS:
                    raise TruthIsolationError(f"forbidden import: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root in FORBIDDEN_IMPORTS or root == "evalprotocol":
                raise TruthIsolationError(f"forbidden import: {node.module}")
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            raise TruthIsolationError("global/nonlocal statements are forbidden")
        elif isinstance(node, ast.Call):
            fn = node.func
            name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
            if name in FORBIDDEN_CALLS or name in extra:
                raise TruthIsolationError(f"forbidden call: {name}")
            if name in ("seed", "seed_all", "manual_seed") and isinstance(fn, ast.Attribute):
                raise TruthIsolationError("algorithms must not reseed the RNG")
        elif isinstance(node, ast.Attribute):
            name = node.attr
            if name in FORBIDDEN_ATTRS:
                raise TruthIsolationError(f"forbidden attribute: {name}")
            if name.startswith(FORBIDDEN_ATTR_PREFIXES) or name in extra:
                raise TruthIsolationError(f"forbidden attribute: {name}")


def guard_callable(algorithm: Callable, extra_forbidden: Sequence[str] = ()) -> str:
    """Scan a callable's source; return the source for the manifest."""
    try:
        source = inspect.getsource(algorithm)
    except (OSError, TypeError) as exc:
        raise TruthIsolationError(
            "cannot read algorithm source; pass a top-level function or "
            "provide source explicitly") from exc
    scan_source(source, extra_forbidden)
    return source


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    try:  # numpy is optional for the framework itself
        import numpy as np
        np.random.seed(seed % (2 ** 32))
    except ImportError:
        pass


def _invoke(algorithm: Callable, view: ProblemView, budget: BudgetMeter,
            rng_seed: int) -> TrialResult:
    """Run one algorithm call in the current process."""
    t0 = time.perf_counter()
    try:
        _seed_everything(rng_seed)
        prediction = algorithm(view, budget)
        return TrialResult(True, {"prediction": prediction}, budget.used,
                           time.perf_counter() - t0)
    except BudgetExceeded as exc:
        return TrialResult(False, nfe=budget.used,
                           runtime=time.perf_counter() - t0,
                           error=f"budget: {exc}")
    except Exception as exc:  # noqa: BLE001 - a failing algorithm is a data point
        return TrialResult(False, nfe=budget.used,
                           runtime=time.perf_counter() - t0,
                           error=f"{type(exc).__name__}: {exc}")


class InProcessExecutor:
    """Fast path for trusted algorithms; the static guard still applies."""

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def run(self, algorithm: Callable, tasks: Sequence[Tuple[Any, ProblemView, int]],
            budget_cap: int, tolerance: float) -> Dict[Any, TrialResult]:
        out = {}
        for task_id, view, rng_seed in tasks:
            out[task_id] = _invoke(algorithm, copy.deepcopy(view),
                                   BudgetMeter(budget_cap, tolerance), rng_seed)
        return out


def _worker_loop(algorithm: Callable, in_q: Any, out_q: Any,
                 budget_cap: int, tolerance: float) -> None:
    """Child process: no truth, no scorer, no parent memory of sealed objects."""
    while True:
        task = in_q.get()
        if task is None:
            break
        task_id, view, rng_seed = task
        out_q.put((task_id, _invoke(algorithm, view,
                                    BudgetMeter(budget_cap, tolerance), rng_seed)))


class IsolatedExecutor:
    """Run algorithms in a spawned child; truth never crosses the boundary.

    ``algorithm`` must be picklable (a top-level function is sufficient).
    The child receives only deep copies of public inputs and a numeric seed.
    """

    def __init__(self, timeout_per_batch: float = 600.0):
        self.timeout = timeout_per_batch
        self._ctx = mp.get_context("spawn")
        self._in_q = None
        self._out_q = None
        self._proc = None

    def __enter__(self):
        self._in_q = self._ctx.Queue()
        self._out_q = self._ctx.Queue()
        return self

    def __exit__(self, *args):
        if self._proc is not None and self._proc.is_alive():
            self._in_q.put(None)
            self._proc.join(timeout=5)
            if self._proc.is_alive():
                self._proc.terminate()
                self._proc.join(timeout=5)
        return False

    def run(self, algorithm: Callable, tasks: Sequence[Tuple[Any, ProblemView, int]],
            budget_cap: int, tolerance: float) -> Dict[Any, TrialResult]:
        self._proc = self._ctx.Process(
            target=_worker_loop,
            args=(algorithm, self._in_q, self._out_q, budget_cap, tolerance),
            daemon=True)
        self._proc.start()
        for task_id, view, rng_seed in tasks:
            self._in_q.put((task_id, copy.deepcopy(view), rng_seed))
        out: Dict[Any, TrialResult] = {}
        deadline = time.monotonic() + self.timeout
        for _ in tasks:
            remaining = max(0.01, deadline - time.monotonic())
            try:
                task_id, result = self._out_q.get(timeout=remaining)
                out[task_id] = result
            except Exception as exc:  # queue.Empty or platform-specific
                out["__executor__"] = TrialResult(
                    False, error=f"isolated executor timed out: {exc}")
                break
        self._in_q.put(None)
        self._proc.join(timeout=5)
        if self._proc.is_alive():
            self._proc.terminate()
            self._proc.join(timeout=5)
        return out
