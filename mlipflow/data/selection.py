from __future__ import annotations

import logging
import math
import os
import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from ase.data import atomic_numbers, chemical_symbols
from ase.io import write
from mace.calculators import MACECalculator
from wfl.configset import ConfigSet, OutputSpec

from mlipflow.data.llpr import PerElementLLPR, uq_scope_signature
from mlipflow.data.processing import check_maxforce_and_cleanarrays

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ase import Atoms

    from mlipflow.strategies.mlip import MACEModel

logger = logging.getLogger(__name__)

_VALID_SPLIT_MODES = ("stratified_random", "random")
_VALID_ERROR_METRICS = ("mae", "p90", "max_err")


def _random_split_indices(
    n_total: int, test_fraction: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Return disjoint ``(train_idx, test_idx)`` arrays via unbiased random permutation."""
    if n_total == 0:
        empty = np.empty(0, dtype=int)
        return empty, empty
    if n_total == 1:
        return np.array([0], dtype=int), np.empty(0, dtype=int)

    n_test = max(1, min(n_total - 1, round(n_total * test_fraction)))
    perm = rng.permutation(n_total)
    return perm[n_test:], perm[:n_test]


def _stratified_random_split_indices(
    configs: list[Atoms],
    test_fraction: float,
    rng: np.random.Generator,
    stratify_key: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Return disjoint ``(train_idx, test_idx)`` arrays stratified by ``stratify_key``."""
    n_total = len(configs)
    if n_total <= 1:
        return _random_split_indices(n_total, test_fraction, rng)

    groups: dict[str | None, list[int]] = {}
    for idx, at in enumerate(configs):
        raw_val = at.info.get(stratify_key)
        key = None if raw_val is None else str(raw_val)
        groups.setdefault(key, []).append(idx)

    # Fall back to unstratified random split when stratification is trivial
    if len(groups) <= 1 or all(len(indices) <= 1 for indices in groups.values()):
        logger.debug(
            "Stratification key '%s' has <= 1 multi-frame group; falling back to random split.",
            stratify_key,
        )
        return _random_split_indices(n_total, test_fraction, rng)

    sorted_keys = sorted(
        groups.keys(), key=lambda k: (k is None, "" if k is None else k)
    )
    target_test = max(1, min(n_total - 1, round(n_total * test_fraction)))

    alloc: dict[str | None, int] = {}
    remainders: list[tuple[float, str | None]] = []
    for k in sorted_keys:
        n_g = len(groups[k])
        if n_g <= 1:
            alloc[k] = 0
            continue
        exact = n_g * test_fraction
        base = min(int(np.floor(exact)), n_g - 1)
        alloc[k] = base
        if base < n_g - 1:
            remainders.append((exact - base, k))

    deficit = target_test - sum(alloc.values())
    if deficit > 0:
        remainders.sort(key=lambda item: -item[0])
        for _, k in remainders:
            if deficit <= 0:
                break
            if alloc[k] < len(groups[k]) - 1:
                alloc[k] += 1
                deficit -= 1
    elif deficit < 0:
        for k in sorted_keys:
            if deficit >= 0:
                break
            if alloc[k] > 0:
                alloc[k] -= 1
                deficit += 1

    train_idx: list[int] = []
    test_idx: list[int] = []
    for k in sorted_keys:
        perm = rng.permutation(groups[k])
        n_g_test = alloc[k]
        test_idx.extend(perm[:n_g_test].tolist())
        train_idx.extend(perm[n_g_test:].tolist())

    return np.asarray(train_idx, dtype=int), np.asarray(test_idx, dtype=int)


def split_configset(
    in_file: str | list[Atoms] | ConfigSet,
    out_file: str | dict[str, str],
    main_suffix: str = "train",
    side_suffix: str = "test",
    split_mode: Literal["stratified_random", "random"] = "stratified_random",
    test_fraction: float = 0.2,
    seed: int | None = 42,
    stratify_key: str = "species",
    clean_data: bool = True,
    max_force: float = 12.0,
    mlip_prefix: str = "MACE",
    calc: str = "opt",
) -> None:
    """Split a ConfigSet into unbiased training and held-out test sets.

    Supports species-stratified random splitting (default) and unstratified
    random splitting with a deterministic random seed, preserving the full
    force-error distribution in the held-out test set for unbiased accuracy
    evaluation and split-conformal UQ calibration.

    Parameters
    ----------
    in_file : str or list of Atoms or ConfigSet
        Input file or atomic configurations.
    out_file : str or dict of str to str
        Base filename for output files (written as ``f"{suffix}_{out_file}"``)
        or a mapping ``{main_suffix: train_path, side_suffix: test_path}``.
    main_suffix : str, default="train"
        Key/prefix for the training split output file.
    side_suffix : str, default="test"
        Key/prefix for the held-out test split output file.
    split_mode : {"stratified_random", "random"}, default="stratified_random"
        Splitting strategy. ``"stratified_random"`` stratifies by ``stratify_key``
        and falls back cleanly to ``"random"`` if the key is absent.
    test_fraction : float, default=0.2
        Fraction of configurations assigned to the held-out test split; must lie
        strictly in ``(0.0, 1.0)``.
    seed : int or None, default=42
        Random seed for deterministic splitting.
    stratify_key : str, default="species"
        ``atoms.info`` key used for stratification when ``split_mode="stratified_random"``.
    clean_data : bool, default=True
        If True, runs ``check_maxforce_and_cleanarrays`` prior to splitting.
    max_force : float, default=12.0
        Maximum force threshold for filtering configurations when ``clean_data`` is True.
    mlip_prefix : str, default="MACE"
        MLIP prefix used for cleaning arrays when ``clean_data`` is True.
    calc : str, default="opt"
        Calculation context used for key cleaning when ``clean_data`` is True.

    Raises
    ------
    ValueError
        If ``split_mode`` is not in ``("stratified_random", "random")`` or
        ``test_fraction`` is not strictly between 0 and 1.
    """
    if split_mode not in _VALID_SPLIT_MODES:
        raise ValueError(
            f"Invalid split_mode={split_mode!r}. Expected one of {_VALID_SPLIT_MODES}."
        )
    if not (0.0 < test_fraction < 1.0):
        raise ValueError(
            f"test_fraction must be strictly between 0 and 1, got {test_fraction!r}."
        )

    if clean_data:
        configs = check_maxforce_and_cleanarrays(
            in_file=in_file,
            out_file=None,
            mlip_prefix=mlip_prefix,
            calc=calc,
            max_force=max_force,
        )
    else:
        configs = list(ConfigSet(in_file))

    rng = np.random.default_rng(seed)
    if split_mode == "stratified_random":
        main_chunk, side_chunk = _stratified_random_split_indices(
            configs=configs,
            test_fraction=test_fraction,
            rng=rng,
            stratify_key=stratify_key,
        )
    else:
        main_chunk, side_chunk = _random_split_indices(
            n_total=len(configs), test_fraction=test_fraction, rng=rng
        )

    main_at = [configs[idx] for idx in main_chunk]
    side_at = [configs[idx] for idx in side_chunk]

    for atoms, suffix in zip(
        [main_at, side_at], [main_suffix, side_suffix], strict=False
    ):
        if isinstance(out_file, dict):
            write(out_file[suffix], atoms)
        else:
            write(f"{suffix}_{out_file}", atoms)


def _resolve_atomic_number(key: int | str) -> int:
    """Resolve an atomic number or chemical symbol key to an integer ``Z``."""
    if isinstance(key, bool):
        raise ValueError(f"Unknown element key {key!r}: booleans are not valid.")
    if isinstance(key, int | np.integer):
        z = int(key)
        if z <= 0:
            raise ValueError(f"Unknown element atomic number {key!r}; must be > 0.")
        return z
    if isinstance(key, str):
        stripped = key.strip()
        if stripped in atomic_numbers and atomic_numbers[stripped] > 0:
            return int(atomic_numbers[stripped])
        if stripped.isdigit():
            z = int(stripped)
            if z > 0:
                return z
    raise ValueError(
        f"Unknown element key {key!r}; expected positive atomic number or chemical symbol."
    )


def _symbol_for_z(z: int) -> str:
    """Return chemical symbol for atomic number ``z``, with safe fallback."""
    if 0 < z < len(chemical_symbols):
        return chemical_symbols[z]
    return f"Z{z}"


def _normalize_element_thresholds(
    spec: float | dict[int | str, float] | None, metric_name: str
) -> float | dict[int, float] | None:
    """Normalize a scalar or per-element threshold specification to finite float(s)."""
    if spec is None:
        return None
    if isinstance(spec, dict):
        normalized: dict[int, float] = {}
        for raw_k, raw_v in spec.items():
            z = _resolve_atomic_number(raw_k)
            val = float(raw_v)
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(
                    f"Threshold for {metric_name!r} element {raw_k!r} must be finite and >= 0, got {raw_v!r}."
                )
            normalized[z] = val
        return normalized
    val = float(spec)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(
            f"Threshold for {metric_name!r} must be finite and >= 0, got {spec!r}."
        )
    return val


def _element_exceeds_target(
    element_metrics: dict[int, dict[str, Any]] | None,
    target: float | dict[int | str, float],
    metric: str = "p90",
) -> bool:
    """Return True if at least one element in ``element_metrics`` exceeds ``target``."""
    if metric not in _VALID_ERROR_METRICS:
        raise ValueError(
            f"Invalid element_error_metric={metric!r}. Expected one of {_VALID_ERROR_METRICS}."
        )
    if not element_metrics:
        return False

    norm_target = _normalize_element_thresholds(target, metric)
    assert norm_target is not None

    for raw_z, stats in element_metrics.items():
        if not isinstance(stats, dict):
            continue
        val = stats.get(metric)
        if val is None or not math.isfinite(float(val)):
            continue
        if isinstance(norm_target, dict):
            z = _resolve_atomic_number(raw_z)
            t_z = norm_target.get(z)
            if t_z is None:
                continue
            threshold = float(t_z)
        else:
            threshold = float(norm_target)
        if float(val) > threshold:
            return True
    return False


def evaluate_element_convergence(
    element_metrics: dict[int, dict[str, Any]] | None,
    max_element_mae: float | dict[int | str, float] | None = None,
    max_element_p90: float | dict[int | str, float] | None = None,
    max_element_max_err: float | dict[int | str, float] | None = None,
    require_zero_candidates: bool = False,
    selected_count: int | None = None,
) -> tuple[bool, dict[str, Any]]:
    """Evaluate per-element force errors against physics-based stopping criteria.

    Enforces non-vacuous convergence: returns ``converged=False`` if
    ``element_metrics`` is empty/missing, if no error threshold is configured,
    if any explicitly targeted element is absent from ``element_metrics``, if
    any evaluated metric is missing or non-finite, or if
    ``require_zero_candidates=True`` and ``selected_count != 0``.

    Parameters
    ----------
    element_metrics : dict of int to dict or None
        Per-element force error metrics produced by ``PerElementLLPR.calibrate()``
        and stored in ``EnsembleState["element_metrics"]``.
    max_element_mae : float or dict[int | str, float] or None, optional
        Maximum allowed per-element force MAE in eV/A (scalar or per-element mapping
        keyed by atomic number or chemical symbol).
    max_element_p90 : float or dict[int | str, float] or None, optional
        Maximum allowed per-element force 90th-percentile error in eV/A.
    max_element_max_err : float or dict[int | str, float] or None, optional
        Maximum allowed per-element worst force error in eV/A.
    require_zero_candidates : bool, default=False
        If True, also require ``selected_count == 0`` for convergence.
    selected_count : int or None, optional
        Number of structures selected in the current active-learning iteration.

    Returns
    -------
    converged : bool
        True if and only if all non-vacuous element and candidate gates pass.
    report : dict of str to Any
        Structured convergence report with ``converged``, ``rows``,
        ``failing_elements``, ``reason``, ``require_zero_candidates``, and
        ``selected_count``.
    """
    metric_limits: dict[str, float | dict[int, float]] = {}
    for metric_name, raw_spec in (
        ("mae", max_element_mae),
        ("p90", max_element_p90),
        ("max_err", max_element_max_err),
    ):
        norm = _normalize_element_thresholds(raw_spec, metric_name)
        if norm is not None:
            metric_limits[metric_name] = norm

    if not element_metrics:
        report: dict[str, Any] = {
            "converged": False,
            "rows": [],
            "failing_elements": [],
            "reason": "element_metrics is missing or empty.",
            "require_zero_candidates": bool(require_zero_candidates),
            "selected_count": selected_count,
        }
        return False, report

    normalized_metrics: dict[int, dict[str, Any]] = {}
    for raw_z, stats in element_metrics.items():
        if isinstance(stats, dict):
            normalized_metrics[_resolve_atomic_number(raw_z)] = stats

    if not normalized_metrics:
        report = {
            "converged": False,
            "rows": [],
            "failing_elements": [],
            "reason": "element_metrics contains no valid element entries.",
            "require_zero_candidates": bool(require_zero_candidates),
            "selected_count": selected_count,
        }
        return False, report

    explicit_targets: set[int] = set()
    for limit_spec in metric_limits.values():
        if isinstance(limit_spec, dict):
            explicit_targets.update(limit_spec.keys())

    all_z = sorted(set(normalized_metrics.keys()) | explicit_targets)
    rows: list[dict[str, Any]] = []
    failing_elements: list[str] = []
    evaluated_any_check = False

    for z in all_z:
        symbol = _symbol_for_z(z)
        stats = normalized_metrics.get(z)
        failures: list[str] = []

        if stats is None:
            evaluated_any_check = True
            failures.append("missing from element_metrics")
            row = {
                "z": z,
                "symbol": symbol,
                "n_atoms": 0,
                "mae": None,
                "p90": None,
                "max_err": None,
                "passed": False,
                "failures": failures,
            }
            rows.append(row)
            failing_elements.append(symbol)
            continue

        for metric_name, limit_spec in metric_limits.items():
            thr = (
                limit_spec.get(z) if isinstance(limit_spec, dict) else float(limit_spec)
            )
            if thr is None:
                continue
            evaluated_any_check = True
            raw_val = stats.get(metric_name)
            if raw_val is None or not math.isfinite(float(raw_val)):
                failures.append(
                    f"{metric_name}=missing/non-finite (limit <= {thr:.4f})"
                )
            else:
                val_f = float(raw_val)
                if val_f > thr:
                    failures.append(f"{metric_name}={val_f:.4f} > {thr:.4f}")

        passed = len(failures) == 0 and bool(metric_limits)
        if failures:
            failing_elements.append(symbol)

        rows.append(
            {
                "z": z,
                "symbol": symbol,
                "n_atoms": int(stats.get("n_atoms", 0)),
                "mae": stats.get("mae"),
                "p90": stats.get("p90"),
                "max_err": stats.get("max_err"),
                "passed": passed,
                "failures": failures,
            }
        )

    reasons: list[str] = []
    if not metric_limits or not evaluated_any_check:
        reasons.append("No convergence error thresholds configured.")
    if failing_elements:
        reasons.append(f"Failing elements: {', '.join(failing_elements)}.")

    candidate_gate_failed = bool(require_zero_candidates and selected_count != 0)
    if candidate_gate_failed:
        reasons.append(
            f"require_zero_candidates=True but selected_count={selected_count}."
        )

    converged = bool(
        metric_limits
        and evaluated_any_check
        and not failing_elements
        and not candidate_gate_failed
    )
    reason = (
        "All elements passed convergence thresholds."
        if converged
        else " ".join(reasons)
    )

    report = {
        "converged": converged,
        "rows": rows,
        "failing_elements": failing_elements,
        "reason": reason,
        "require_zero_candidates": bool(require_zero_candidates),
        "selected_count": selected_count,
    }
    return converged, report


def log_convergence_table(report: dict[str, Any], iteration: int | None = None) -> str:
    """Format and log a per-element convergence summary table via ``logger.info``.

    Parameters
    ----------
    report : dict of str to Any
        Report dictionary returned by [`evaluate_element_convergence`][mlipflow.data.selection.evaluate_element_convergence].
    iteration : int or None, optional
        Active-learning iteration index displayed in the table header.

    Returns
    -------
    str
        Formatted multiline convergence table string.
    """
    iter_tag = f" (iteration {iteration})" if iteration is not None else ""
    status_tag = "CONVERGED" if report.get("converged") else "NOT CONVERGED"

    def _fmt_metric(val: Any) -> str:
        if val is None:
            return "     n/a"
        val_f = float(val)
        if not math.isfinite(val_f):
            return f"{val_f:>8}"
        return f"{val_f:8.4f}"

    lines = [
        f"Element-wise convergence check{iter_tag}: {status_tag}",
        "   Z | Sym |      N |      MAE |      p90 |   MaxErr | Status",
        "-----+-----+--------+----------+----------+----------+-------",
    ]
    rows = report.get("rows", [])
    if rows:
        for row in rows:
            row_status = "PASS" if row.get("passed") else "FAIL"
            lines.append(
                f" {int(row['z']):3d} | {row['symbol']!s:>3s} | "
                f"{int(row.get('n_atoms', 0)):6d} | "
                f"{_fmt_metric(row.get('mae'))} | "
                f"{_fmt_metric(row.get('p90'))} | "
                f"{_fmt_metric(row.get('max_err'))} | {row_status}"
            )
    else:
        lines.append("  (no per-element metrics available)")

    if not report.get("converged"):
        lines.append(f"Reason: {report.get('reason', 'Not converged.')}")
        lines.extend(
            f"  FAIL {row['symbol']} (Z={row['z']}): {'; '.join(row['failures'])}"
            for row in rows
            if row.get("failures")
        )

    table = "\n".join(lines)
    for line in lines:
        logger.info("%s", line)
    return table


def _load_pool_configs(
    pool_file: str | Path | Sequence[str | Path] | ConfigSet | Sequence[Atoms],
) -> list[Atoms]:
    """Load pool configurations as fresh ``Atoms`` copies from files, ConfigSet, or sequence."""
    if isinstance(pool_file, ConfigSet):
        return [at.copy() for at in pool_file]
    if isinstance(pool_file, str | Path):
        return [at.copy() for at in ConfigSet(str(pool_file))]
    pool_list = list(pool_file)
    if not pool_list:
        return []
    if isinstance(pool_list[0], str | Path):
        return [at.copy() for at in ConfigSet([str(p) for p in pool_list])]
    return [at.copy() for at in pool_list]


def _can_use_inline_uq(
    pool_configs: Sequence[Atoms],
    max_uq_key: str,
    uq_delta_key: str,
    uq_model_key: str,
    delta: float,
    resolved_uq_name: str,
    uq_scope_key: str | None = None,
    atom_indices: slice | Sequence[int] | np.ndarray | None = None,
    exclude_fixed: bool = True,
) -> bool:
    """Validate whether pre-populated inline UQ scores can safely pre-filter the pool.

    When ``uq_scope_key`` is given, each frame must carry a scope signature equal
    to the one implied by ``atom_indices`` and ``exclude_fixed``; frames without
    a signature or with a different one are rescored in full.
    """
    missing_count = sum(1 for at in pool_configs if max_uq_key not in at.info)
    if missing_count > 0:
        logger.warning(
            "Inline UQ key %r missing on %d / %d pool frames; "
            "falling back to full-pool descriptor extraction.",
            max_uq_key,
            missing_count,
            len(pool_configs),
        )
        return False

    for at in pool_configs:
        if math.isnan(float(at.info[max_uq_key])):
            logger.warning(
                "Inline UQ key %r contains NaN; falling back to full-pool descriptor extraction.",
                max_uq_key,
            )
            return False
        if uq_delta_key in at.info:
            stored_delta = float(at.info[uq_delta_key])
            if not math.isclose(stored_delta, float(delta), rel_tol=0.0, abs_tol=1e-9):
                logger.warning(
                    "Inline UQ provenance mismatch on %s (expected delta=%s, found %s); "
                    "falling back to full-pool scoring.",
                    uq_delta_key,
                    delta,
                    stored_delta,
                )
                return False
        if uq_model_key in at.info:
            stored_model = str(at.info[uq_model_key])
            if stored_model != resolved_uq_name:
                logger.warning(
                    "Inline UQ provenance mismatch on %s (expected %r, found %r); "
                    "falling back to full-pool scoring.",
                    uq_model_key,
                    resolved_uq_name,
                    stored_model,
                )
                return False
        if uq_scope_key is not None:
            expected_scope = uq_scope_signature(at, atom_indices, exclude_fixed)
            stored_scope = at.info.get(uq_scope_key)
            if stored_scope is None or str(stored_scope) != expected_scope:
                logger.warning(
                    "Inline UQ atom scope mismatch on %s (expected %r, found %r); "
                    "falling back to full-pool scoring.",
                    uq_scope_key,
                    expected_scope,
                    stored_scope,
                )
                return False
    return True


def _write_selected_configs(
    out_file: str | Path, selected_configs: list[Atoms]
) -> None:
    """Atomically write selected configurations (or a 0-byte file if none were selected)."""
    out_path = Path(out_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=".xyz", dir=out_path.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        if selected_configs:
            OutputSpec(str(tmp_path), overwrite=True).write(ConfigSet(selected_configs))
        else:
            tmp_path.write_text("", encoding="utf-8")
        tmp_path.replace(out_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def select_by_uncertainty(
    pool_file: str | Path | Sequence[str | Path] | ConfigSet | Sequence[Atoms],
    out_file: str | Path,
    mlip_strategy: MACEModel,
    uq_file: str | Path | None = None,
    force_tol_eVA: float = 0.10,
    min_select_count: int = 0,
    max_select_count: int | None = None,
    atom_indices: slice | Sequence[int] | np.ndarray | None = None,
    exclude_fixed: bool = True,
    delta: float = 0.50,
    device: str = "cpu",
    dtype: str = "float32",
    element_metrics: dict[int, dict[str, Any]] | None = None,
    element_error_target: float | dict[int, float] | None = None,
    element_error_metric: str = "p90",
    use_inline_uq: bool = False,
) -> list[Atoms]:
    """Select non-redundant uncertain structures via Sequential Batch LLPR.

    Loads a calibrated [`PerElementLLPR`][mlipflow.data.llpr.PerElementLLPR] artefact,
    identifies candidate structures whose calibrated worst-atom force-error bound
    exceeds ``force_tol_eVA`` (at miscoverage ``delta``, default ``0.50``), and applies
    greedy per-element Gram/Cholesky updates on an in-memory copy of the Gram
    matrices to suppress near-duplicate local atomic environments without an
    arbitrary per-iteration count cap.

    Parameters
    ----------
    pool_file : str or Path or Sequence or ConfigSet
        Pool configurations (file path, list of paths, ``ConfigSet``, or ``Atoms``).
    out_file : str or Path
        Output XYZ file path for selected configurations.
    mlip_strategy : MACEModel
        MLIP strategy providing ``model_file``, ``mlip_prefix``, and default ``uq_file``.
    uq_file : str or Path or None, optional
        Path to the serialised ``PerElementLLPR`` ``.pt`` artefact. Defaults to
        ``mlip_strategy.uq_file``.
    force_tol_eVA : float, default=0.10
        Physical worst-atom force-error tolerance in eV/A.
    min_select_count : int, default=0
        Optional greedy top-K fallback count when zero structures exceed
        ``force_tol_eVA``, activated only if at least one element in
        ``element_metrics`` exceeds ``element_error_target``.
    max_select_count : int or None, optional
        Optional maximum number of structures to select when ``n_passing > 0``.
        When ``None`` (default), selects until all remaining candidates drop
        below ``force_tol_eVA``.
    atom_indices : slice or Sequence of int or np.ndarray, optional
        Optional subset of active atom indices to score.
    exclude_fixed : bool, default=True
        If True, excludes ASE ``FixAtoms`` constrained atoms from scoring.
    delta : float, default=0.50
        Split-conformal miscoverage level for calibrated bounds (``0.50`` = expected error).
    device : str, default="cpu"
        PyTorch device for MACE descriptor extraction and LLPR solves.
    dtype : str, default="float32"
        Default floating-point precision for ``MACECalculator``.
    element_metrics : dict of int to dict, optional
        Per-element validation metrics (``mae``, ``p90``, ``max_err``) keyed by
        atomic number ``Z``. If ``None``, falls back to ``llpr.element_metrics``
        stored in the ``.pt`` artefact.
    element_error_target : float or dict of int to float or None, optional
        Target element error in eV/A gating the ``min_select_count`` fallback.
        Defaults to ``force_tol_eVA`` when ``None``.
    element_error_metric : {"mae", "p90", "max_err"}, default="p90"
        Per-element metric key compared against ``element_error_target``.
    use_inline_uq : bool, default=False
        If True and ``{prefix}max_uq`` is already populated on every pool frame
        (with matching provenance tags if present), pre-filter frames below
        ``force_tol_eVA`` before extracting MACE descriptors only for passing
        structures.

    Returns
    -------
    list of Atoms
        Selected non-redundant configurations (also written to ``out_file``).

    Raises
    ------
    FileNotFoundError
        If the resolved ``uq_file`` does not exist on disk or is empty.
    ValueError
        If ``element_error_metric`` is invalid.
    """
    if element_error_metric not in _VALID_ERROR_METRICS:
        raise ValueError(
            f"Invalid element_error_metric={element_error_metric!r}. "
            f"Expected one of {_VALID_ERROR_METRICS}."
        )

    resolved_uq = (
        uq_file if uq_file is not None else getattr(mlip_strategy, "uq_file", None)
    )
    uq_path = Path(resolved_uq) if resolved_uq is not None else None
    if uq_path is None or not uq_path.exists() or uq_path.stat().st_size == 0:
        resolved_abs = str(uq_path.resolve()) if uq_path is not None else None
        raise FileNotFoundError(
            f"Calibrated LLPR artefact not found or empty: {resolved_uq!r} "
            f"(resolved: {resolved_abs!r}, cwd: {str(Path.cwd())!r}). "
            "Run post-fit LLPR calibration before uncertainty selection."
        )

    llpr = PerElementLLPR.load(resolved_uq, device=device)
    effective_metrics = element_metrics or llpr.element_metrics or None

    pool_configs = _load_pool_configs(pool_file)
    if not pool_configs:
        logger.info("Pool is empty; writing empty selection output to %s.", out_file)
        _write_selected_configs(out_file, [])
        return []

    logger.info(
        "Loaded LLPR artefact %s and %d pool configurations "
        "(device=%s, dtype=%s, tau_F=%.3f eV/A, delta=%.2f, max_select_count=%s).",
        resolved_uq,
        len(pool_configs),
        device,
        dtype,
        force_tol_eVA,
        delta,
        max_select_count,
    )

    prefix = getattr(mlip_strategy, "mlip_prefix", "MACE_")
    if not isinstance(prefix, str):
        prefix = "MACE_"
    atom_uq_key = f"{prefix}atom_uq"
    max_uq_key = f"{prefix}max_uq"
    uq_delta_key = f"{prefix}uq_delta"
    uq_model_key = f"{prefix}uq_model"
    uq_scope_key = f"{prefix}uq_scope"
    resolved_uq_name = Path(resolved_uq).name

    cal = llpr.get_calibration(delta)
    q_atom = float(cal["q_atom"])
    q_atom_by_z: dict[int, float] = dict(cal["q_atom_by_z"])
    q_struct = float(cal["q_struct"])

    mace_calc_holder: list[Any] = []

    def _get_mace_calc() -> Any:
        if not mace_calc_holder:
            mace_calc_holder.append(
                MACECalculator(
                    model_paths=str(Path(mlip_strategy.model_file).resolve()),
                    device=device,
                    default_dtype=dtype,
                )
            )
        return mace_calc_holder[0]

    def _extract_and_score(
        indices: Sequence[int],
    ) -> tuple[list[np.ndarray], list[np.ndarray], list[float]]:
        n_total = len(indices)
        if n_total == 0:
            return [], [], []
        logger.info(
            "Extracting MACE descriptors and LLPR scores for %d configurations on %s...",
            n_total,
            device,
        )
        mace_calc = _get_mace_calc()
        descs_list: list[np.ndarray] = []
        nums_list: list[np.ndarray] = []
        struct_scores: list[float] = []
        t0 = time.monotonic()
        progress_interval = 100
        for pos, idx in enumerate(indices, start=1):
            at = pool_configs[idx]
            active_idx = llpr._get_active_indices(at, atom_indices, exclude_fixed)
            full_atom_uq = np.zeros(len(at), dtype=np.float64)
            if len(active_idx) == 0:
                descs_list.append(
                    np.empty((0, llpr.feature_dim or 0), dtype=np.float64)
                )
                nums_list.append(np.empty(0, dtype=int))
                struct_uq = 0.0
            else:
                desc = llpr._extract_descriptors(at, mace_calc)[active_idx]
                nums = at.get_atomic_numbers()[active_idx]
                raw = llpr._score_feature_array(desc, nums)
                cal_atom = llpr._apply_atom_calibration(raw, nums, q_atom, q_atom_by_z)
                full_atom_uq[active_idx] = cal_atom
                struct_uq = llpr._scale_struct_score(float(np.max(cal_atom)), q_struct)
                descs_list.append(desc)
                nums_list.append(nums)
            if math.isnan(struct_uq):
                logger.warning(
                    "Pool configuration %d produced NaN LLPR score; treating as non-passing.",
                    idx,
                )
            at.arrays[atom_uq_key] = full_atom_uq
            at.info[max_uq_key] = float(struct_uq)
            at.info[uq_delta_key] = float(delta)
            at.info[uq_model_key] = resolved_uq_name
            at.info[uq_scope_key] = uq_scope_signature(at, atom_indices, exclude_fixed)
            struct_scores.append(float(struct_uq))
            if pos % progress_interval == 0 or pos == n_total:
                elapsed = time.monotonic() - t0
                rate = pos / elapsed if elapsed > 0 else 0.0
                eta = (n_total - pos) / rate if rate > 0 else 0.0
                logger.info(
                    "Descriptor extraction progress: %d / %d frames "
                    "(%.1fs elapsed, %.1f frames/s, ETA %.1fs).",
                    pos,
                    n_total,
                    elapsed,
                    rate,
                    eta,
                )
        return descs_list, nums_list, struct_scores

    inline_fast_path = use_inline_uq and _can_use_inline_uq(
        pool_configs,
        max_uq_key=max_uq_key,
        uq_delta_key=uq_delta_key,
        uq_model_key=uq_model_key,
        delta=delta,
        resolved_uq_name=resolved_uq_name,
        uq_scope_key=uq_scope_key,
        atom_indices=atom_indices,
        exclude_fixed=exclude_fixed,
    )

    all_descs: list[np.ndarray] | None = None
    all_nums: list[np.ndarray] | None = None
    all_scores: list[float] | None = None
    selected_indices: list[int] = []

    if inline_fast_path:
        passing_indices = [
            i
            for i, at in enumerate(pool_configs)
            if float(at.info[max_uq_key]) > force_tol_eVA
        ]
        logger.info(
            "Using inline UQ pre-filter (%s): %d / %d frames exceed tau_F=%.3f eV/A.",
            max_uq_key,
            len(passing_indices),
            len(pool_configs),
            force_tol_eVA,
        )
        if passing_indices:
            pass_descs, pass_nums, pass_scores = _extract_and_score(passing_indices)
            rel_selected = llpr.select_sequential_batch(
                candidate_descs=pass_descs,
                candidate_numbers=pass_nums,
                force_tol_eVA=force_tol_eVA,
                delta=delta,
                max_select_count=max_select_count,
                initial_scores=pass_scores,
            )
            selected_indices = [passing_indices[r] for r in rel_selected]
    else:
        logger.info(
            "Running full-pool MACE descriptor extraction and LLPR scoring on %d frames...",
            len(pool_configs),
        )
        all_indices = list(range(len(pool_configs)))
        all_descs, all_nums, all_scores = _extract_and_score(all_indices)
        passing_indices = [
            i for i, score in enumerate(all_scores) if score > force_tol_eVA
        ]
        if passing_indices:
            rel_selected = llpr.select_sequential_batch(
                candidate_descs=[all_descs[i] for i in passing_indices],
                candidate_numbers=[all_nums[i] for i in passing_indices],
                force_tol_eVA=force_tol_eVA,
                delta=delta,
                max_select_count=max_select_count,
                initial_scores=[all_scores[i] for i in passing_indices],
            )
            selected_indices = [passing_indices[r] for r in rel_selected]

    # Optional diversity-preserving fallback when n_passing == 0
    if not selected_indices and min_select_count > 0:
        target = force_tol_eVA if element_error_target is None else element_error_target
        if not effective_metrics:
            logger.warning(
                "min_select_count=%d requested with n_passing=0, but element_metrics "
                "is unavailable in state and %s; suppressing fallback and returning 0 structures.",
                min_select_count,
                resolved_uq,
            )
        elif _element_exceeds_target(effective_metrics, target, element_error_metric):
            logger.info(
                "0 structures exceeded tau_F=%.3f eV/A; running greedy top-%d fallback.",
                force_tol_eVA,
                min_select_count,
            )
            if all_descs is None or all_nums is None or all_scores is None:
                all_descs, all_nums, all_scores = _extract_and_score(
                    list(range(len(pool_configs)))
                )
            selected_indices = llpr.select_sequential_batch(
                candidate_descs=all_descs,
                candidate_numbers=all_nums,
                force_tol_eVA=force_tol_eVA,
                delta=delta,
                top_k=min_select_count,
                initial_scores=all_scores,
            )
        else:
            logger.info(
                "0 structures exceeded tau_F=%.3f eV/A and all element metrics are "
                "within target; skipping min_select_count fallback.",
                force_tol_eVA,
            )

    selected_configs = [pool_configs[i] for i in selected_indices]
    _write_selected_configs(out_file, selected_configs)

    logger.info(
        "Sequential Batch LLPR selected %d / %d structures (%d passed tau_F=%.3f eV/A at delta=%.2f) -> %s",
        len(selected_configs),
        len(pool_configs),
        len(passing_indices),
        force_tol_eVA,
        delta,
        out_file,
    )
    return selected_configs
