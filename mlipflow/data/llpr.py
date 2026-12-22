from __future__ import annotations

import hashlib
import heapq
import logging
import math
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from scipy.stats import spearmanr
from wfl.configset import ConfigSet

from mlipflow.utils._helpers import get_fixed_atom_mask

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from ase import Atoms
    from ase.calculators.calculator import Calculator
    from mace.calculators import MACECalculator

logger = logging.getLogger(__name__)

DEFAULT_LAMBDA_GRID: tuple[float, ...] = (1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2)
DEFAULT_CALIBRATION_DELTAS: tuple[float, ...] = (0.50, 0.20, 0.10)


@contextmanager
def _cap_torch_threads(max_threads: int = 4):
    """Temporarily cap PyTorch intra-op CPU threads to avoid OpenMP thrashing."""
    orig_threads = torch.get_num_threads()
    capped = orig_threads > max_threads
    if capped:
        torch.set_num_threads(max_threads)
    try:
        yield
    finally:
        if capped:
            torch.set_num_threads(orig_threads)


def _iter_configs(configs: str | Path | ConfigSet | Iterable[Atoms]) -> Iterable[Atoms]:
    """Yield ``Atoms`` from a file path, ``ConfigSet``, or iterable of ``Atoms``."""
    if isinstance(configs, str | Path):
        return ConfigSet(str(configs))
    return configs


def uq_scope_signature(
    atoms: Atoms,
    atom_indices: slice | Sequence[int] | np.ndarray | None = None,
    exclude_fixed: bool = True,
) -> str:
    """Return a compact signature of the atoms covered by an uncertainty bound.

    Parameters
    ----------
    atoms : ase.Atoms
        Structure the bound refers to.
    atom_indices : slice or Sequence of int or np.ndarray, optional
        Requested atom subset; ``None`` means all atoms.
    exclude_fixed : bool, default=True
        Whether ``FixAtoms``-constrained atoms are excluded.

    Returns
    -------
    str
        ``"<n_active>:<sha1>"`` over the resolved, sorted active indices, so
        equivalent requests (e.g. ``None`` and ``slice(None)``) compare equal.
    """
    idx = np.sort(
        PerElementLLPR._get_active_indices(atoms, atom_indices, exclude_fixed)
    ).astype(np.int64)
    digest = hashlib.sha1(idx.tobytes()).hexdigest()[:16]
    return f"{len(idx)}:{digest}"


class PerElementLLPR:
    """Per-element Last-Layer Prediction Rigidity (LLPR) with split-conformal calibration.

    Operates on frozen MACE descriptors to provide calibrated per-atom and
    worst-atom structure force-error bounds in physical units (eV/A):

    1. Streams over training configurations to accumulate per-element ``float64``
       Gram matrices $G_Z = F_Z^T F_Z$ and lower-triangular Cholesky factors
       $L_Z$ of $A_Z = G_Z + \\sigma_Z^2 I$.
    2. Evaluates deterministic raw leverage $\\sqrt{f_i^T A_Z^{-1} f_i}$ via
       ``torch.linalg.solve_triangular`` (never explicit inversion).
    3. Fits per-element split-conformal multipliers ``q_atom_by_z[Z]`` and
       structure-level correction factors ``q_struct`` at multiple coverage levels
       (default ``deltas=(0.50, 0.20, 0.10)``) in a single pass over held-out
       ``dft_test`` configurations.

    Parameters
    ----------
    lambda_reg : float, default=1e-4
        Dimensionless ridge regularisation scaled by ``tr(G_Z) / D`` per element.
    invariants_only : bool, default=True
        Whether to request invariant-only descriptors from ``MACECalculator``.
    device : str, default="cpu"
        PyTorch device for Gram matrices and Cholesky triangular solves.
    default_delta : float, default=0.20
        Default miscoverage rate used by ``score_atoms`` / ``score_configs`` when
        ``calibrated=True`` and ``delta`` is omitted (0.20 corresponds to 80% coverage).
    eps : float, default=1e-12
        Numerical stabiliser added to raw denominators in conformal ratios.
    """

    def __init__(
        self,
        lambda_reg: float = 1e-4,
        invariants_only: bool = True,
        device: str = "cpu",
        default_delta: float = 0.20,
        eps: float = 1e-12,
    ) -> None:
        self.lambda_reg = float(lambda_reg)
        self.invariants_only = bool(invariants_only)
        self.device = str(device)
        self.default_delta = float(default_delta)
        self.eps = float(eps)

        # Fitted state
        self.gram_matrices: dict[int, torch.Tensor] = {}
        self.atom_counts: dict[int, int] = {}
        self.cholesky_factors: dict[int, torch.Tensor] = {}
        self.feature_dim: int | None = None

        # Multi-level split-conformal calibration keyed by miscoverage delta
        self.calibrations: dict[float, dict[str, Any]] = {}
        self.element_metrics: dict[int, dict[str, Any]] = {}

    @property
    def q_atom(self) -> float:
        """Global fallback multiplier at ``default_delta`` (1.0 if uncalibrated)."""
        cal = self.calibrations.get(self.default_delta)
        return float(cal["q_atom"]) if cal is not None else 1.0

    @property
    def q_atom_by_z(self) -> dict[int, float]:
        """Per-element multipliers at ``default_delta`` (empty if uncalibrated)."""
        cal = self.calibrations.get(self.default_delta)
        return dict(cal["q_atom_by_z"]) if cal is not None else {}

    @property
    def q_struct(self) -> float:
        """Structure-level conformal correction at ``default_delta`` (1.0 if uncalibrated)."""
        cal = self.calibrations.get(self.default_delta)
        return float(cal["q_struct"]) if cal is not None else 1.0

    def get_calibration(self, delta: float | None = None) -> dict[str, Any]:
        """Return calibration multipliers for the requested miscoverage level ``delta``.

        Parameters
        ----------
        delta : float or None, optional
            Miscoverage rate (e.g. ``0.50``, ``0.20``, ``0.10``). If ``None``,
            uses ``self.default_delta`` (returning neutral multipliers if ``calibrate``
            has not been called yet).

        Returns
        -------
        dict of str to Any
            Dictionary with keys ``"q_atom"``, ``"q_atom_by_z"``, and ``"q_struct"``.

        Raises
        ------
        KeyError
            If an explicit ``delta`` was requested that is not present in
            ``self.calibrations``.
        """
        if delta is None:
            if not self.calibrations:
                return {"q_atom": 1.0, "q_atom_by_z": {}, "q_struct": 1.0}
            target_delta = self.default_delta
        else:
            target_delta = float(delta)

        if target_delta in self.calibrations:
            return self.calibrations[target_delta]

        for key, value in self.calibrations.items():
            if math.isclose(key, target_delta, rel_tol=0.0, abs_tol=1e-9):
                return value

        available = sorted(self.calibrations.keys())
        raise KeyError(
            f"Requested calibration delta={target_delta!r} is not available. "
            f"Calibrated deltas: {available}."
        )

    @staticmethod
    def _get_active_indices(
        atoms: Atoms,
        atom_indices: slice | Sequence[int] | np.ndarray | None = None,
        exclude_fixed: bool = True,
    ) -> np.ndarray:
        """Return active atom indices, optionally excluding ASE ``FixAtoms`` constraints."""
        n_atoms = len(atoms)
        if atom_indices is not None:
            if isinstance(atom_indices, slice):
                idx = np.arange(*atom_indices.indices(n_atoms), dtype=int)
            else:
                idx = np.asarray(atom_indices, dtype=int)
        else:
            idx = np.arange(n_atoms, dtype=int)

        if exclude_fixed and atoms.constraints:
            fixed_mask = get_fixed_atom_mask(atoms)
            return idx[~fixed_mask[idx]]
        return idx

    def _extract_descriptors(
        self, atoms: Atoms, mace_calc: MACECalculator | Any
    ) -> np.ndarray:
        """Extract per-atom descriptors from ``mace_calc`` as a ``float64`` array."""
        desc = mace_calc.get_descriptors(atoms, invariants_only=self.invariants_only)
        return np.asarray(desc, dtype=np.float64)

    @staticmethod
    def _compute_sigma2(gram: torch.Tensor, lambda_reg: float) -> float:
        """Compute trace-scaled prior variance ``sigma_Z^2`` for a Gram matrix."""
        dim = gram.shape[0]
        trace_scale = torch.trace(gram).item() / dim
        return max(float(lambda_reg) * trace_scale, 1e-12)

    @staticmethod
    def _factorize_gram(gram: torch.Tensor, sigma2: float) -> torch.Tensor:
        """Compute ``float64`` Cholesky factor ``L`` of ``gram + sigma2 * I``."""
        dim = gram.shape[0]
        eye = torch.eye(dim, dtype=torch.float64, device=gram.device)
        reg_mat = gram + float(sigma2) * eye
        for attempt in range(5):
            try:
                return torch.linalg.cholesky(reg_mat)
            except torch.linalg.LinAlgError:
                reg_mat = reg_mat + (10.0**attempt) * float(sigma2) * eye
        raise RuntimeError("Cholesky factorization failed for regularized Gram matrix.")

    def _factorize(self, lambda_reg: float | None = None) -> None:
        """Compute ``float64`` Cholesky factors ``L_Z`` of ``G_Z + sigma_Z^2 I``."""
        if lambda_reg is not None:
            self.lambda_reg = float(lambda_reg)

        self.cholesky_factors = {}
        for z, gram in self.gram_matrices.items():
            sigma2 = self._compute_sigma2(gram, self.lambda_reg)
            try:
                self.cholesky_factors[z] = self._factorize_gram(gram, sigma2)
            except RuntimeError as exc:
                raise RuntimeError(
                    f"Cholesky factorization failed for element Z={z}."
                ) from exc

    def fit(
        self,
        train_configs: str | Path | ConfigSet | Iterable[Atoms],
        mace_calc: MACECalculator | Any,
        atom_indices: slice | Sequence[int] | np.ndarray | None = None,
        exclude_fixed: bool = True,
    ) -> PerElementLLPR:
        """Stream over training configurations and accumulate per-element Gram matrices.

        Parameters
        ----------
        train_configs : str or Path or ConfigSet or Iterable of Atoms
            Training configurations used to build per-element Gram matrices.
        mace_calc : MACECalculator
            Frozen MACE calculator exposing ``get_descriptors(atoms, invariants_only=...)``.
        atom_indices : slice or Sequence of int or np.ndarray, optional
            Optional subset of atom indices to include.
        exclude_fixed : bool, default=True
            If True, excludes atoms constrained by ASE ``FixAtoms`` constraints.

        Returns
        -------
        PerElementLLPR
            Fitted instance (``self``).

        Raises
        ------
        ValueError
            If ``train_configs`` yields no active atoms.
        """
        self.gram_matrices = {}
        self.atom_counts = {}
        self.cholesky_factors = {}
        self.feature_dim = None
        self.calibrations = {}
        self.element_metrics = {}

        n_configs = 0
        for at in _iter_configs(train_configs):
            n_configs += 1
            idx = self._get_active_indices(at, atom_indices, exclude_fixed)
            if len(idx) == 0:
                continue
            desc = self._extract_descriptors(at, mace_calc)[idx]
            numbers = at.get_atomic_numbers()[idx]

            if self.feature_dim is None:
                self.feature_dim = int(desc.shape[1])

            feats = torch.as_tensor(desc, dtype=torch.float64, device=self.device)
            for z in np.unique(numbers):
                z_int = int(z)
                fz = feats[numbers == z]
                if z_int not in self.gram_matrices:
                    self.gram_matrices[z_int] = torch.zeros(
                        (self.feature_dim, self.feature_dim),
                        dtype=torch.float64,
                        device=self.device,
                    )
                    self.atom_counts[z_int] = 0
                self.gram_matrices[z_int] += fz.T @ fz
                self.atom_counts[z_int] += int(fz.shape[0])

        if not self.gram_matrices:
            raise ValueError("train_configs yielded no active atoms to fit.")

        self._factorize(self.lambda_reg)
        logger.info(
            "Fitted PerElementLLPR on %d configs (D=%d, atom_counts=%s).",
            n_configs,
            self.feature_dim,
            self.atom_counts,
        )
        return self

    @staticmethod
    def _score_feature_tensor(
        feats: torch.Tensor,
        numbers: np.ndarray,
        cholesky_factors: dict[int, torch.Tensor],
    ) -> np.ndarray:
        """Compute deterministic raw per-atom LLPR std from a ``float64`` tensor."""
        scores = np.full(len(numbers), np.inf, dtype=np.float64)
        with torch.no_grad():
            for z in np.unique(numbers):
                z_int = int(z)
                if z_int not in cholesky_factors:
                    continue
                mask_np = numbers == z
                mask_t = torch.as_tensor(mask_np, dtype=torch.bool, device=feats.device)
                fz = feats[mask_t]  # (n_z, D)
                chol = cholesky_factors[z_int]  # (D, D)
                z_vec = torch.linalg.solve_triangular(chol, fz.T, upper=False)
                quad = torch.sum(z_vec**2, dim=0)
                scores[mask_np] = torch.sqrt(torch.clamp(quad, min=0.0)).cpu().numpy()
        return scores

    def _score_feature_array(
        self, feats_np: np.ndarray, numbers: np.ndarray
    ) -> np.ndarray:
        """Compute deterministic raw per-atom LLPR std ``sqrt(f^T A_Z^{-1} f)``."""
        if not self.cholesky_factors:
            raise RuntimeError(
                "PerElementLLPR must be fitted via fit() before scoring."
            )

        feats = torch.as_tensor(feats_np, dtype=torch.float64, device=self.device)
        return self._score_feature_tensor(feats, numbers, self.cholesky_factors)

    def select_sequential_batch(
        self,
        candidate_descs: Sequence[np.ndarray],
        candidate_numbers: Sequence[np.ndarray],
        force_tol_eVA: float = 0.10,
        delta: float = 0.50,
        top_k: int | None = None,
        max_select_count: int | None = None,
        initial_scores: Sequence[float] | None = None,
        log_interval: int = 25,
    ) -> list[int]:
        """Select non-redundant structures via Lazy Greedy per-element Gram/Cholesky updates.

        Works strictly on in-memory copies of ``self.gram_matrices`` and
        ``self.cholesky_factors`` while holding training prior variances
        $\\sigma_Z^2$ and split-conformal multipliers fixed so calibrated
        scores decrease monotonically as environments are selected. Uses Minoux's
        Lazy Greedy max-heap and a batched initial scoring pass to preserve
        exact greedy ordering at a fraction of eager ``solve_triangular`` calls.

        Parameters
        ----------
        candidate_descs : Sequence of np.ndarray
            Active-atom descriptor arrays of shape ``(n_active, D)`` per candidate.
        candidate_numbers : Sequence of np.ndarray
            Active-atom atomic numbers of shape ``(n_active,)`` per candidate.
        force_tol_eVA : float, default=0.10
            Physical worst-atom force-error tolerance in eV/A. Candidates whose
            updated score drops to ``<= force_tol_eVA`` are pruned automatically
            when ``top_k is None``.
        delta : float, default=0.50
            Miscoverage level for calibrated bounds (``0.50`` = expected error).
        top_k : int or None, optional
            If provided, selects up to ``top_k`` candidates in greedy Gram-update
            order without applying the ``force_tol_eVA`` pruning gate (used for
            diversity-preserving fallback selection).
        max_select_count : int or None, optional
            Optional maximum number of candidates to select when ``top_k is None``.
        initial_scores : Sequence of float or None, optional
            Optional pre-computed initial calibrated candidate scores matching
            ``candidate_descs`` length, skipping the initial batched pass.
        log_interval : int, default=25
            Emit a progress log line every ``log_interval`` selected candidates
            (set ``<= 0`` to suppress periodic progress logs).

        Returns
        -------
        list of int
            Indices into ``candidate_descs`` in greedy selection order.

        Raises
        ------
        RuntimeError
            If called before ``fit()``.
        ValueError
            If ``candidate_descs``, ``candidate_numbers``, or ``initial_scores``
            lengths differ.
        """
        if not self.gram_matrices or not self.cholesky_factors:
            raise RuntimeError(
                "PerElementLLPR must be fitted via fit() before batch selection."
            )
        if len(candidate_descs) != len(candidate_numbers):
            raise ValueError(
                "candidate_descs and candidate_numbers must have identical lengths."
            )
        if initial_scores is not None and len(initial_scores) != len(candidate_descs):
            raise ValueError(
                "initial_scores and candidate_descs must have identical lengths."
            )
        n_candidates = len(candidate_descs)
        if n_candidates == 0:
            return []
        if top_k is not None and top_k <= 0:
            return []
        if top_k is None and max_select_count is not None and max_select_count <= 0:
            return []

        cal = self.get_calibration(delta)
        q_atom = float(cal["q_atom"])
        q_atom_by_z: dict[int, float] = dict(cal["q_atom_by_z"])
        q_struct = float(cal["q_struct"])

        is_cpu = torch.device(self.device).type == "cpu"
        with _cap_torch_threads(4) if is_cpu else nullcontext():
            # Clone working Gram/Cholesky state and freeze training prior variances sigma_Z^2
            work_grams: dict[int, torch.Tensor] = {
                z: g.detach().clone() for z, g in self.gram_matrices.items()
            }
            work_chols: dict[int, torch.Tensor] = {
                z: chol.detach().clone() for z, chol in self.cholesky_factors.items()
            }
            sigma2_by_z: dict[int, float] = {
                z: self._compute_sigma2(g, self.lambda_reg)
                for z, g in self.gram_matrices.items()
            }

            # Pre-group per-element features once per candidate (zero-copy on CPU)
            cand_feats_by_z: list[dict[int, torch.Tensor]] = []
            cand_elem_sets: list[tuple[int, ...]] = []
            for descs, nums in zip(candidate_descs, candidate_numbers, strict=True):
                nums_arr = np.asarray(nums, dtype=int)
                if len(nums_arr) == 0:
                    cand_feats_by_z.append({})
                    cand_elem_sets.append(())
                    continue
                descs_np = np.ascontiguousarray(descs, dtype=np.float64)
                feats_t = torch.from_numpy(descs_np)
                if not is_cpu:
                    feats_t = feats_t.to(self.device)
                feats_map: dict[int, torch.Tensor] = {}
                for z in np.unique(nums_arr):
                    z_int = int(z)
                    mask_t = torch.from_numpy(nums_arr == z).to(
                        dtype=torch.bool, device=feats_t.device
                    )
                    feats_map[z_int] = feats_t[mask_t]
                cand_feats_by_z.append(feats_map)
                cand_elem_sets.append(tuple(feats_map.keys()))

            def _score_candidate(idx: int) -> float:
                feats_z = cand_feats_by_z[idx]
                if not feats_z:
                    return 0.0
                max_cal = 0.0
                has_unseen = False
                with torch.no_grad():
                    for z_int, fz in feats_z.items():
                        if torch.isnan(fz).any():
                            return float("nan")
                        if z_int not in work_chols:
                            has_unseen = True
                            continue
                        z_vec = torch.linalg.solve_triangular(
                            work_chols[z_int], fz.T, upper=False
                        )
                        quad = torch.sum(z_vec**2, dim=0)
                        if torch.isnan(quad).any():
                            return float("nan")
                        raw_max = float(
                            torch.sqrt(torch.clamp(quad, min=0.0)).max().item()
                        )
                        cal_max = self._scale_struct_score(
                            raw_max, q_atom_by_z.get(z_int, q_atom)
                        )
                        if cal_max > max_cal:
                            max_cal = cal_max
                if has_unseen:
                    return float("inf")
                return self._scale_struct_score(max_cal, q_struct)

            if initial_scores is not None:
                scores = [float(s) for s in initial_scores]
            else:
                cands_by_z: dict[int, list[int]] = {}
                for idx, feats_z in enumerate(cand_feats_by_z):
                    for z_int in feats_z:
                        cands_by_z.setdefault(z_int, []).append(idx)

                raw_elem_max = [0.0] * n_candidates
                has_nan = [False] * n_candidates
                has_inf = [False] * n_candidates
                with torch.no_grad():
                    for z_int, members in cands_by_z.items():
                        if z_int not in work_chols:
                            for i in members:
                                if torch.isnan(cand_feats_by_z[i][z_int]).any():
                                    has_nan[i] = True
                                else:
                                    has_inf[i] = True
                            continue
                        chunks = [cand_feats_by_z[i][z_int] for i in members]
                        all_fz = (
                            chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0)
                        )
                        z_vec = torch.linalg.solve_triangular(
                            work_chols[z_int], all_fz.T, upper=False
                        )
                        quad = torch.sum(z_vec**2, dim=0)
                        q_z = q_atom_by_z.get(z_int, q_atom)
                        offset = 0
                        for i, fz in zip(members, chunks, strict=True):
                            n_seg = fz.shape[0]
                            seg = quad[offset : offset + n_seg]
                            offset += n_seg
                            if torch.isnan(seg).any():
                                has_nan[i] = True
                            else:
                                raw_max_seg = float(
                                    torch.sqrt(torch.clamp(seg, min=0.0)).max().item()
                                )
                                val = self._scale_struct_score(raw_max_seg, q_z)
                                if val > raw_elem_max[i]:
                                    raw_elem_max[i] = val

                scores = [
                    float("nan")
                    if has_nan[i]
                    else (
                        float("inf")
                        if has_inf[i]
                        else self._scale_struct_score(raw_elem_max[i], q_struct)
                    )
                    for i in range(n_candidates)
                ]

            apply_tol = top_k is None
            max_picks: int | None = (
                min(int(top_k), n_candidates) if top_k is not None else max_select_count
            )

            heap: list[tuple[float, int, int]] = []
            for i, s in enumerate(scores):
                if math.isnan(s):
                    logger.warning("Skipping candidate %d with NaN LLPR score.", i)
                    continue
                if apply_tol and s <= force_tol_eVA:
                    continue
                heap.append((-s, i, 0))
            heapq.heapify(heap)

            logger.info(
                "Starting Lazy Greedy LLPR batch selection on %d / %d active candidates "
                "(mode=%s, max_picks=%s, device=%s).",
                len(heap),
                n_candidates,
                f"top_k={top_k}" if top_k is not None else f"tau_F={force_tol_eVA:.3f}",
                max_picks,
                self.device,
            )

            selected: list[int] = []
            elem_last_step: dict[int, int] = {}
            step = 0
            n_refreshes = 0
            t0 = time.monotonic()

            while heap:
                neg_score, idx, scored_at = heapq.heappop(heap)
                is_stale = any(
                    elem_last_step.get(z, 0) > scored_at for z in cand_elem_sets[idx]
                )
                if is_stale:
                    new_score = _score_candidate(idx)
                    n_refreshes += 1
                    if math.isnan(new_score):
                        logger.warning(
                            "Dropping candidate %d after NaN refreshed score.", idx
                        )
                        continue
                    if apply_tol and new_score <= force_tol_eVA:
                        continue
                    if heap:
                        top_neg, top_idx, _ = heap[0]
                        top_score = -top_neg
                        if new_score < top_score or (
                            new_score == top_score and idx > top_idx
                        ):
                            heapq.heappush(heap, (-new_score, idx, step))
                            continue
                    cur_score = new_score
                else:
                    cur_score = -neg_score
                    if apply_tol and cur_score <= force_tol_eVA:
                        continue

                selected.append(idx)
                step += 1

                if log_interval > 0 and len(selected) % log_interval == 0:
                    logger.info(
                        "LLPR selection progress: %d picked | top_score=%.4f eV/A | "
                        "heap=%d | refreshes=%d (%.1fs elapsed).",
                        len(selected),
                        cur_score,
                        len(heap),
                        n_refreshes,
                        time.monotonic() - t0,
                    )

                if not heap or (max_picks is not None and len(selected) >= max_picks):
                    break

                with torch.no_grad():
                    for z_int, fz in cand_feats_by_z[idx].items():
                        gram_update = fz.T @ fz
                        if z_int not in work_grams:
                            work_grams[z_int] = gram_update
                            sigma2_by_z[z_int] = self._compute_sigma2(
                                work_grams[z_int], self.lambda_reg
                            )
                        else:
                            work_grams[z_int] = work_grams[z_int] + gram_update
                        work_chols[z_int] = self._factorize_gram(
                            work_grams[z_int], sigma2_by_z[z_int]
                        )
                        elem_last_step[z_int] = step

            logger.info(
                "Finished Lazy Greedy LLPR selection: picked %d / %d candidates "
                "(%d lazy refreshes in %.2fs).",
                len(selected),
                n_candidates,
                n_refreshes,
                time.monotonic() - t0,
            )
            return selected

    @staticmethod
    def _scale_struct_score(max_atom_score: float, q_struct: float) -> float:
        """Scale a non-negative score by a multiplier, preserving ``NaN`` and ``inf``."""
        if math.isnan(max_atom_score) or math.isnan(q_struct):
            return float("nan")
        if math.isinf(max_atom_score) or math.isinf(q_struct):
            return float("inf")
        return float(q_struct) * float(max_atom_score)

    @staticmethod
    def _apply_atom_calibration(
        raw_scores: np.ndarray,
        numbers: np.ndarray,
        q_atom: float,
        q_atom_by_z: dict[int, float],
    ) -> np.ndarray:
        """Scale raw per-atom LLPR scores using element-specific multipliers."""
        cal_scores = np.empty_like(raw_scores, dtype=np.float64)
        for z in np.unique(numbers):
            mask = numbers == z
            q_z = q_atom_by_z.get(int(z), q_atom)
            raw_z = raw_scores[mask]
            if math.isinf(q_z):
                cal_scores[mask] = np.where(np.isnan(raw_z), np.nan, np.inf)
            else:
                with np.errstate(invalid="ignore"):
                    scaled = q_z * raw_z
                cal_scores[mask] = np.where(np.isinf(raw_z), raw_z, scaled)
        return cal_scores

    def score_atoms(
        self,
        atoms: Atoms,
        mace_calc: MACECalculator | Any,
        atom_indices: slice | Sequence[int] | np.ndarray | None = None,
        exclude_fixed: bool = True,
        calibrated: bool = True,
        delta: float | None = None,
    ) -> tuple[np.ndarray, float]:
        """Score a single ``Atoms`` configuration.

        Parameters
        ----------
        atoms : Atoms
            Atomic configuration to score.
        mace_calc : MACECalculator
            Frozen MACE calculator exposing ``get_descriptors``.
        atom_indices : slice or Sequence of int or np.ndarray, optional
            Optional subset of active atom indices.
        exclude_fixed : bool, default=True
            If True, excludes fixed atoms from scoring (assigned ``0.0``).
        calibrated : bool, default=True
            If True, applies per-element multipliers prior to max-pooling and
            scales the structure maximum by ``q_struct``.
        delta : float or None, optional
            Miscoverage level to use when ``calibrated=True`` (e.g. ``0.50``,
            ``0.20``, ``0.10``). Defaults to ``self.default_delta``.

        Returns
        -------
        atom_scores : np.ndarray of shape (len(atoms),)
            Per-atom LLPR score (``0.0`` on inactive/fixed atoms; ``inf`` on unseen Z).
        struct_score : float
            Worst active-atom score (calibrated in eV/A if ``calibrated=True``),
            or ``0.0`` when no active atoms remain.

        Raises
        ------
        RuntimeError
            If called before ``fit()``.
        KeyError
            If ``calibrated=True`` and ``delta`` is not available.
        """
        if not self.cholesky_factors:
            raise RuntimeError(
                "PerElementLLPR must be fitted via fit() before scoring."
            )

        idx = self._get_active_indices(atoms, atom_indices, exclude_fixed)
        full_scores = np.zeros(len(atoms), dtype=np.float64)
        cal = self.get_calibration(delta) if calibrated else None

        if len(idx) == 0:
            return full_scores, 0.0

        desc = self._extract_descriptors(atoms, mace_calc)[idx]
        numbers = atoms.get_atomic_numbers()[idx]
        raw_active = self._score_feature_array(desc, numbers)

        if cal is not None:
            cal_active = self._apply_atom_calibration(
                raw_active,
                numbers,
                q_atom=float(cal["q_atom"]),
                q_atom_by_z=cal["q_atom_by_z"],
            )
            full_scores[idx] = cal_active
            struct_score = self._scale_struct_score(
                float(np.max(cal_active)), float(cal["q_struct"])
            )
            return full_scores, struct_score

        full_scores[idx] = raw_active
        return full_scores, float(np.max(raw_active))

    def score_atoms_multi_delta(
        self,
        atoms: Atoms,
        mace_calc: MACECalculator | Any,
        deltas: Sequence[float] = (0.50, 0.10),
        atom_indices: slice | Sequence[int] | np.ndarray | None = None,
        exclude_fixed: bool = True,
    ) -> dict[float, tuple[np.ndarray, float] | None]:
        """Score a single ``Atoms`` configuration at multiple ``delta`` levels in one descriptor pass.

        Extracts active-atom descriptors and evaluates raw per-atom LLPR leverage
        once, then applies the split-conformal calibration multipliers for each
        requested ``delta``. Any ``delta`` not present in ``self.calibrations``
        yields ``None`` instead of raising ``KeyError``.

        Parameters
        ----------
        atoms : Atoms
            Atomic configuration to score.
        mace_calc : MACECalculator
            Frozen MACE calculator exposing ``get_descriptors``.
        deltas : Sequence of float, default=(0.50, 0.10)
            Miscoverage levels to evaluate.
        atom_indices : slice or Sequence of int or np.ndarray, optional
            Optional subset of active atom indices.
        exclude_fixed : bool, default=True
            If True, excludes fixed atoms from scoring (assigned ``0.0``).

        Returns
        -------
        dict of float to (tuple of (np.ndarray, float) or None)
            Mapping ``float(delta) -> (atom_scores, struct_score)`` for every
            calibrated delta, or ``None`` if that delta was not calibrated.

        Raises
        ------
        RuntimeError
            If called before ``fit()``.
        """
        if not self.cholesky_factors:
            raise RuntimeError(
                "PerElementLLPR must be fitted via fit() before scoring."
            )

        idx = self._get_active_indices(atoms, atom_indices, exclude_fixed)
        n_atoms = len(atoms)
        if len(idx) > 0:
            desc = self._extract_descriptors(atoms, mace_calc)[idx]
            numbers = atoms.get_atomic_numbers()[idx]
            raw_active = self._score_feature_array(desc, numbers)
        else:
            numbers = np.empty(0, dtype=int)
            raw_active = np.empty(0, dtype=np.float64)

        results: dict[float, tuple[np.ndarray, float] | None] = {}
        for delta in deltas:
            delta_f = float(delta)
            try:
                cal = self.get_calibration(delta_f)
            except KeyError:
                results[delta_f] = None
                continue

            full_scores = np.zeros(n_atoms, dtype=np.float64)
            if len(idx) > 0:
                cal_active = self._apply_atom_calibration(
                    raw_active,
                    numbers,
                    q_atom=float(cal["q_atom"]),
                    q_atom_by_z=cal["q_atom_by_z"],
                )
                full_scores[idx] = cal_active
                struct_score = self._scale_struct_score(
                    float(np.max(cal_active)), float(cal["q_struct"])
                )
            else:
                struct_score = 0.0
            results[delta_f] = (full_scores, struct_score)

        return results

    def score_configs(
        self,
        configs: str | Path | ConfigSet | Iterable[Atoms],
        mace_calc: MACECalculator | Any,
        atom_indices: slice | Sequence[int] | np.ndarray | None = None,
        exclude_fixed: bool = True,
        calibrated: bool = True,
        delta: float | None = None,
    ) -> tuple[list[np.ndarray], np.ndarray]:
        """Score a collection of ``Atoms`` configurations.

        Parameters
        ----------
        configs : str or Path or ConfigSet or Iterable of Atoms
            Configurations to score.
        mace_calc : MACECalculator
            Frozen MACE calculator exposing ``get_descriptors``.
        atom_indices : slice or Sequence of int or np.ndarray, optional
            Optional subset of active atom indices.
        exclude_fixed : bool, default=True
            If True, excludes fixed atoms from scoring.
        calibrated : bool, default=True
            If True, returns calibrated eV/A bounds at ``delta``.
        delta : float or None, optional
            Miscoverage level when ``calibrated=True``. Defaults to ``self.default_delta``.

        Returns
        -------
        all_atom_scores : list of np.ndarray
            Per-atom score array for each configuration.
        struct_scores : np.ndarray
            Worst active-atom score per configuration.
        """
        all_atom_scores: list[np.ndarray] = []
        struct_scores_list: list[float] = []
        for at in _iter_configs(configs):
            a_sc, s_sc = self.score_atoms(
                at,
                mace_calc,
                atom_indices=atom_indices,
                exclude_fixed=exclude_fixed,
                calibrated=calibrated,
                delta=delta,
            )
            all_atom_scores.append(a_sc)
            struct_scores_list.append(s_sc)
        return all_atom_scores, np.asarray(struct_scores_list, dtype=np.float64)

    @staticmethod
    def _conformal_quantile(ratios: np.ndarray, delta: float) -> float:
        """Compute finite-sample split-conformal quantile at miscoverage ``delta``."""
        n = len(ratios)
        if n == 0:
            return float("inf")
        rank = math.ceil((n + 1) * (1.0 - delta))
        if rank > n:
            return float("inf")
        if rank <= 0:
            return float(np.min(ratios))
        return float(np.partition(ratios, rank - 1)[rank - 1])

    def calibrate(
        self,
        val_configs: str | Path | ConfigSet | Iterable[Atoms],
        mace_calc: MACECalculator | Any,
        force_calc: Calculator | None = None,
        ref_forces_key: str = "DFT_forces",
        pred_forces_key: str | None = "MACE_forces",
        atom_indices: slice | Sequence[int] | np.ndarray | None = None,
        exclude_fixed: bool = True,
        deltas: Sequence[float] = DEFAULT_CALIBRATION_DELTAS,
        tune_lambdas: Sequence[float] | None = DEFAULT_LAMBDA_GRID,
    ) -> dict[str, Any]:
        """Tune ``lambda_reg`` and fit multi-level split-conformal bounds in one pass.

        Parameters
        ----------
        val_configs : str or Path or ConfigSet or Iterable of Atoms
            Held-out validation configurations (``dft_test``) containing ``ref_forces_key``.
        mace_calc : MACECalculator
            Frozen MACE calculator used for descriptor extraction (and force evaluation
            if ``pred_forces_key`` is absent/``None`` and ``force_calc`` is ``None``).
        force_calc : Calculator or None, optional
            Optional calculator (e.g., MACE + D3 ``SumCalculator``) used for force
            prediction when ``pred_forces_key`` is ``None`` or absent on ``val_configs``.
        ref_forces_key : str, default="DFT_forces"
            ``atoms.arrays`` key for reference DFT forces.
        pred_forces_key : str or None, default="MACE_forces"
            ``atoms.arrays`` key for pre-stored MLIP forces. Pass ``None`` to ignore
            any pre-stored forces and force fresh evaluation with ``force_calc`` / ``mace_calc``.
        atom_indices : slice or Sequence of int or np.ndarray, optional
            Optional subset of active atom indices.
        exclude_fixed : bool, default=True
            If True, excludes fixed atoms during calibration.
        deltas : Sequence of float, default=(0.50, 0.20, 0.10)
            Miscoverage levels to fit simultaneously in one pass.
        tune_lambdas : Sequence of float or None, default=(1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2)
            Grid of ``lambda_reg`` values to sweep by atom-count-weighted mean
            per-element Spearman rank correlation. Pass ``None`` to keep current ``lambda_reg``.

        Returns
        -------
        dict of str to Any
            Structured diagnostics containing ``best_lambda``, ``per_element``
            (MAE, p90, MaxErr, Spearman rho, per-delta ``q_atom``), ``spearman_by_z``,
            ``calibrations``, ``coverage``, and validation error/bound arrays.

        Raises
        ------
        RuntimeError
            If called before ``fit()``.
        ValueError
            If ``val_configs`` is empty, any ``delta`` is outside ``(0, 1)``, or
            ``val_configs`` contains elements absent from the fitted Gram matrices.
        KeyError
            If ``ref_forces_key`` is missing on a validation configuration.
        """
        if not self.gram_matrices:
            raise RuntimeError(
                "PerElementLLPR must be fitted via fit() before calibrating."
            )

        delta_list = [float(d) for d in deltas]
        if not delta_list or any(not (0.0 < d < 1.0) for d in delta_list):
            raise ValueError(
                f"deltas must be non-empty values strictly in (0, 1), got {deltas!r}."
            )

        eval_calc = force_calc if force_calc is not None else mace_calc

        cached_descs: list[np.ndarray] = []
        cached_nums: list[np.ndarray] = []
        cached_atom_errs: list[np.ndarray] = []
        struct_max_errs_list: list[float] = []

        for at in _iter_configs(val_configs):
            if ref_forces_key not in at.arrays:
                raise KeyError(
                    f"Reference forces key {ref_forces_key!r} not found in atoms.arrays."
                )
            idx = self._get_active_indices(at, atom_indices, exclude_fixed)
            if len(idx) == 0:
                continue

            f_ref = np.asarray(at.arrays[ref_forces_key][idx], dtype=np.float64)
            if pred_forces_key is not None and pred_forces_key in at.arrays:
                f_pred = np.asarray(at.arrays[pred_forces_key][idx], dtype=np.float64)
            else:
                at_copy = at.copy()
                at_copy.calc = eval_calc
                f_pred = np.asarray(at_copy.get_forces()[idx], dtype=np.float64)

            atom_err = np.linalg.norm(f_ref - f_pred, axis=1)
            cached_descs.append(self._extract_descriptors(at, mace_calc)[idx])
            cached_nums.append(at.get_atomic_numbers()[idx])
            cached_atom_errs.append(atom_err)
            struct_max_errs_list.append(float(np.max(atom_err)))

        if not cached_descs:
            raise ValueError("val_configs yielded no active atoms for calibration.")

        all_atom_errs = np.concatenate(cached_atom_errs)
        all_nums = np.concatenate(cached_nums)
        unique_z = np.unique(all_nums)
        unseen_z = sorted(int(z) for z in unique_z if int(z) not in self.gram_matrices)
        if unseen_z:
            fitted_z = sorted(int(z) for z in self.gram_matrices)
            raise ValueError(
                f"val_configs contains element(s) absent from fitted Gram matrices: "
                f"{unseen_z} (fitted elements: {fitted_z})."
            )
        struct_max_errs = np.asarray(struct_max_errs_list, dtype=np.float64)
        all_descs_t = torch.as_tensor(
            np.concatenate(cached_descs, axis=0),
            dtype=torch.float64,
            device=self.device,
        )
        config_splits = np.cumsum([len(n) for n in cached_nums[:-1]])

        # Tune shared lambda_reg by atom-count-weighted mean per-element Spearman rho
        best_lambda = self.lambda_reg
        best_rho = -np.inf
        best_raw_flat: np.ndarray | None = None
        lambda_grid = (
            list(tune_lambdas) if tune_lambdas is not None else [self.lambda_reg]
        )

        for lam in lambda_grid:
            self._factorize(lam)
            raw_flat = self._score_feature_tensor(
                all_descs_t, all_nums, self.cholesky_factors
            )
            rho_sum = 0.0
            w_sum = 0
            for z in unique_z:
                mask = all_nums == z
                n_z = int(np.sum(mask))
                if n_z < 3:
                    continue
                r_z = float(spearmanr(raw_flat[mask], all_atom_errs[mask]).statistic)
                if np.isfinite(r_z):
                    rho_sum += n_z * r_z
                    w_sum += n_z
            score_rho = (
                rho_sum / w_sum
                if w_sum > 0
                else float(spearmanr(raw_flat, all_atom_errs).statistic)
            )
            if np.isfinite(score_rho) and score_rho > best_rho:
                best_rho = score_rho
                best_lambda = float(lam)
                best_raw_flat = raw_flat

        # Finalize Cholesky factors at best_lambda and reuse cached raw scores when available
        self._factorize(best_lambda)
        raw_atom_flat = (
            best_raw_flat
            if best_raw_flat is not None
            else self._score_feature_tensor(
                all_descs_t, all_nums, self.cholesky_factors
            )
        )
        raw_per_config = (
            list(np.split(raw_atom_flat, config_splits))
            if len(cached_nums) > 1
            else [raw_atom_flat]
        )

        spearman_by_z: dict[int, float] = {}
        for z in unique_z:
            z_int = int(z)
            mask = all_nums == z
            if int(np.sum(mask)) >= 3:
                spearman_by_z[z_int] = float(
                    spearmanr(raw_atom_flat[mask], all_atom_errs[mask]).statistic
                )

        # Fit split-conformal multipliers at every requested delta in one pass
        global_ratios = all_atom_errs / (raw_atom_flat + self.eps)
        self.calibrations = {}
        cal_diagnostics: dict[float, dict[str, Any]] = {}
        coverage_summary: dict[float, dict[str, float]] = {}
        val_atom_bounds_by_delta: dict[float, np.ndarray] = {}
        val_struct_bounds_by_delta: dict[float, np.ndarray] = {}

        for delta in delta_list:
            q_atom = self._conformal_quantile(global_ratios, delta)
            q_atom_by_z: dict[int, float] = {}
            for z in unique_z:
                z_int = int(z)
                mask = all_nums == z
                z_ratios = all_atom_errs[mask] / (raw_atom_flat[mask] + self.eps)
                q_atom_by_z[z_int] = self._conformal_quantile(z_ratios, delta)

            # Apply element-specific calibration BEFORE max-pooling across active atoms
            cal_per_config = [
                self._apply_atom_calibration(r, n, q_atom, q_atom_by_z)
                for r, n in zip(raw_per_config, cached_nums, strict=False)
            ]
            val_atom_bounds = np.concatenate(cal_per_config)
            pre_struct_max = np.array(
                [float(np.max(c)) for c in cal_per_config], dtype=np.float64
            )

            struct_ratios = struct_max_errs / (pre_struct_max + self.eps)
            q_struct = self._conformal_quantile(struct_ratios, delta)
            val_struct_bounds = np.array(
                [self._scale_struct_score(float(m), q_struct) for m in pre_struct_max],
                dtype=np.float64,
            )

            atom_cov = float(np.mean(all_atom_errs <= val_atom_bounds))
            struct_cov = float(np.mean(struct_max_errs <= val_struct_bounds))

            self.calibrations[delta] = {
                "q_atom": float(q_atom),
                "q_atom_by_z": dict(q_atom_by_z),
                "q_struct": float(q_struct),
            }
            cal_diagnostics[delta] = {
                "q_atom": float(q_atom),
                "q_atom_by_z": dict(q_atom_by_z),
                "q_struct": float(q_struct),
                "spearman_atom": float(
                    spearmanr(val_atom_bounds, all_atom_errs).statistic
                ),
                "spearman_struct": float(
                    spearmanr(val_struct_bounds, struct_max_errs).statistic
                ),
                "atom_coverage": atom_cov,
                "struct_coverage": struct_cov,
            }
            coverage_summary[delta] = {"atom": atom_cov, "struct": struct_cov}
            val_atom_bounds_by_delta[delta] = val_atom_bounds
            val_struct_bounds_by_delta[delta] = val_struct_bounds

        if self.default_delta not in self.calibrations:
            self.default_delta = delta_list[0]

        per_element: dict[int, dict[str, Any]] = {}
        for z in sorted(int(val) for val in unique_z):
            mask = all_nums == z
            e_z = all_atom_errs[mask]
            per_element[z] = {
                "n_atoms": len(e_z),
                "mae": float(np.mean(e_z)),
                "p90": float(np.quantile(e_z, 0.90)),
                "max_err": float(np.max(e_z)),
                "spearman": spearman_by_z.get(z),
                "q_atom": {
                    delta: float(self.calibrations[delta]["q_atom_by_z"][z])
                    for delta in delta_list
                },
            }
        self.element_metrics = per_element

        logger.info(
            "Calibrated PerElementLLPR on %d configs | best_lambda=%.1e | deltas=%s | coverage=%s",
            len(cached_descs),
            best_lambda,
            delta_list,
            {
                d: (round(v["atom"], 3), round(v["struct"], 3))
                for d, v in coverage_summary.items()
            },
        )

        return {
            "best_lambda": best_lambda,
            "per_element": per_element,
            "spearman_by_z": spearman_by_z,
            "calibrations": cal_diagnostics,
            "coverage": coverage_summary,
            "q_atom": self.q_atom,
            "q_atom_by_z": self.q_atom_by_z,
            "q_struct": self.q_struct,
            "val_atom_errors": all_atom_errs,
            "val_struct_errors": struct_max_errs,
            "val_atom_bounds": val_atom_bounds_by_delta,
            "val_struct_bounds": val_struct_bounds_by_delta,
        }

    def save(self, path: str | Path) -> None:
        """Save UQ state as pure tensors and Python primitives (``weights_only=True`` safe).

        Parameters
        ----------
        path : str or Path
            Destination file path (e.g. ``"model_v0_llpr.pt"``).
        """
        pure_calibrations = {
            float(delta): {
                "q_atom": float(entry["q_atom"]),
                "q_atom_by_z": {
                    int(z): float(v) for z, v in entry["q_atom_by_z"].items()
                },
                "q_struct": float(entry["q_struct"]),
            }
            for delta, entry in self.calibrations.items()
        }
        pure_element_metrics = {
            int(z): {
                "n_atoms": int(stats["n_atoms"]),
                "mae": float(stats["mae"]),
                "p90": float(stats["p90"]),
                "max_err": float(stats["max_err"]),
                "spearman": (
                    None if stats.get("spearman") is None else float(stats["spearman"])
                ),
                "q_atom": {
                    float(d): float(q) for d, q in stats.get("q_atom", {}).items()
                },
            }
            for z, stats in self.element_metrics.items()
        }
        payload = {
            "lambda_reg": float(self.lambda_reg),
            "invariants_only": bool(self.invariants_only),
            "feature_dim": None if self.feature_dim is None else int(self.feature_dim),
            "default_delta": float(self.default_delta),
            "eps": float(self.eps),
            "atom_counts": {int(z): int(c) for z, c in self.atom_counts.items()},
            "calibrations": pure_calibrations,
            "element_metrics": pure_element_metrics,
            "gram_matrices": {
                int(z): g.detach().to(device="cpu", dtype=torch.float64)
                for z, g in self.gram_matrices.items()
            },
            "cholesky_factors": {
                int(z): chol.detach().to(device="cpu", dtype=torch.float64)
                for z, chol in self.cholesky_factors.items()
            },
        }
        torch.save(payload, str(path))

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> PerElementLLPR:
        """Load a serialised ``PerElementLLPR`` using ``torch.load(..., weights_only=True)``.

        Parameters
        ----------
        path : str or Path
            Path to the saved ``.pt`` artefact.
        device : str, default="cpu"
            Target PyTorch device for restored Gram matrices and Cholesky factors.

        Returns
        -------
        PerElementLLPR
            Restored instance ready for deterministic scoring.
        """
        payload = torch.load(str(path), map_location=device, weights_only=True)
        obj = cls(
            lambda_reg=float(payload["lambda_reg"]),
            invariants_only=bool(payload["invariants_only"]),
            device=device,
            default_delta=float(payload.get("default_delta", 0.20)),
            eps=float(payload.get("eps", 1e-12)),
        )
        obj.feature_dim = payload["feature_dim"]
        obj.atom_counts = {int(z): int(c) for z, c in payload["atom_counts"].items()}
        obj.calibrations = {
            float(delta): {
                "q_atom": float(entry["q_atom"]),
                "q_atom_by_z": {
                    int(z): float(v) for z, v in entry["q_atom_by_z"].items()
                },
                "q_struct": float(entry["q_struct"]),
            }
            for delta, entry in payload.get("calibrations", {}).items()
        }
        obj.element_metrics = {
            int(z): {
                "n_atoms": int(stats["n_atoms"]),
                "mae": float(stats["mae"]),
                "p90": float(stats["p90"]),
                "max_err": float(stats["max_err"]),
                "spearman": (
                    None if stats.get("spearman") is None else float(stats["spearman"])
                ),
                "q_atom": {
                    float(d): float(q) for d, q in stats.get("q_atom", {}).items()
                },
            }
            for z, stats in payload.get("element_metrics", {}).items()
        }
        obj.gram_matrices = {
            int(z): g.to(device=device, dtype=torch.float64)
            for z, g in payload["gram_matrices"].items()
        }
        obj.cholesky_factors = {
            int(z): chol.to(device=device, dtype=torch.float64)
            for z, chol in payload["cholesky_factors"].items()
        }
        return obj
