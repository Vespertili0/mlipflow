from __future__ import annotations

import copy
import logging
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import torch
from ase.calculators.calculator import Calculator, all_changes
from mace.calculators import MACECalculator
from quippy.potential import Potential
from torch_dftd.torch_dftd3_calculator import TorchDFTD3Calculator
from wfl.calculators.wfl_fileio_calculator import WFLFileIOCalculator
from wfl.generate.md.abort_base import AbortSimBase

from mlipflow.data.llpr import PerElementLLPR, uq_scope_signature
from mlipflow.utils._helpers import get_fixed_atom_mask

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ase import Atoms

logger = logging.getLogger(__name__)

DEFAULT_PRIMARY_DELTA = 0.50
DEFAULT_P90_DELTA = 0.10


def uq_key_to_delta_field(uq_key: str) -> str:
    """Map an ``atoms.info`` UQ key to the ``MACELLPRCalculator`` delta keyword that writes it.

    Parameters
    ----------
    uq_key : str
        Key such as ``"MACE_max_uq"`` or ``"MACE_max_uq_p90"``.

    Returns
    -------
    str
        ``"p90_delta"`` for ``*max_uq_p90`` keys, ``"primary_delta"`` for ``*max_uq`` keys.

    Raises
    ------
    ValueError
        If the key is not one the calculator writes.
    """
    if uq_key.endswith("max_uq_p90"):
        return "p90_delta"
    if uq_key.endswith("max_uq"):
        return "primary_delta"
    raise ValueError(
        f"Unsupported uq_key {uq_key!r}; expected a key ending in 'max_uq' or 'max_uq_p90'."
    )


# NOMAD compatible, see https://nomad-lab.eu/prod/rae/gui/uploads
_default_keep_files = ["*.out"]
_default_properties = ["energy", "forces"]  # , "stress"


# calculator classes for remote jobs
class GAPCalc(WFLFileIOCalculator, Potential):
    """Calculator class for GAP potentials that integrates with WFL workflows."""

    def __init__(
        self,
        keep_files: str = "default",
        rundir_prefix: str = "run_GAP_",
        workdir: str | None = None,
        scratchdir: str | None = None,
        **kwargs,
    ):
        """Initialise the ``GAPCalc``.

        Parameters
        ----------
        keep_files : str, default="default"
            Files to retain in each run directory.
        rundir_prefix : str, default="run_GAP_"
            Prefix for the temporary run directory.
        workdir : str or None, optional
            Working directory for execution.
        scratchdir : str or None, optional
            Scratch directory for temporary files.
        **kwargs : Any
            Additional arguments forwarded to ``WFLFileIOCalculator`` and ``Potential``.
        """

        # WFLFileIOCalculator is a mixin, will call remaining superclass constructors
        super().__init__(
            keep_files=keep_files,
            rundir_prefix=rundir_prefix,
            workdir=workdir,
            scratchdir=scratchdir,
            **kwargs,
        )

    def calculate(
        self,
        atoms: object = None,
        properties: list[str] = _default_properties,
        system_changes: list[str] = all_changes,
    ) -> None:
        """Perform the GAP calculation inside an isolated WFL run directory.

        Parameters
        ----------
        atoms : ase.Atoms or None, optional
            Atomic configuration to evaluate.
        properties : list of str, optional
            Properties to calculate (defaults to ``["energy", "forces"]``).
        system_changes : list of str, optional
            List of system changes since the previous evaluation.
        """
        # from WFLFileIOCalculator
        self.setup_rundir()

        try:
            super().calculate(
                atoms=atoms, properties=properties, system_changes=system_changes
            )
            if "FAILED_GAP" in atoms.info:
                del atoms.info["FAILED_GAP"]
        except Exception as exc:
            atoms.info["FAILED_GAP"] = True
            raise exc


class MACECalc(WFLFileIOCalculator, MACECalculator):
    """Calculator class for MACE potentials that integrates with WFL workflows."""

    def __init__(
        self,
        keep_files: str = "default",
        rundir_prefix: str = "run_MACE_",
        workdir: str | None = None,
        scratchdir: str | None = None,
        **kwargs,
    ):
        """Initialise the ``MACECalc``.

        Parameters
        ----------
        keep_files : str, default="default"
            Files to retain in each run directory.
        rundir_prefix : str, default="run_MACE_"
            Prefix for the temporary run directory.
        workdir : str or None, optional
            Working directory for execution.
        scratchdir : str or None, optional
            Scratch directory for temporary files.
        **kwargs : Any
            Additional arguments forwarded to ``WFLFileIOCalculator`` and ``MACECalculator``.
        """

        # WFLFileIOCalculator is a mixin, will call remaining superclass constructors
        super().__init__(
            keep_files=keep_files,
            rundir_prefix=rundir_prefix,
            workdir=workdir,
            scratchdir=scratchdir,
            **kwargs,
        )

    def calculate(
        self,
        atoms: object = None,
        properties: list[str] = _default_properties,
        system_changes: list[str] = all_changes,
    ) -> None:
        """Perform the MACE calculation inside an isolated WFL run directory.

        Parameters
        ----------
        atoms : ase.Atoms or None, optional
            Atomic configuration to evaluate.
        properties : list of str, optional
            Properties to calculate (defaults to ``["energy", "forces"]``).
        system_changes : list of str, optional
            List of system changes since the previous evaluation.
        """
        if atoms is not None:
            self.atoms = atoms.copy()

        # from WFLFileIOCalculator
        self.setup_rundir()

        try:
            super().calculate(
                atoms=atoms, properties=properties, system_changes=system_changes
            )
            calculation_succeeded = True
            if "FAILED_MACE" in atoms.info:
                del atoms.info["FAILED_MACE"]
        except Exception as exc:
            atoms.info["FAILED_MACE"] = True
            calculation_succeeded = False
            raise exc
        finally:
            # from WFLFileIOCalculator
            self.clean_rundir(_default_keep_files, calculation_succeeded)


class MACELLPRCalculator(Calculator):
    """Pickle-safe ASE calculator combining MACE, optional DFT-D3, and inline LLPR UQ.

    Initialised purely from serialisable parameters so ``pickle`` and ``wfl``'s
    ``construct_calculator_picklesafe`` work seamlessly across local and remote
    ``expyre`` workers. Live PyTorch calculators and ``PerElementLLPR`` state are
    constructed lazily on first use and dropped on serialisation.

    When ``compute_uq=True`` and ``uq_file`` is provided, computes calibrated
    per-atom and worst-atom force-error bounds in a single descriptor pass via
    [`PerElementLLPR.score_atoms_multi_delta`][mlipflow.data.llpr.PerElementLLPR.score_atoms_multi_delta]
    and attaches:

    - ``atoms.arrays[f"{prefix}atom_uq"]``: per-atom bound at ``primary_delta``
    - ``atoms.info[f"{prefix}max_uq"]``: worst-atom bound at ``primary_delta``
    - ``atoms.info[f"{prefix}max_uq_p90"]``: worst-atom bound at ``p90_delta`` (when calibrated)
    - ``atoms.info[f"{prefix}uq_delta"]``: ``float(primary_delta)`` provenance tag
    - ``atoms.info[f"{prefix}uq_model"]``: ``Path(uq_file).name`` provenance tag
    """

    implemented_properties: ClassVar[list[str]] = ["energy", "forces", "stress"]

    def __init__(
        self,
        model_paths: str | Path,
        uq_file: str | Path | None = None,
        dispersion: bool = True,
        dtype: str = "float32",
        device: str = "cpu",
        atom_indices: slice | Sequence[int] | np.ndarray | None = None,
        exclude_fixed: bool = True,
        prefix: str = "MACE_",
        d3_prefix: str | None = None,
        record_raw_mace: bool = True,
        primary_delta: float = DEFAULT_PRIMARY_DELTA,
        p90_delta: float | None = DEFAULT_P90_DELTA,
        compute_uq: bool = True,
        attach_d3_properties: bool = True,
        **kwargs: Any,
    ) -> None:
        """Initialise the pickle-safe ``MACELLPRCalculator``.

        Parameters
        ----------
        model_paths : str or Path
            Path to the MACE ``.model`` file.
        uq_file : str or Path or None, optional
            Path to the serialised ``PerElementLLPR`` ``.pt`` artefact.
        dispersion : bool, default=True
            If ``True``, adds BJ-damped ``TorchDFTD3Calculator`` energy/forces/stress.
        dtype : str, default="float32"
            Floating-point precision (``"float32"`` or ``"float64"``).
        device : str, default="cpu"
            PyTorch device for MACE, DFT-D3, and LLPR evaluation.
        atom_indices : slice or Sequence of int or np.ndarray, optional
            Optional subset of active atom indices for LLPR scoring.
        exclude_fixed : bool, default=True
            If ``True``, excludes ASE ``FixAtoms`` constrained atoms from LLPR scoring.
        prefix : str, default="MACE_"
            Prefix for dispersion-free MACE properties and ``atoms.arrays`` / ``atoms.info`` UQ keys.
        d3_prefix : str or None, optional
            Prefix for dispersion-corrected MACE+D3 properties. Defaults to
            ``f"{prefix.rstrip('_')}D3_"`` (i.e. ``"MACED3_"`` for ``prefix="MACE_"``).
        record_raw_mace : bool, default=True
            If ``True`` and ``dispersion=True``, attach both raw dispersion-free
            ``{prefix}*`` and dispersion-corrected ``{d3_prefix}*`` properties
            onto ``atoms`` in a single pass.
        primary_delta : float, default=0.50
            Miscoverage level for ``{prefix}atom_uq`` and ``{prefix}max_uq``.
        p90_delta : float or None, default=0.10
            Optional secondary miscoverage level for ``{prefix}max_uq_p90``.
        compute_uq : bool, default=True
            If ``True`` (and ``uq_file`` is provided), evaluate and attach inline LLPR UQ.
        attach_d3_properties : bool, default=True
            If ``True`` (default), attach ``{d3_prefix}*`` alongside ``{prefix}*`` onto
            ``atoms``. When ``False``, still computes and returns dispersion-corrected
            totals via ``self.results`` and attaches raw ``{prefix}*`` (when
            ``record_raw_mace=True``) plus UQ keys, while skipping ``{d3_prefix}*``
            attachment so ``wfl.calculators.generic.calculate(output_prefix=d3_prefix)``
            is the sole writer of ``{d3_prefix}*``.
        **kwargs : Any
            Additional keyword arguments forwarded to ``ase.calculators.calculator.Calculator``.
        """
        super().__init__(**kwargs)
        self.model_paths = str(model_paths)
        self.uq_file = None if uq_file is None else str(uq_file)
        self.dispersion = bool(dispersion)
        self.dtype = str(dtype)
        self.device = str(device)
        self.atom_indices = atom_indices
        self.exclude_fixed = bool(exclude_fixed)
        self.prefix = str(prefix)
        self.d3_prefix = (
            str(d3_prefix) if d3_prefix is not None else f"{self.prefix.rstrip('_')}D3_"
        )
        self.record_raw_mace = bool(record_raw_mace)
        self.primary_delta = float(primary_delta)
        self.p90_delta = None if p90_delta is None else float(p90_delta)
        self.compute_uq = bool(compute_uq)
        self.attach_d3_properties = bool(attach_d3_properties)

        self._mace_calc: MACECalculator | None = None
        self._dispersion_calc: TorchDFTD3Calculator | None = None
        self._llpr: PerElementLLPR | None = None
        self._cached_dual_payload: dict[str, dict[str, Any]] | None = None
        self._cached_uq_payload: dict[str, Any] | None = None
        self._warned_missing_primary = False

    @classmethod
    def resolve_output_prefix_from_kwargs(
        cls,
        default_prefix: str,
        *,
        dispersion: bool = True,
        record_raw_mace: bool = True,
        prefix: str = "MACE_",
        d3_prefix: str | None = None,
        **_ignored: Any,
    ) -> str:
        """Resolve effective ``wfl`` output prefix for a recipe without clobbering raw MACE.

        Parameters
        ----------
        default_prefix : str
            Caller-requested output prefix.
        dispersion : bool, default=True
            Whether DFT-D3 dispersion is enabled.
        record_raw_mace : bool, default=True
            Whether raw dispersion-free ``MACE_*`` properties are also recorded.
        prefix : str, default="MACE_"
            Prefix for raw MACE properties.
        d3_prefix : str or None, optional
            Prefix for dispersion-corrected properties.
        **_ignored : Any
            Additional recipe keyword arguments ignored during resolution.

        Returns
        -------
        str
            Effective prefix for ``wfl`` result serialisation.
        """
        if dispersion and record_raw_mace and default_prefix == prefix:
            return d3_prefix if d3_prefix is not None else f"{prefix.rstrip('_')}D3_"
        return default_prefix

    def resolve_output_prefix(self, default_prefix: str) -> str:
        """Resolve effective ``wfl`` output prefix for this live calculator instance.

        Parameters
        ----------
        default_prefix : str
            Caller-requested output prefix.

        Returns
        -------
        str
            Effective prefix for ``wfl`` result serialisation.
        """
        return self.resolve_output_prefix_from_kwargs(
            default_prefix,
            dispersion=self.dispersion,
            record_raw_mace=self.record_raw_mace,
            prefix=self.prefix,
            d3_prefix=self.d3_prefix,
        )

    @classmethod
    def adapt_kwargs_for_output_prefix(
        cls, output_prefix: str, **kwargs: Any
    ) -> dict[str, Any]:
        """Adapt recipe kwargs so ``wfl`` owns ``{d3_prefix}*`` without collisions.

        Parameters
        ----------
        output_prefix : str
            Effective ``wfl`` output prefix.
        **kwargs : Any
            Calculator recipe keyword arguments.

        Returns
        -------
        dict of str to Any
            Updated copy of ``kwargs``.
        """
        updated = dict(kwargs)
        dispersion = bool(updated.get("dispersion", True))
        prefix = str(updated.get("prefix", "MACE_"))
        d3_prefix = updated.get("d3_prefix")
        resolved_d3 = (
            str(d3_prefix) if d3_prefix is not None else f"{prefix.rstrip('_')}D3_"
        )
        if dispersion and output_prefix == resolved_d3:
            updated["attach_d3_properties"] = False
        return updated

    def with_output_prefix(self, output_prefix: str) -> MACELLPRCalculator:
        """Return a clone that skips attaching ``{d3_prefix}*`` when ``wfl`` owns it.

        Parameters
        ----------
        output_prefix : str
            Effective ``wfl`` output prefix.

        Returns
        -------
        MACELLPRCalculator
            Either ``self`` or a shallow clone with ``attach_d3_properties=False``.
        """
        if (
            self.dispersion
            and output_prefix == self.d3_prefix
            and self.attach_d3_properties
        ):
            clone = copy.copy(self)
            clone.attach_d3_properties = False
            clone.atoms = None
            clone.results = {}
            clone._cached_dual_payload = None
            clone._cached_uq_payload = None
            return clone
        return self

    def __getstate__(self) -> dict[str, Any]:
        """Drop live PyTorch/LLPR objects and cached results before pickling."""
        state = self.__dict__.copy()
        state["_mace_calc"] = None
        state["_dispersion_calc"] = None
        state["_llpr"] = None
        state["_cached_dual_payload"] = None
        state["_cached_uq_payload"] = None
        state["atoms"] = None
        state["results"] = {}
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore serialisable configuration with lazy handles uninitialised."""
        self.__dict__.update(state)
        self._mace_calc = None
        self._dispersion_calc = None
        self._llpr = None
        self._cached_dual_payload = None
        self._cached_uq_payload = None

    def _ensure_initialized(self) -> None:
        """Lazily construct internal MACE, optional D3, and LLPR objects."""
        if self._mace_calc is None:
            self._mace_calc = MACECalculator(
                model_paths=self.model_paths,
                device=self.device,
                default_dtype=self.dtype,
            )
        if self.dispersion and self._dispersion_calc is None:
            torch_dtype = torch.float32 if self.dtype == "float32" else torch.float64
            self._dispersion_calc = TorchDFTD3Calculator(
                damping="bj", old=False, device=self.device, dtype=torch_dtype
            )
        if self.compute_uq and self.uq_file is not None and self._llpr is None:
            self._llpr = PerElementLLPR.load(self.uq_file, device=self.device)

    def get_descriptors(
        self, atoms: Atoms | None = None, invariants_only: bool = True
    ) -> np.ndarray:
        """Expose underlying MACE per-atom descriptors without unwrapping.

        Parameters
        ----------
        atoms : ase.Atoms or None, optional
            Configuration to evaluate. Defaults to ``self.atoms``.
        invariants_only : bool, default=True
            Whether to return invariant descriptor features only.

        Returns
        -------
        np.ndarray
            Per-atom MACE descriptor array.
        """
        self._ensure_initialized()
        target = atoms if atoms is not None else self.atoms
        return self._mace_calc.get_descriptors(target, invariants_only=invariants_only)

    def _attach_cached_dual(
        self, target: Atoms, *, prop_name: str | None = None
    ) -> None:
        """Attach cached dual MACE/MACED3 properties or drop stale D3 keys when dispersion=False."""
        if not self.dispersion:
            target.info.pop(f"{self.d3_prefix}energy", None)
            target.info.pop(f"{self.d3_prefix}stress", None)
            target.arrays.pop(f"{self.d3_prefix}forces", None)
            return
        if not self.record_raw_mace or self._cached_dual_payload is None:
            return
        for key, val in self._cached_dual_payload.get("info", {}).items():
            if not self.attach_d3_properties and key.startswith(self.d3_prefix):
                continue
            target.info[key] = val.copy() if isinstance(val, np.ndarray) else val
        d3_forces_key = f"{self.d3_prefix}forces"
        for key, arr in self._cached_dual_payload.get("arrays", {}).items():
            if not self.attach_d3_properties and key.startswith(self.d3_prefix):
                continue
            # When called from get_property("energy"), skip re-inserting {d3_prefix}forces
            # so wfl's save_calc_results(prefix=d3_prefix) can call atoms.new_array cleanly.
            if prop_name is not None and prop_name != "forces" and key == d3_forces_key:
                continue
            target.arrays[key] = arr.copy()

    def _clear_owned_uq_fields(self, target: Atoms) -> None:
        """Remove UQ annotations owned by this calculator so moved structures keep no stale bounds."""
        for suffix in ("max_uq", "max_uq_p90", "uq_delta", "uq_model", "uq_scope"):
            target.info.pop(f"{self.prefix}{suffix}", None)
        target.arrays.pop(f"{self.prefix}atom_uq", None)

    def check_state(self, atoms: Atoms, tol: float = 1e-15) -> list[str]:
        """Extend ASE's state comparison with ``FixAtoms`` masks, which it ignores.

        A changed constraint set alters the atoms scored for UQ without moving
        them, so cached UQ must be invalidated.

        Parameters
        ----------
        atoms : ase.Atoms
            Configuration to compare against ``self.atoms``.
        tol : float, default=1e-15
            Numerical comparison tolerance passed to ``Calculator.check_state``.

        Returns
        -------
        list of str
            List of changed system attributes.
        """
        changes = list(super().check_state(atoms, tol=tol))
        if (
            self.compute_uq
            and self.exclude_fixed
            and self.atoms is not None
            and not np.array_equal(
                get_fixed_atom_mask(atoms), get_fixed_atom_mask(self.atoms)
            )
        ):
            changes.append("constraints")
        return changes

    def _attach_cached_uq(self, target: Atoms) -> None:
        """Attach cached UQ arrays and info metadata onto ``target`` without aliasing."""
        if self._cached_uq_payload is None:
            return
        atom_uq = self._cached_uq_payload.get("atom_uq")
        if atom_uq is not None:
            target.arrays[f"{self.prefix}atom_uq"] = atom_uq.copy()
        for key, val in self._cached_uq_payload.get("info", {}).items():
            target.info[key] = val

    def get_property(
        self, name: str, atoms: Atoms | None = None, allow_calculation: bool = True
    ) -> Any:
        """Return property and ensure cached dual/UQ annotations are attached on cache hits.

        Parameters
        ----------
        name : str
            Property name (e.g. ``"energy"``, ``"forces"``, ``"stress"``).
        atoms : ase.Atoms or None, optional
            Configuration to evaluate. Defaults to ``self.atoms``.
        allow_calculation : bool, default=True
            Whether to trigger ``calculate`` if the property is not cached.

        Returns
        -------
        Any
            Calculated or cached property value.
        """
        result = super().get_property(
            name, atoms=atoms, allow_calculation=allow_calculation
        )
        target = atoms if atoms is not None else self.atoms
        if target is not None:
            self._attach_cached_dual(target, prop_name=name)
            if self.compute_uq and self.uq_file is not None:
                self._attach_cached_uq(target)
        return result

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: Sequence[str] = _default_properties,
        system_changes: list[str] = all_changes,
    ) -> None:
        """Evaluate MACE (+ optional D3) and optional single-pass multi-delta LLPR UQ.

        Parameters
        ----------
        atoms : ase.Atoms or None, optional
            Atomic configuration to evaluate.
        properties : Sequence of str, optional
            Properties to calculate (defaults to ``["energy", "forces"]``).
        system_changes : list of str, optional
            List of system changes since the previous evaluation.
        """
        super().calculate(atoms, list(properties), system_changes)
        self._ensure_initialized()

        if system_changes:
            self.results = {}
            self._cached_dual_payload = {"info": {}, "arrays": {}}
            self._cached_uq_payload = None
            if atoms is not None:
                self._clear_owned_uq_fields(atoms)
        elif self._cached_dual_payload is None:
            self._cached_dual_payload = {"info": {}, "arrays": {}}

        if not system_changes and self._cached_uq_payload is not None:
            cached_scope = self._cached_uq_payload.get("info", {}).get(
                f"{self.prefix}uq_scope"
            )
            if cached_scope is not None and cached_scope != uq_scope_signature(
                self.atoms, self.atom_indices, self.exclude_fixed
            ):
                self._cached_uq_payload = None

        eval_props = list(properties)
        if "forces" in eval_props and "energy" not in eval_props:
            eval_props = ["energy", *eval_props]

        missing_props = (
            eval_props
            if system_changes
            else [p for p in eval_props if p not in self.results]
        )

        # Always pass a detached copy to internal sub-calculators so atoms.calc is untouched
        work_atoms = self.atoms.copy()

        if missing_props:
            raw_mace_results: dict[str, Any] = {}
            self._mace_calc.calculate(work_atoms, missing_props, all_changes)
            for prop in missing_props:
                if (
                    prop in self._mace_calc.results
                    and self._mace_calc.results[prop] is not None
                ):
                    val = self._mace_calc.results[prop]
                    copied = val.copy() if isinstance(val, np.ndarray) else val
                    raw_mace_results[prop] = copied
                    self.results[prop] = (
                        copied.copy() if isinstance(copied, np.ndarray) else copied
                    )

            if self._dispersion_calc is not None:
                self._dispersion_calc.calculate(work_atoms, missing_props, all_changes)
                for prop in missing_props:
                    if (
                        prop in self._dispersion_calc.results
                        and self._dispersion_calc.results[prop] is not None
                        and prop in self.results
                        and self.results[prop] is not None
                    ):
                        self.results[prop] = (
                            self.results[prop] + self._dispersion_calc.results[prop]
                        )

            if self.dispersion and self.record_raw_mace:
                for prop in missing_props:
                    if prop not in raw_mace_results or prop not in self.results:
                        continue
                    raw_val = raw_mace_results[prop]
                    tot_val = self.results[prop]
                    if prop == "energy":
                        self._cached_dual_payload["info"][f"{self.prefix}energy"] = (
                            float(raw_val)
                        )
                        if self.attach_d3_properties:
                            self._cached_dual_payload["info"][
                                f"{self.d3_prefix}energy"
                            ] = float(tot_val)
                    elif prop == "forces":
                        self._cached_dual_payload["arrays"][f"{self.prefix}forces"] = (
                            np.asarray(raw_val).copy()
                        )
                        if self.attach_d3_properties:
                            self._cached_dual_payload["arrays"][
                                f"{self.d3_prefix}forces"
                            ] = np.asarray(tot_val).copy()
                    elif prop == "stress":
                        self._cached_dual_payload["info"][f"{self.prefix}stress"] = (
                            np.asarray(raw_val).copy()
                        )
                        if self.attach_d3_properties:
                            self._cached_dual_payload["info"][
                                f"{self.d3_prefix}stress"
                            ] = np.asarray(tot_val).copy()

        if atoms is not None:
            self._attach_cached_dual(atoms)

        if self.compute_uq and self._llpr is not None and self.uq_file is not None:
            if self._cached_uq_payload is None:
                deltas_to_score = [self.primary_delta]
                if self.p90_delta is not None and not math.isclose(
                    self.p90_delta, self.primary_delta, rel_tol=0.0, abs_tol=1e-9
                ):
                    deltas_to_score.append(self.p90_delta)

                scored = self._llpr.score_atoms_multi_delta(
                    work_atoms,
                    self._mace_calc,
                    deltas=deltas_to_score,
                    atom_indices=self.atom_indices,
                    exclude_fixed=self.exclude_fixed,
                )

                primary_res = scored.get(self.primary_delta)
                p90_res = (
                    scored.get(self.p90_delta) if self.p90_delta is not None else None
                )

                info_payload: dict[str, Any] = {}
                atom_uq_arr: np.ndarray | None = None

                if primary_res is not None:
                    atom_uq_arr, max_uq = primary_res
                    self.results["atom_uq"] = atom_uq_arr
                    self.results["max_uq"] = float(max_uq)
                    info_payload[f"{self.prefix}max_uq"] = float(max_uq)
                    info_payload[f"{self.prefix}uq_delta"] = float(self.primary_delta)
                    info_payload[f"{self.prefix}uq_model"] = Path(self.uq_file).name
                    info_payload[f"{self.prefix}uq_scope"] = uq_scope_signature(
                        work_atoms, self.atom_indices, self.exclude_fixed
                    )
                elif not self._warned_missing_primary:
                    logger.warning(
                        "Primary calibration delta=%s not found in %s; skipping primary inline UQ.",
                        self.primary_delta,
                        self.uq_file,
                    )
                    self._warned_missing_primary = True

                if p90_res is not None:
                    _, max_uq_p90 = p90_res
                    self.results["max_uq_p90"] = float(max_uq_p90)
                    info_payload[f"{self.prefix}max_uq_p90"] = float(max_uq_p90)

                if atom_uq_arr is not None or info_payload:
                    self._cached_uq_payload = {
                        "atom_uq": atom_uq_arr,
                        "info": info_payload,
                    }

            if atoms is not None:
                self._attach_cached_uq(atoms)


###############################################################################################################


# abort criteria class for MD-simulations
class ForceCheck(AbortSimBase):
    """Abort criteria class for MD simulations based on force magnitude and optional LLPR UQ."""

    def __init__(
        self,
        threshold: float,
        n_failed_steps: int = 10,
        uq_threshold: float | None = None,
        uq_key: str = "MACE_max_uq_p90",
    ):
        """Initialise the ``ForceCheck`` abort criteria.

        Parameters
        ----------
        threshold : float
            Maximum allowed absolute force component (eV/A).
        n_failed_steps : int, default=10
            Number of consecutive failed steps required to trigger MD abort.
        uq_threshold : float or None, optional
            Optional maximum allowed calibrated worst-atom uncertainty bound (eV/A).
            When ``None``, preserves legacy raw-force-only abort behaviour.
        uq_key : str, default="MACE_max_uq_p90"
            ``atoms.info`` key read for uncertainty gating when ``uq_threshold`` is set.
        """
        super().__init__(n_failed_steps)
        if uq_threshold is not None:
            uq_key_to_delta_field(uq_key)
        self.threshold = threshold
        self.uq_threshold = uq_threshold
        self.uq_key = uq_key

    def atoms_ok(self, at: object) -> bool:
        """Check whether forces and optional LLPR uncertainty are within thresholds.

        Parameters
        ----------
        at : ase.Atoms
            Current MD configuration.

        Returns
        -------
        bool
            ``True`` if within force (and optional UQ) thresholds, ``False`` otherwise.
        """
        if not bool(self.threshold > np.max(np.abs(at.calc.get_forces()))):
            return False

        if self.uq_threshold is not None:
            uq_val = at.info.get(self.uq_key)
            if uq_val is None and at.calc is not None:
                results = getattr(at.calc, "results", None) or {}
                fallback_key = (
                    "max_uq" if self.uq_key.endswith("max_uq") else "max_uq_p90"
                )
                uq_val = results.get(fallback_key)
            if uq_val is None:
                logger.error(
                    "MD uncertainty bound %r is missing from atoms.info and calculator "
                    "results (available info keys: %s); rejecting configuration.",
                    self.uq_key,
                    sorted(k for k in at.info if "uq" in str(k)),
                )
                return False
            uq_float = float(uq_val)
            if not np.isfinite(uq_float) or uq_float > self.uq_threshold:
                return False

        return True


# trajectory selection function
def select_config(traj: list[object]) -> list[object]:
    """Select configurations from a trajectory.

    Parameters
    ----------
    traj : list of ase.Atoms
        Trajectory list of ``Atoms`` objects.

    Returns
    -------
    list of ase.Atoms
        Selected single-element slice from ``traj``.
    """
    if len(traj) < 10 or len(traj) == 500:
        return traj[-1:]

    else:
        return traj[-10:-9]
