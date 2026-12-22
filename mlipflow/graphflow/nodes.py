from __future__ import annotations

import copy
import logging
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypedDict

import numpy as np
import torch
from mace.calculators import MACECalculator
from typing_extensions import NotRequired
from wfl.configset import ConfigSet, OutputSpec
from wfl.map import map as wfl_map

from mlipflow.adapters.wflio import MACELLPRCalculator
from mlipflow.core.neb_pairing import create_neb_pairs
from mlipflow.core.single_point import (
    resolve_calculator_output_prefix,
    run_chunked_qe_sp,
    run_single_point,
)
from mlipflow.data import clean_up
from mlipflow.data.labeller import relabel_configs
from mlipflow.data.llpr import (
    DEFAULT_CALIBRATION_DELTAS,
    DEFAULT_LAMBDA_GRID,
    PerElementLLPR,
)
from mlipflow.data.processing import (
    check_maxforce_and_cleanarrays,
    clean_configset_data,
    update_configset_tag,
)
from mlipflow.data.selection import (
    evaluate_element_convergence,
    log_convergence_table,
    select_by_uncertainty,
    split_configset,
)
from mlipflow.data.selector import ConfigurationSelector
from mlipflow.strategies.structure_generators import (
    MDGen,
    NEBGen,
    OPTGen,
    StructureGenStrategy,
)
from mlipflow.utils._helpers import _as_path_list, count_configs, get_fixed_atom_mask
from mlipflow.utils.path_factory import resolve_step_path

if TYPE_CHECKING:
    from ase import Atoms

    from mlipflow.strategies.dft import QChemStrategy
    from mlipflow.strategies.mlip import MLIPStrategy

else:
    QChemStrategy = Any
    MLIPStrategy = Any

logger = logging.getLogger(__name__)
#####################################################


class EnsembleState(TypedDict):
    """State dictionary passed between LangGraph workflow nodes.

    Attributes
    ----------
    configs : list[str]
        List of active configuration file paths.
    outfile : list[str], optional
        Optional secondary output file paths (e.g. held-out ``dft_test`` split).
    iteration : int, optional
        Current active-learning iteration index.
    step_counter : int, optional
        Monotonically increasing step counter used for deterministic filenames.
    qchem_strategy : QChemStrategy, optional
        Quantum chemistry calculation strategy (e.g. ``QECalculator`` or ``EMTCalc``).
    mlip_strategy : MLIPStrategy, optional
        MLIP fitting and inference strategy (e.g. ``MACEModel`` or ``GAPModel``).
    structure_gen_strategy : StructureGenStrategy, optional
        Active structure generation strategy (``MDGen``, ``OPTGen``, or ``NEBGen``).
    calculation_kwargs : dict[str, Any], optional
        Nested parameter mapping for workflow stages:

        - ``"dft_scf"``: kwargs for DFT single-point calculations (``kpts``, ``ecut_eV``, etc.).
        - ``"dft_split"``: kwargs for unbiased train/test splitting in ``assess_n_select``
          (``split_mode``, ``test_fraction``, ``seed``, ``stratify_key``).
        - ``"thermal_perturb"``: kwargs for active-atom rattle before ``OPTGen``
          (``sigma``, ``seed``, ``constraints``, ``atom_indices``).
        - ``"mlip_sp"`` / ``"mlip_gen"``: kwargs for MLIP single-point and generation calls
          (``dispersion``, ``compute_uq``, ``dtype``, ``device``, etc.).
        - ``"initial_sampling"``: kwargs for iteration-0 basin MD and path-sampling MD
          (``basin_constraints``, ``basin__mlip_gen``, ``basin__structure_gen_params``,
          ``neb_config``, ``neb__mlip_gen``, ``neb__structure_gen_params``).
        - ``"fps_selection"``: kwargs for iteration-0 two-stage FPS selection
          (``descriptor_key``, ``descriptor_string``, ``info_field``, ``n_optimal``, ``n_max``).
        - ``"llpr_calibration"``: kwargs for post-fit ``PerElementLLPR`` calibration
          (``dispersion``, ``dtype``, ``device``, ``atom_indices``, ``exclude_fixed``,
          ``invariants_only``, ``lambda_reg``, ``deltas``, ``default_delta``,
          ``tune_lambdas``, ``ref_forces_key``).
        - ``"uncertainty_selection"``: kwargs for Sequential Batch LLPR selection
          (``force_tol_eVA``, ``min_select_count``, ``max_select_count``,
          ``atom_indices``, ``exclude_fixed``, ``delta``, ``device``, ``dtype``,
          ``element_error_target``, ``element_error_metric``, ``use_inline_uq``).
        - ``"convergence"``: kwargs for element-wise convergence stopping gate
          (``max_element_mae``, ``max_element_p90``, ``max_element_max_err``,
          ``require_zero_candidates``).
        - ``"neb_analysis"``: kwargs for NEB trajectory analysis
          (``prefixes``, ``n_frames``, ``dpi``, ``fmt``, ``show_uq``, ``force_tol_eVA``).
    original_configs : list[str], optional
        Input configuration paths retained before NEB generation for merging.
    pre_collapsed_configs : list[str], optional
        Configuration paths captured prior to ReMATCH basin collapse.
    unknown_configs : list[str], optional
        Paths to configurations labelled ``"unknown"`` bypass-routed into merging.
    last_training_configs : list[str], optional
        Training configuration paths used for the latest MLIP fit and LLPR calibration.
    last_test_configs : list[str], optional
        Held-out test configuration paths used for the latest LLPR calibration.
    model_file : str, optional
        Path to the most recently trained MLIP model file.
    uq_file : str, optional
        Path to the calibrated ``PerElementLLPR`` ``.pt`` artefact.
    element_metrics : dict[int, dict[str, Any]], optional
        Per-element force-error diagnostics keyed by atomic number ``Z``.
    selected_count : int, optional
        Number of candidate structures selected in the latest iteration.
    converged : bool, optional
        Whether the element-wise convergence gate passed.
    convergence_report : dict[str, Any], optional
        Structured report returned by ``evaluate_element_convergence``.
    """

    configs: list[str]
    outfile: NotRequired[list[str]]
    iteration: NotRequired[int]
    step_counter: NotRequired[int]
    qchem_strategy: NotRequired[QChemStrategy]
    mlip_strategy: NotRequired[MLIPStrategy]
    structure_gen_strategy: NotRequired[StructureGenStrategy]
    calculation_kwargs: NotRequired[dict[str, Any]]
    original_configs: NotRequired[list[str]]
    pre_collapsed_configs: NotRequired[list[str]]
    unknown_configs: NotRequired[list[str]]
    last_training_configs: NotRequired[list[str]]
    last_test_configs: NotRequired[list[str]]
    model_file: NotRequired[str]
    uq_file: NotRequired[str]
    element_metrics: NotRequired[dict[int, dict[str, Any]]]
    selected_count: NotRequired[int]
    converged: NotRequired[bool]
    convergence_report: NotRequired[dict[str, Any]]


@dataclass
class WorkflowError(Exception):
    """Base exception raised for workflow-level failures.

    Attributes
    ----------
    message : str
        Human-readable error description.
    state : EnsembleState or None, optional
        Workflow state snapshot at the point of failure.
    """

    message: str
    state: EnsembleState | None = None


def _apply_static_constraints(at: Atoms, constraints: list[Any]) -> Atoms:
    """Apply a list of ASE constraints to an ``Atoms`` object.

    Parameters
    ----------
    at : ase.Atoms
        The atoms object to modify.
    constraints : list of Any
        ASE constraint objects (e.g. ``FixAtoms``, ``FixBondLength``).

    Returns
    -------
    ase.Atoms
        Modified ``Atoms`` object.
    """
    if constraints:
        # We replace existing constraints to match the behavior of the original script
        at.constraints = constraints
    return at


def _log_config_counts(configs: Any, msg: str = "") -> None:
    """Log the number of configurations in a ConfigSet or path sequence."""
    if isinstance(configs, ConfigSet):
        if configs.items is None:
            n_configs = 0
        elif getattr(configs, "_file_loc", "") == "" and (
            isinstance(configs.items, str | Path)
            or (
                isinstance(configs.items, list)
                and all(isinstance(it, str | Path) for it in configs.items)
            )
        ):
            n_configs = count_configs(configs.items)
        else:
            n_configs = len(list(configs))
    else:
        n_configs = count_configs(configs)
    logger.debug(f"...{n_configs} configurations {msg}")


def merge_configs(state: EnsembleState) -> EnsembleState:
    """Merge original (or pre-collapsed), generated, and bypass-routed unknown configs.

    Parameters
    ----------
    state : EnsembleState
        Current workflow state.

    Returns
    -------
    EnsembleState
        Updated state pointing ``"configs"`` to the merged XYZ file.

    Raises
    ------
    ValueError
        If neither ``"original_configs"`` nor ``"pre_collapsed_configs"`` is set.
    """
    logger.info("Merging original and generated configurations")

    if not state.get("original_configs") and not state.get("pre_collapsed_configs"):
        logger.error("No original or pre-collapsed configurations provided in state")
        raise ValueError(
            "No original or pre-collapsed configurations provided in state"
        )

    step_counter = state.get("step_counter", 1)
    current_iter = state.get("iteration", 0)

    outfile_path = resolve_step_path(
        step_suffix="merged", iteration=current_iter, step_counter=step_counter
    )

    if Path(outfile_path).exists() and Path(outfile_path).stat().st_size > 0:
        logger.info("Valid merged configs output detected on disk. Skipping execution.")
        return {**state, "configs": [outfile_path], "step_counter": step_counter + 1}

    if state.get("pre_collapsed_configs"):
        logger.info("Merging pre-collapsed configs with generated configs")
        merged = ConfigSet(state["pre_collapsed_configs"]) + ConfigSet(state["configs"])
    else:
        merged = ConfigSet(state["original_configs"]) + ConfigSet(state["configs"])

    unknown_files = [
        path
        for path in (state.get("unknown_configs") or [])
        if Path(path).exists()
        and Path(path).stat().st_size > 0
        and count_configs(path) > 0
    ]
    if unknown_files:
        logger.info(
            "Merging unknown configurations from %d file(s)", len(unknown_files)
        )
        merged = merged + ConfigSet(unknown_files)

    _log_config_counts(merged, msg="after merging")
    OutputSpec(outfile_path).write(merged)

    return {**state, "configs": [outfile_path], "step_counter": step_counter + 1}


def switch_to_neb_generation(state: EnsembleState) -> EnsembleState:
    """Switch the active structure generation strategy from OPT to ``NEBGen``.

    Parameters
    ----------
    state : EnsembleState
        Current workflow state.

    Returns
    -------
    EnsembleState
        Updated state with ``structure_gen_strategy=NEBGen(...)``.
    """
    logger.info("Switching from OPT to NEB generation")

    calc_kwargs = dict(state.get("calculation_kwargs", {}))
    calc_kwargs["mlip_gen"] = calc_kwargs.get("neb__mlip_gen", {})
    neb_params = calc_kwargs.get("neb__structure_gen_params", {})
    new_strategy = NEBGen(params=neb_params)

    return {
        **state,
        "structure_gen_strategy": new_strategy,
        "calculation_kwargs": calc_kwargs,
    }


def switch_to_pathmd_generation(state: EnsembleState) -> EnsembleState:
    """Switch the active structure generation strategy back to ``MDGen`` for path sampling.

    Parameters
    ----------
    state : EnsembleState
        Current workflow state.

    Returns
    -------
    EnsembleState
        Updated state with ``structure_gen_strategy=MDGen(...)``.
    """
    logger.info("Switching state strategy from OPT back to MD for path-sampling")

    calc_kwargs = dict(state.get("calculation_kwargs", {}))
    calc_kwargs["mlip_gen"] = calc_kwargs.get("neb__mlip_gen", {})
    sampling_kwargs = calc_kwargs.get("initial_sampling", {})
    sel_kwargs = calc_kwargs.get("uncertainty_selection", {})
    neb_md_params = sampling_kwargs.get("neb__structure_gen_params", {})
    uncertainty_thrs = calc_kwargs.get("fps_selection", {}).get("uncertainty_thrs", 12)

    uq_threshold = sampling_kwargs.get(
        "uq_threshold", sel_kwargs.get("uq_threshold", calc_kwargs.get("uq_threshold"))
    )
    uq_key = sampling_kwargs.get(
        "uq_key", sel_kwargs.get("uq_key", calc_kwargs.get("uq_key", "MACE_max_uq_p90"))
    )

    new_strategy = MDGen(
        uncertainty_thrs=uncertainty_thrs,
        n_failed_steps=10,
        params=neb_md_params,
        uq_threshold=uq_threshold,
        uq_key=uq_key,
    )

    return {
        **state,
        "structure_gen_strategy": new_strategy,
        "calculation_kwargs": calc_kwargs,
    }


def switch_to_opt_generation(state: EnsembleState) -> EnsembleState:
    """Switch the active structure generation strategy from ``MDGen`` to ``OPTGen``.

    Parameters
    ----------
    state : EnsembleState
        Current workflow state.

    Returns
    -------
    EnsembleState
        Updated state with ``structure_gen_strategy=OPTGen(...)``.
    """
    logger.info("Switching state strategy from MD to OPT geometry optimization")

    calc_kwargs = dict(state.get("calculation_kwargs", {}))
    calc_kwargs["mlip_gen"] = calc_kwargs.get("opt__mlip_gen", {})
    opt_params = calc_kwargs.get(
        "opt__structure_gen_params", {"fmax": 0.005, "steps": 250}
    )
    traj_subselect = calc_kwargs.get("opt__traj_subselect", "last")
    new_strategy = OPTGen(traj_subselect=traj_subselect, params=opt_params)

    return {
        **state,
        "structure_gen_strategy": new_strategy,
        "calculation_kwargs": calc_kwargs,
    }


def run_dft_sp(state: EnsembleState) -> EnsembleState:
    """Run DFT single-point calculations on configurations.

    Parameters
    ----------
    state : EnsembleState
        Current workflow state.

    Returns
    -------
    EnsembleState
        Updated workflow state.

    Raises
    ------
    ValueError
        If configs list is empty.
    """
    logger.info("Running DFT single-point calculations")

    if not state.get("configs"):
        logger.error("No configurations provided in state")
        raise ValueError("No configurations provided in state")

    configs = state["configs"]
    current_iter = state.get("iteration", 0)
    step_counter = state.get("step_counter", 1)

    if len(configs) == 1:
        outfile = [
            resolve_step_path(
                step_suffix="dft_sp", iteration=current_iter, step_counter=step_counter
            )
        ]
    else:
        outfile = [
            resolve_step_path(
                step_suffix=f"dft_sp_{i}",
                iteration=current_iter,
                step_counter=step_counter,
            )
            for i in range(len(configs))
        ]

    # Idempotency guard: skip execution if outputs already exist
    if all(
        Path(out_f).exists() and Path(out_f).stat().st_size > 0 for out_f in outfile
    ):
        logger.info("Valid DFT-SP outputs detected on disk. Skipping execution.")
        return {
            **state,
            "configs": outfile,
            "outfile": None,
            "step_counter": step_counter + 1,
        }

    dft_kwargs = state.get("calculation_kwargs", {}).get("dft_scf", {})

    try:
        run_single_point(
            in_file=configs,
            out_file=outfile,
            output_prefix=state["qchem_strategy"].qe_prefix,
            calculator=state["qchem_strategy"].get_calculator(
                job_name="QE_", **dft_kwargs
            ),
            remote_info=state["qchem_strategy"].remote_info,
        )
        logger.debug("DFT calculations completed successfully")
    except Exception as e:
        logger.error(f"DFT calculation failed: {e!s}")
        raise RuntimeError(f"DFT calculation failed: {e!s}") from e
    finally:
        logger.debug("Cleaning up DFT calculation files")
        clean_up()
        existing_outfiles = [f for f in outfile if Path(f).exists()]
        if existing_outfiles:
            _log_config_counts(ConfigSet(existing_outfiles), msg="after DFT-SP")

    return {
        **state,
        "configs": outfile,
        "outfile": None,
        "step_counter": step_counter + 1,
    }


def run_dft_sp_chunked(state: EnsembleState) -> EnsembleState:
    """Run chunked DFT single-point calculations on configurations.

    Parameters
    ----------
    state : EnsembleState
        Current workflow state.

    Returns
    -------
    EnsembleState
        Updated workflow state.

    Raises
    ------
    ValueError
        If configs list is empty.
    """
    logger.info("Running chunked DFT single-point calculations")

    if not state.get("configs"):
        logger.error("No configurations provided in state")
        raise ValueError("No configurations provided in state")

    configs = state["configs"]
    current_iter = state.get("iteration", 0)
    step_counter = state.get("step_counter", 1)

    if len(configs) == 1:
        outfile = [
            resolve_step_path(
                step_suffix="dft_sp", iteration=current_iter, step_counter=step_counter
            )
        ]
    else:
        outfile = [
            resolve_step_path(
                step_suffix=f"dft_sp_{i}",
                iteration=current_iter,
                step_counter=step_counter,
            )
            for i in range(len(configs))
        ]

    # Idempotency guard: skip execution if outputs already exist
    if all(
        Path(out_f).exists() and Path(out_f).stat().st_size > 0 for out_f in outfile
    ):
        logger.info(
            "Valid chunked DFT-SP outputs detected on disk. Skipping execution."
        )
        return {
            **state,
            "configs": outfile,
            "outfile": None,
            "step_counter": step_counter + 1,
        }

    # Get DFT kwargs from state or use defaults
    dft_kwargs = state.get("calculation_kwargs", {}).get("dft_scf", {})

    try:
        run_chunked_qe_sp(
            in_file=configs,
            out_file=outfile,
            qchem_strategy=state["qchem_strategy"],
            kpts=dft_kwargs.get("kpts", (3, 3, 1)),
            dipole=dft_kwargs.get("dipole", False),
            dftd3=dft_kwargs.get("dftd3", False),
            ecut_eV=dft_kwargs.get("ecut_eV", 450),
            chunk_size=dft_kwargs.get("chunk_size", 50),
            keep_info_keys=dft_kwargs.get(
                "keep_info_keys", ["DFT_energy", "slab", "species"]
            ),
            num_inputs_per_queued_job=dft_kwargs.get("num_inputs_per_queued_job", 1),
        )
        logger.debug("DFT calculations completed successfully")
    except Exception as e:
        logger.error(f"DFT calculation failed: {e!s}")
        raise RuntimeError(f"DFT calculation failed: {e!s}") from e
    finally:
        existing_outfiles = [f for f in outfile if Path(f).exists()]
        if existing_outfiles:
            _log_config_counts(ConfigSet(existing_outfiles), msg="after chunked DFT-SP")

    return {
        **state,
        "configs": outfile,
        "outfile": None,
        "step_counter": step_counter + 1,
    }


def run_mlip_sp(state: EnsembleState) -> EnsembleState:
    """Run MLIP single-point calculations on configurations.

    Parameters
    ----------
    state : EnsembleState
        Current workflow state.

    Returns
    -------
    EnsembleState
        Updated workflow state.

    Raises
    ------
    KeyError
        If ``mlip_strategy`` is missing from state.
    ValueError
        If configs list is empty.
    """
    logger.info("Running MLIP-SP calculations")

    if not state.get("configs"):
        logger.error("No configurations provided in state")
        raise ValueError("No configurations provided in state")

    if "mlip_strategy" not in state:
        logger.error("mlip_strategy not found in state")
        raise KeyError("mlip_strategy not found in state")

    mlip = state["mlip_strategy"]
    configs = state["configs"]
    current_iter = state.get("iteration", 0)
    step_counter = state.get("step_counter", 1)

    if len(configs) == 1:
        outfile = [
            resolve_step_path(
                step_suffix="mace_sp", iteration=current_iter, step_counter=step_counter
            )
        ]
    else:
        outfile = [
            resolve_step_path(
                step_suffix=f"mace_sp_{i}",
                iteration=current_iter,
                step_counter=step_counter,
            )
            for i in range(len(configs))
        ]

    # Idempotency guard: skip execution if outputs already exist
    if all(
        Path(out_f).exists() and Path(out_f).stat().st_size > 0 for out_f in outfile
    ):
        logger.info("Valid MLIP-SP outputs detected on disk. Skipping execution.")
        return {
            **state,
            "configs": outfile,
            "outfile": None,
            "step_counter": step_counter + 1,
        }

    # Get MLIP kwargs from state
    mlip_kwargs = state.get("calculation_kwargs", {}).get("mlip_sp", {}).copy()
    dispersion = mlip_kwargs.pop("dispersion", True)
    num_inputs = mlip_kwargs.pop("num_inputs_per_queued_job", 300)
    max_time = mlip_kwargs.pop("max_time", "01:30:00")

    if hasattr(mlip, "uq_file"):
        sel_kwargs = state.get("calculation_kwargs", {}).get(
            "uncertainty_selection", {}
        )
        for key in ("atom_indices", "exclude_fixed"):
            if key not in mlip_kwargs and key in sel_kwargs:
                mlip_kwargs[key] = sel_kwargs[key]
        if (
            "device" not in mlip_kwargs
            and "device" in sel_kwargs
            and getattr(mlip, "run_mode", "remote") == "local"
        ):
            mlip_kwargs["device"] = sel_kwargs["device"]
        if "primary_delta" not in mlip_kwargs and "delta" in sel_kwargs:
            mlip_kwargs["primary_delta"] = sel_kwargs["delta"]
        if "uq_file" not in mlip_kwargs:
            resolved_uq = _resolve_uq_file(state)
            if resolved_uq:
                mlip_kwargs["uq_file"] = resolved_uq

    n_in = count_configs(configs)
    n_out: int | None = None
    try:
        calc_recipe = mlip.get_calculator(
            job_name="mSP_",
            dispersion=dispersion,
            num_inputs_per_queued_job=num_inputs,
            max_time=max_time,
            **mlip_kwargs,
        )
        run_single_point(
            in_file=configs,
            out_file=outfile,
            output_prefix=mlip.mlip_prefix,
            calculator=calc_recipe,
            remote_info=mlip.remote_info,
        )
        # If dispersion=False ran via raw MACECalculator (not MACELLPRCalculator),
        # strip any stale MACED3_* keys so downstream ranking never reads old D3 values.
        d3_prefix = getattr(mlip, "d3_prefix", None)
        is_llpr_calc = (
            isinstance(calc_recipe, tuple)
            and len(calc_recipe) >= 1
            and calc_recipe[0] is MACELLPRCalculator
        )
        if not dispersion and d3_prefix and not is_llpr_calc:
            for xyz in outfile:
                if Path(xyz).exists() and Path(xyz).stat().st_size > 0:
                    update_configset_tag(
                        in_config=xyz,
                        out_file=xyz,
                        tag_dict={},
                        tag_type="info",
                        drop_keys=[f"{d3_prefix}energy", f"{d3_prefix}stress"],
                    )
                    update_configset_tag(
                        in_config=xyz,
                        out_file=xyz,
                        tag_dict={},
                        tag_type="array",
                        drop_keys=[f"{d3_prefix}forces"],
                    )
        n_out = sum(
            count_configs(xyz)
            for xyz in outfile
            if Path(xyz).exists() and Path(xyz).stat().st_size > 0
        )
        if n_in > 0 and n_out == 0:
            raise RuntimeError(
                f"MLIP single-point produced 0 of {n_in} configurations; "
                "all remote/local jobs failed."
            )
        if n_out < n_in:
            logger.warning(
                "MLIP single-point returned %d of %d configurations "
                "(%d dropped by failed jobs).",
                n_out,
                n_in,
                n_in - n_out,
            )
        logger.debug("MLIP calculations completed successfully")
    except Exception as e:
        logger.exception("MLIP calculation failed: %s", e)
        raise RuntimeError(f"MLIP calculation failed: {e!s}") from e
    finally:
        logger.debug("Cleaning up MLIP calculation files")
        clean_up()
        if n_out is not None:
            logger.debug("...%d configurations after MLIP-SP", n_out)
        else:
            existing_outfiles = [f for f in outfile if Path(f).exists()]
            if existing_outfiles:
                _log_config_counts(existing_outfiles, msg="after MLIP-SP")

    return {
        **state,
        "configs": outfile,
        "outfile": None,
        "step_counter": step_counter + 1,
    }


def assess_n_select(state: EnsembleState) -> EnsembleState:
    """Split DFT-labelled configurations into unbiased training and held-out test sets.

    Parameters
    ----------
    state : EnsembleState
        Current workflow state containing ``"configs"`` and optional
        ``calculation_kwargs["dft_split"]``.

    Returns
    -------
    EnsembleState
        Updated state with ``"configs"`` pointing to the train split and
        ``"outfile"`` pointing to the held-out test split.
    """
    main_suffix = "train"
    side_suffix = "test"

    configs = state["configs"]
    step_counter = state.get("step_counter", 1)
    current_iter = state.get("iteration", 0)

    train_file = resolve_step_path(
        step_suffix="dft_train", iteration=current_iter, step_counter=step_counter
    )
    test_file = resolve_step_path(
        step_suffix="dft_test", iteration=current_iter, step_counter=step_counter
    )

    out_files = {main_suffix: train_file, side_suffix: test_file}

    # Idempotency guard: skip execution if outputs already exist
    if (
        Path(train_file).exists()
        and Path(train_file).stat().st_size > 0
        and Path(test_file).exists()
        and Path(test_file).stat().st_size > 0
    ):
        logger.info("Valid DFT split outputs detected on disk. Skipping execution.")
        return {
            **state,
            "configs": [train_file],
            "outfile": [test_file],
            "step_counter": step_counter + 1,
        }

    split_kwargs = state.get("calculation_kwargs", {}).get("dft_split", {})
    split_configset(
        in_file=configs,
        out_file=out_files,
        main_suffix=main_suffix,
        side_suffix=side_suffix,
        split_mode=split_kwargs.get("split_mode", "stratified_random"),
        test_fraction=split_kwargs.get("test_fraction", 0.2),
        seed=split_kwargs.get("seed", 42),
        stratify_key=split_kwargs.get("stratify_key", "species"),
        clean_data=split_kwargs.get("clean_data", True),
        max_force=split_kwargs.get("max_force", 12.0),
        mlip_prefix=state["mlip_strategy"].mlip_prefix,
        calc=split_kwargs.get("calc", "opt"),
    )

    test_out: list[str]
    if Path(test_file).exists() and Path(test_file).stat().st_size == 0:
        logger.warning(
            "DFT test split %s is empty; omitting from outfile so existing held-out data is reused.",
            test_file,
        )
        test_out = []
    else:
        test_out = [test_file]

    return {
        **state,
        "configs": [train_file],
        "outfile": test_out,
        "step_counter": step_counter + 1,
    }


def _resolve_uq_file(state: EnsembleState) -> str | None:
    """Resolve the LLPR UQ artefact path from calculation_kwargs, state, or mlip_strategy."""
    sel_kwargs = state.get("calculation_kwargs", {}).get("uncertainty_selection", {})
    mlip_strategy = state.get("mlip_strategy")
    return (
        sel_kwargs.get("uq_file")
        or state.get("uq_file")
        or getattr(mlip_strategy, "uq_file", None)
    )


def validate_llpr_artefact(state: EnsembleState) -> EnsembleState:
    """Validate that a non-empty calibrated LLPR ``.pt`` artefact exists before sampling.

    Parameters
    ----------
    state : EnsembleState
        Current workflow state.

    Returns
    -------
    EnsembleState
        Updated state with ``"uq_file"`` set to the resolved artefact path.

    Raises
    ------
    FileNotFoundError
        If the resolved ``uq_file`` is missing or empty.
    """
    uq_file = _resolve_uq_file(state)
    uq_path = Path(uq_file) if uq_file is not None else None
    if uq_path is None or not uq_path.exists() or uq_path.stat().st_size == 0:
        resolved_abs = str(uq_path.resolve()) if uq_path is not None else None
        raise FileNotFoundError(
            f"Calibrated LLPR artefact not found or empty: {uq_file!r} "
            f"(resolved: {resolved_abs!r}, cwd: {str(Path.cwd())!r}). "
            "Run post-fit LLPR calibration first, or pass 'uq_file' via "
            "MACEModel(..., uq_file=...), state['uq_file'], or "
            "calculation_kwargs['uncertainty_selection']['uq_file']."
        )
    return {**state, "uq_file": str(uq_file)}


def run_mace_fit(state: EnsembleState) -> EnsembleState:
    """Fit a new MACE model via ``state["mlip_strategy"].fit_new_model``.

    Parameters
    ----------
    state : EnsembleState
        Current workflow state containing training ``"configs"`` and test ``"outfile"``
        (or ``"last_test_configs"``).

    Returns
    -------
    EnsembleState
        Updated state recording ``last_training_configs``, ``last_test_configs``,
        and ``model_file`` (when a non-empty model file exists on disk).
    """
    configs = state["configs"]
    test_configs = state.get("outfile") or state.get("last_test_configs")

    state["mlip_strategy"].fit_new_model(
        in_file=configs, test_configs=test_configs, seed=123, restart=False
    )
    step_counter = state.get("step_counter", 1)
    train_paths = _as_path_list(configs) or _as_path_list(
        state.get("last_training_configs")
    )
    test_paths = _as_path_list(test_configs) or _as_path_list(
        state.get("last_test_configs")
    )
    result = {
        **state,
        "outfile": None,
        "last_training_configs": train_paths,
        "last_test_configs": test_paths,
        "step_counter": step_counter + 1,
    }
    model_file = getattr(state["mlip_strategy"], "model_file", None)
    if (
        model_file is not None
        and Path(model_file).exists()
        and Path(model_file).stat().st_size > 0
    ):
        result["model_file"] = model_file
    else:
        result.pop("model_file", None)
    return result


def run_post_fit_calibration(state: EnsembleState) -> EnsembleState:
    """Fit and calibrate ``PerElementLLPR`` on the newly trained MACE model.

    Evaluates fresh forces of the newly fitted model ``v_k`` (optionally wrapped
    with ``TorchDFTD3Calculator`` via ``MACELLPRCalculator`` when ``dispersion=True``)
    on accumulated ``test_configs`` (ignoring any stale ``MACE_forces`` arrays),
    persists ``{model_name}_v{iter}_llpr.pt``, logs per-element ``MAE`` / ``p90`` /
    ``MaxErr`` / ``Spearman``, and populates ``uq_file`` and ``element_metrics``
    in ``EnsembleState``.

    Skips gracefully without raising if ``run_mace_fit`` did not produce a valid
    ``model_file`` (preserving ``route_mlip_training`` retry behaviour), and fails
    fast with ``ValueError`` if ``model_file`` exists but training or held-out
    test paths are missing.

    Parameters
    ----------
    state : EnsembleState
        Current workflow state after model fitting.

    Returns
    -------
    EnsembleState
        Updated state with ``uq_file``, ``element_metrics``, and incremented
        ``step_counter`` (or unchanged state if ``model_file`` is missing).

    Raises
    ------
    ValueError
        If ``model_file`` exists but training or held-out test configs are missing.
    """
    model_file = state.get("model_file") or getattr(
        state.get("mlip_strategy"), "model_file", None
    )
    if (
        not model_file
        or not Path(model_file).exists()
        or Path(model_file).stat().st_size == 0
    ):
        logger.warning(
            "Valid model_file not found after training (%r); skipping post-fit LLPR calibration.",
            model_file,
        )
        return {**state}

    train_configs = _as_path_list(
        state.get("last_training_configs") or state.get("configs")
    )
    test_configs = _as_path_list(state.get("last_test_configs") or state.get("outfile"))
    if not train_configs:
        raise ValueError(
            "No training configurations available for post-fit LLPR calibration."
        )
    if not test_configs:
        raise ValueError(
            "No held-out test configurations available for post-fit LLPR calibration."
        )

    calc_kwargs = state.get("calculation_kwargs", {})
    cal_kwargs = calc_kwargs.get("llpr_calibration", {})
    sel_kwargs = calc_kwargs.get("uncertainty_selection", {})
    mlip_sp_kwargs = calc_kwargs.get("mlip_sp", {})
    dft_kwargs = calc_kwargs.get("dft_scf", {})

    dispersion = cal_kwargs.get("dispersion", dft_kwargs.get("dftd3", False))
    dtype = cal_kwargs.get("dtype", mlip_sp_kwargs.get("dtype", "float32"))
    device = (
        cal_kwargs.get("device")
        or sel_kwargs.get("device")
        or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    atom_indices = cal_kwargs.get("atom_indices", sel_kwargs.get("atom_indices", None))
    exclude_fixed = cal_kwargs.get(
        "exclude_fixed", sel_kwargs.get("exclude_fixed", True)
    )
    invariants_only = cal_kwargs.get("invariants_only", True)
    lambda_reg = cal_kwargs.get("lambda_reg", 1e-4)
    deltas = cal_kwargs.get("deltas", DEFAULT_CALIBRATION_DELTAS)
    default_delta = cal_kwargs.get("default_delta", 0.20)
    tune_lambdas = cal_kwargs.get("tune_lambdas", DEFAULT_LAMBDA_GRID)

    qchem = state.get("qchem_strategy")
    qchem_prefix = getattr(qchem, "qe_prefix", "DFT_")
    if not isinstance(qchem_prefix, str):
        qchem_prefix = "DFT_"
    ref_forces_key = cal_kwargs.get("ref_forces_key", f"{qchem_prefix}forces")

    resolved_model = str(Path(model_file).resolve())
    mace_calc: Any
    force_calc: Any
    if dispersion:
        # Load the MACE model once via MACELLPRCalculator (exposes get_descriptors + MACE+D3 forces)
        mace_calc = MACELLPRCalculator(
            model_paths=resolved_model,
            uq_file=None,
            dispersion=True,
            dtype=dtype,
            device=device,
            compute_uq=False,
            record_raw_mace=False,
        )
        force_calc = mace_calc
    else:
        mace_calc = MACECalculator(
            model_paths=resolved_model, device=device, default_dtype=dtype
        )
        force_calc = mace_calc

    llpr = PerElementLLPR(
        lambda_reg=lambda_reg,
        invariants_only=invariants_only,
        device=device,
        default_delta=default_delta,
    )
    llpr.fit(
        train_configs=ConfigSet(train_configs),
        mace_calc=mace_calc,
        atom_indices=atom_indices,
        exclude_fixed=exclude_fixed,
    )
    cal_diag = llpr.calibrate(
        val_configs=ConfigSet(test_configs),
        mace_calc=mace_calc,
        force_calc=force_calc,
        ref_forces_key=ref_forces_key,
        pred_forces_key=None,
        atom_indices=atom_indices,
        exclude_fixed=exclude_fixed,
        deltas=deltas,
        tune_lambdas=tune_lambdas,
    )

    mlip_strategy = state.get("mlip_strategy")
    strategy_uq = getattr(mlip_strategy, "uq_file", None)
    # Save to the same destination that downstream nodes resolve, so an explicit
    # override is refreshed after every fit instead of serving a stale calibration.
    # (the previous iteration's state['uq_file'] is deliberately ignored: it would
    # point at the older model version).
    uq_file = (
        sel_kwargs.get("uq_file")
        or strategy_uq
        or str(Path(model_file).with_name(f"{Path(model_file).stem}_llpr.pt"))
    )
    if strategy_uq is not None and str(strategy_uq) != str(uq_file):
        logger.warning(
            "LLPR calibration override %s differs from mlip_strategy.uq_file %s; "
            "saving the new calibration to the override and keeping the strategy "
            "path in sync.",
            uq_file,
            strategy_uq,
        )
    Path(uq_file).parent.mkdir(parents=True, exist_ok=True)
    llpr.save(uq_file)
    if mlip_strategy is not None and hasattr(mlip_strategy, "uq_file"):
        mlip_strategy.uq_file = str(uq_file)

    element_metrics = cal_diag["per_element"]
    logger.info("Post-fit LLPR calibration saved to %s", uq_file)
    for z, stats in sorted(element_metrics.items()):
        spearman_val = stats.get("spearman")
        spearman_str = (
            "n/a"
            if spearman_val is None or not np.isfinite(spearman_val)
            else f"{spearman_val:.3f}"
        )
        logger.info(
            "  Z=%3d | N=%6d | MAE=%.4f eV/A | p90=%.4f eV/A | MaxErr=%.4f eV/A | Spearman=%s",
            z,
            stats["n_atoms"],
            stats["mae"],
            stats["p90"],
            stats["max_err"],
            spearman_str,
        )

    step_counter = state.get("step_counter", 1)
    return {
        **state,
        "uq_file": str(uq_file),
        "element_metrics": element_metrics,
        "step_counter": step_counter + 1,
    }


def _hydrate_element_metrics(state: EnsembleState) -> dict | None:
    """Return per-element metrics from state, else from the saved LLPR artefact.

    Zero-selection iterations (and resumed runs that skip selection through its
    on-disk idempotency guard) reach convergence checking without
    ``state["element_metrics"]``; the calibrated artefact still carries them.

    Parameters
    ----------
    state : EnsembleState
        Current workflow state.

    Returns
    -------
    dict or None
        Element metrics keyed by atomic number, or ``None`` if unavailable.
    """
    metrics = state.get("element_metrics")
    if metrics:
        return metrics
    uq_file = _resolve_uq_file(state)
    if uq_file is None:
        return None
    uq_path = Path(uq_file)
    if not uq_path.exists() or uq_path.stat().st_size == 0:
        return None
    loaded = PerElementLLPR.load(str(uq_path), device="cpu").element_metrics
    if loaded:
        logger.info("Hydrated element_metrics from LLPR artefact %s.", uq_path)
        return loaded
    return None


def run_convergence_check(
    state: EnsembleState, *, require_model_file: bool = True
) -> EnsembleState:
    """Evaluate per-element test force accuracy against convergence stopping criteria.

    Reads ``state["element_metrics"]``, ``state["selected_count"]``, and
    ``calculation_kwargs["convergence"]``, logs a formatted per-element
    convergence table, and writes ``converged`` and ``convergence_report`` into
    ``EnsembleState``.

    When ``require_model_file=True`` (default inside ``execute_mlip_training_block``),
    skips gracefully without raising if ``model_file`` was not produced on disk,
    preserving ``route_mlip_training`` retry behaviour.

    Parameters
    ----------
    state : EnsembleState
        Current workflow state.
    require_model_file : bool, default=True
        If True, skip evaluation when ``state["model_file"]`` is missing or empty.

    Returns
    -------
    EnsembleState
        Updated state containing ``converged`` and ``convergence_report``
        (or unchanged state if skipped due to missing ``model_file``).
    """
    if require_model_file:
        model_file = state.get("model_file")
        if (
            not model_file
            or not Path(model_file).exists()
            or Path(model_file).stat().st_size == 0
        ):
            logger.warning(
                "Valid model_file not found (%r); skipping convergence check.",
                model_file,
            )
            return {**state}

    conv_kwargs = state.get("calculation_kwargs", {}).get("convergence", {})
    element_metrics = _hydrate_element_metrics(state)
    converged, report = evaluate_element_convergence(
        element_metrics=element_metrics,
        max_element_mae=conv_kwargs.get("max_element_mae"),
        max_element_p90=conv_kwargs.get("max_element_p90"),
        max_element_max_err=conv_kwargs.get("max_element_max_err"),
        require_zero_candidates=conv_kwargs.get("require_zero_candidates", False),
        selected_count=state.get("selected_count"),
    )
    log_convergence_table(report, iteration=state.get("iteration"))

    result = {**state, "converged": converged, "convergence_report": report}
    if element_metrics and not state.get("element_metrics"):
        result["element_metrics"] = element_metrics
    return result


def _run_structure_generation_logic(
    state: EnsembleState,
    configs: Any,
    step_suffix: str | None = None,
    mlip_gen_kwargs_override: dict | None = None,
    structure_gen_params_override: dict | None = None,
) -> EnsembleState:
    """
    Internal helper to run structure generation logic on specific configs.
    configs can be list[str], ConfigSet, or list[Atoms].
    """
    logger.info("...Running structure generation logic")

    if "mlip_strategy" not in state:
        logger.error("mlip_strategy not found in state")
        raise KeyError("mlip_strategy not found in state")

    if "structure_gen_strategy" not in state:
        logger.error("structure_gen_strategy not found in state")
        raise KeyError("structure_gen_strategy not found in state")

    # Get MLIP kwargs for structure generation
    # Allow override for specific steps (e.g. basin vs neb)
    mlip_kwargs = dict(state.get("calculation_kwargs", {}).get("mlip_gen", {}))
    if mlip_gen_kwargs_override:
        mlip_kwargs = {**mlip_kwargs, **mlip_gen_kwargs_override}

    # Determine the property prefix based on the strategy type
    prefix_map = {"md": "md", "opt": "optimize", "neb": "neb"}

    mlip = state["mlip_strategy"]
    structure_generator = state["structure_gen_strategy"]

    if hasattr(mlip, "uq_file"):
        if "compute_uq" not in mlip_kwargs:
            mlip_kwargs["compute_uq"] = not isinstance(
                structure_generator, OPTGen | NEBGen
            )
        if mlip_kwargs.get("compute_uq", False):
            sel_kwargs = state.get("calculation_kwargs", {}).get(
                "uncertainty_selection", {}
            )
            for key in ("atom_indices", "exclude_fixed"):
                if key not in mlip_kwargs and key in sel_kwargs:
                    mlip_kwargs[key] = sel_kwargs[key]
            if (
                "device" not in mlip_kwargs
                and "device" in sel_kwargs
                and getattr(mlip, "run_mode", "remote") == "local"
            ):
                mlip_kwargs["device"] = sel_kwargs["device"]
            if "primary_delta" not in mlip_kwargs and "delta" in sel_kwargs:
                mlip_kwargs["primary_delta"] = sel_kwargs["delta"]
            if "uq_file" not in mlip_kwargs:
                resolved_uq = _resolve_uq_file(state)
                if resolved_uq:
                    mlip_kwargs["uq_file"] = resolved_uq

    # Set default structure generation parameters
    sg_params = structure_generator.params.copy()
    if structure_gen_params_override:
        sg_params = {**structure_generator.params, **structure_gen_params_override}
        structure_generator.params = sg_params

    calc_type = getattr(structure_generator, "calc_prefix", "opt")
    op_name = prefix_map.get(calc_type, "optimize")

    energy_key = f"last_op__{op_name}_energy"
    force_key = f"last_op__{op_name}_forces"

    current_iter = state.get("iteration", 0)
    step_counter = state.get("step_counter", 1)

    if step_suffix is None:
        step_suffix = f"structure_{calc_type}"

    outfile_path = resolve_step_path(
        step_suffix=step_suffix, iteration=current_iter, step_counter=step_counter
    )
    outfile = [outfile_path]

    # Idempotency guard: skip execution if outputs already exist
    if all(
        Path(out_f).exists() and Path(out_f).stat().st_size > 0 for out_f in outfile
    ):
        logger.info(
            "Valid structure generation outputs detected on disk. Skipping execution."
        )
        return {
            **state,
            "configs": outfile,
            "outfile": None,
            "step_counter": step_counter + 1,
        }

    # Handle case where input is list of Atoms (e.g. from NEB generation) but outfile is list of files.
    # We merge all outputs to the first file in the list.
    output_arg = outfile
    is_atoms_input = isinstance(configs, list) and (
        len(configs) == 0 or not isinstance(configs[0], str)
    )

    if is_atoms_input and isinstance(outfile, list) and len(outfile) > 0:
        output_arg = outfile[0]
        outfile = [output_arg]

    # Clean up any previous .mace.xyz files if we are overwriting, to avoid appending to old runs?
    # WFL/ASE append by default sometimes.
    # But here we probably want fresh files for this step.
    # We rely on wfl/ase write modes.

    try:
        logger.info(
            f"Generating new structures using {structure_generator.__class__.__name__}"
        )
        logger.debug(f"MLIP run settings: {mlip_kwargs}")
        logger.debug(f"StructureGen parameters: {sg_params}")

        calc_recipe = mlip.get_calculator(job_name="mSG_", **mlip_kwargs)
        structure_generator.generate_new_structures(
            in_file=configs,
            out_file=output_arg,
            calculator=calc_recipe,
            remote_info=mlip.remote_info,
        )
        target_prefix = resolve_calculator_output_prefix(calc_recipe, mlip.mlip_prefix)
        d3_prefix = getattr(mlip, "d3_prefix", None)
        drop_stale_d3 = bool(d3_prefix and target_prefix == mlip.mlip_prefix)
        tag_dict = {
            "info": {energy_key: f"{target_prefix}energy"},
            "array": {force_key: f"{target_prefix}forces"},
        }
        drop_dict = (
            {
                "info": [f"{d3_prefix}energy", f"{d3_prefix}stress"],
                "array": [f"{d3_prefix}forces"],
            }
            if drop_stale_d3
            else {"info": None, "array": None}
        )
        for tag_type, tags in tag_dict.items():
            for xyz in outfile:
                update_configset_tag(
                    in_config=xyz,
                    out_file=xyz,
                    tag_dict=tags,
                    tag_type=tag_type,
                    drop_keys=drop_dict[tag_type],
                )
    except Exception as e:
        logger.error(f"Structure generation failed: {e!s}")
        raise RuntimeError(f"Structure generation failed: {e!s}") from e
    finally:
        logger.debug("Cleaning up structure generation files")
        clean_up()
        existing_outfiles = [f for f in outfile if Path(f).exists()]
        if existing_outfiles:
            _log_config_counts(
                ConfigSet(existing_outfiles), msg="after structure generation"
            )

    return {
        **state,
        "configs": outfile,
        "outfile": None,
        "step_counter": step_counter + 1,
    }


def _resolve_active_rattle_indices(
    atoms: Atoms, atom_indices: slice | list[int] | np.ndarray | None = None
) -> np.ndarray:
    """Return unconstrained atom indices eligible for coordinate rattle."""
    n_atoms = len(atoms)
    if atom_indices is not None:
        if isinstance(atom_indices, slice):
            idx = np.arange(*atom_indices.indices(n_atoms), dtype=int)
        else:
            idx = np.asarray(atom_indices, dtype=int)
    else:
        idx = np.arange(n_atoms, dtype=int)

    if atoms.constraints:
        fixed_mask = get_fixed_atom_mask(atoms)
        return idx[~fixed_mask[idx]]

    return idx


def run_rattle_perturbation(state: EnsembleState) -> EnsembleState:
    """Apply Gaussian coordinate rattle to active atoms prior to relaxation.

    Respects ASE ``FixAtoms`` constraints already attached to each frame, and
    falls back to ``calculation_kwargs["thermal_perturb"]["constraints"]`` or
    ``calculation_kwargs["initial_sampling"]["basin_constraints"]`` when frames
    carry no constraints.

    Parameters
    ----------
    state : EnsembleState
        Current workflow state. Must contain non-empty ``"configs"``.

    Returns
    -------
    EnsembleState
        Updated workflow state pointing ``"configs"`` to the rattled XYZ file.

    Raises
    ------
    ValueError
        If ``state["configs"]`` is missing/empty or ``sigma < 0``.
    """
    logger.info("Running active-atom rattle perturbation...")

    if not state.get("configs"):
        logger.error("No configurations provided in state")
        raise ValueError("No configurations provided in state")

    calc_kwargs = state.get("calculation_kwargs", {})
    perturb_kwargs = calc_kwargs.get("thermal_perturb", {})

    sigma = float(perturb_kwargs.get("sigma", 0.15))
    if sigma < 0.0:
        raise ValueError(f"sigma must be non-negative, got {sigma!r}.")

    seed = perturb_kwargs.get("seed", 42)
    atom_indices = perturb_kwargs.get("atom_indices")
    fallback_constraints = perturb_kwargs.get("constraints")
    if not fallback_constraints:
        fallback_constraints = calc_kwargs.get("initial_sampling", {}).get(
            "basin_constraints"
        )

    step_counter = state.get("step_counter", 1)
    current_iter = state.get("iteration", 0)
    out_file = resolve_step_path(
        step_suffix="rattle_perturb", iteration=current_iter, step_counter=step_counter
    )

    if Path(out_file).exists() and Path(out_file).stat().st_size > 0:
        logger.info(
            "Valid rattle perturbation output detected on disk. Skipping execution."
        )
        return {**state, "configs": [out_file], "step_counter": step_counter + 1}

    effective_seed = None if seed is None else int(seed) + int(current_iter)
    rng = np.random.default_rng(effective_seed)

    perturbed_atoms: list[Atoms] = []
    for at in ConfigSet(state["configs"]):
        at_copy = at.copy()
        if not at_copy.constraints and fallback_constraints:
            at_copy.set_constraint(copy.deepcopy(fallback_constraints))

        active_idx = _resolve_active_rattle_indices(at_copy, atom_indices=atom_indices)
        if sigma > 0.0 and len(active_idx) > 0:
            positions = at_copy.get_positions()
            positions[active_idx] += rng.normal(0.0, sigma, size=(len(active_idx), 3))
            at_copy.set_positions(positions)

        perturbed_atoms.append(at_copy)

    OutputSpec(out_file).write(ConfigSet(perturbed_atoms))
    logger.info(
        "Rattled %d configurations (sigma=%.3f A, seed=%s) -> %s",
        len(perturbed_atoms),
        sigma,
        effective_seed,
        out_file,
    )

    return {**state, "configs": [out_file], "step_counter": step_counter + 1}


def run_mlip_structure_generation(state: EnsembleState) -> EnsembleState:
    """Generate new structures via MLIP MD, optimisation, or NEB.

    Parameters
    ----------
    state : EnsembleState
        Current workflow state containing ``"configs"``, ``"mlip_strategy"``,
        and ``"structure_gen_strategy"``.

    Returns
    -------
    EnsembleState
        Updated state pointing ``"configs"`` to the generated XYZ file.

    Raises
    ------
    ValueError
        If ``state["configs"]`` is missing or empty.
    """
    if not state.get("configs"):
        raise ValueError("No configurations provided in state")

    # Just pass the files directly
    return _run_structure_generation_logic(state, state["configs"])


def run_apply_basin_constraints(state: EnsembleState) -> EnsembleState:
    """Apply basin constraints in-memory and run structure generation immediately.

    Avoids writing intermediate files that could lose ASE constraint metadata.

    Parameters
    ----------
    state : EnsembleState
        Current workflow state containing ``"configs"`` and optional
        ``calculation_kwargs["initial_sampling"]["basin_constraints"]``.

    Returns
    -------
    EnsembleState
        Updated state pointing ``"configs"`` to the basin MD output file.

    Raises
    ------
    ValueError
        If ``state["configs"]`` is missing or empty.
    """
    logger.info("Running Basin-MD with applied constraints")

    if not state.get("configs"):
        logger.error("No configurations provided in state")
        raise ValueError("No configurations provided in state")

    sampling_kwargs = state.get("calculation_kwargs", {}).get("initial_sampling", {})
    basin_constraints = sampling_kwargs.get("basin_constraints", [])

    logger.info(
        f"Applying {len(basin_constraints)} basin constraints and running generation"
    )

    map_func = partial(_apply_static_constraints, constraints=basin_constraints)

    # Create constrained input iterable
    # We use ConfigSet to read, apply map_func to get iterator of constrained atoms
    constrained_inputs = wfl_map(
        inputs=ConfigSet(state["configs"]),
        outputs=OutputSpec(),  # No output file, returns iterable/ConfigSet-like
        map_func=map_func,
    )

    # Check for override kwargs
    basin_mlip_gen = sampling_kwargs.get("basin__mlip_gen", None)
    basin_structure_gen_params = sampling_kwargs.get(
        "basin__structure_gen_params", None
    )

    # Pass directly to generation logic
    return _run_structure_generation_logic(
        state=state,
        configs=constrained_inputs,
        step_suffix="basin_md",
        mlip_gen_kwargs_override=basin_mlip_gen,
        structure_gen_params_override=basin_structure_gen_params,
    )


def run_generate_neb_pairs(state: EnsembleState) -> EnsembleState:
    """Generate NEB reaction pairs and immediately run structure generation on them.

    Parameters
    ----------
    state : EnsembleState
        Current workflow state containing ``"configs"``, ``"structure_gen_strategy"``
        (``MDGen`` or ``NEBGen``), and ``neb_config`` with ``"rxn_constraints_dict"``.

    Returns
    -------
    EnsembleState
        Updated state with ``"configs"`` set to the generated structures and
        ``"original_configs"`` preserved for downstream merging.

    Raises
    ------
    ValueError
        If ``state["configs"]`` is empty or ``neb_config`` lacks ``"rxn_constraints_dict"``.
    """
    logger.info("Generating NEB pairs for structure generation")
    neb_structure_gen_params = None
    neb_mlip_gen = None

    if not state.get("configs"):
        logger.error("No configurations provided in state")
        raise ValueError("No configurations provided in state")

    # Check for override kwargs
    if isinstance(state["structure_gen_strategy"], MDGen):
        logger.info(
            "Structure generation strategy is MD on NEB pairs - initial sampling"
        )
        sampling_kwargs = state.get("calculation_kwargs", {}).get(
            "initial_sampling", {}
        )
        neb_config = sampling_kwargs.get("neb_config", {})
        neb_mlip_gen = sampling_kwargs.get("neb__mlip_gen", None)
        neb_structure_gen_params = sampling_kwargs.get(
            "neb__structure_gen_params", None
        )

    elif isinstance(state["structure_gen_strategy"], NEBGen):
        logger.info("Structure generation strategy is NEB")
        neb_config = state.get("calculation_kwargs", {}).get("neb_config", {})

    if not neb_config or "rxn_constraints_dict" not in neb_config:
        logger.error(
            "neb_config with 'rxn_constraints_dict' is required for NEB pair generation."
        )
        raise ValueError(
            "neb_config with 'rxn_constraints_dict' is required for NEB pair generation."
        )

    # Capture the input configs (from Basin MD) to merge later
    original_configs = state["configs"]

    all_prepared_configs = []

    for config_file in state["configs"]:
        # Clean data first
        current_iter = state.get("iteration", 0)
        cleaned_file = resolve_step_path(config_file, "cleaned", current_iter)
        clean_configset_data(
            ConfigSet(config_file), OutputSpec(cleaned_file, overwrite=True)
        )

        results = create_neb_pairs(xyz_file=cleaned_file, **neb_config)

        # Flatten results (list of lists of Atoms/ConfigSets)
        for res in results:
            all_prepared_configs.extend(list(ConfigSet(res)))

        # cleanup clean file
        if Path(cleaned_file).exists():
            Path(cleaned_file).unlink()

    # Pass flattened list of prepared atoms to generation logic
    gen_result = _run_structure_generation_logic(
        state=state,
        configs=all_prepared_configs,
        step_suffix="neb_md"
        if isinstance(state["structure_gen_strategy"], MDGen)
        else "neb_opt",
        mlip_gen_kwargs_override=neb_mlip_gen,
        structure_gen_params_override=neb_structure_gen_params,
    )

    # Update state: configs now contains ALL generated structures (Basin + NEB) so MLIP SP runs on everything
    return {**gen_result, "original_configs": original_configs}


def run_config_fps_selection(state: EnsembleState) -> EnsembleState:
    """Run two-stage SOAP descriptor calculation and CUR/histogram/FPS selection.

    Parameters
    ----------
    state : EnsembleState
        Current workflow state containing ``"configs"`` and
        ``calculation_kwargs["fps_selection"]`` with ``"descriptor_string"``.

    Returns
    -------
    EnsembleState
        Updated state pointing ``"configs"`` to the final selected XYZ file.

    Raises
    ------
    ValueError
        If ``state["configs"]`` is empty or ``"descriptor_string"`` is missing.
    """
    logger.info("Running configuration FPS selection...")

    if not state.get("configs"):
        logger.error("No configurations provided in state")
        raise ValueError("No configurations provided in state")

    selection_kwargs = state.get("calculation_kwargs", {}).get("fps_selection", {})

    # Required parameters check
    if "descriptor_string" not in selection_kwargs:
        raise ValueError(
            "selection kwargs must contain 'descriptor_string' for descriptor calculation."
        )

    # Defaults
    desc_key = selection_kwargs.get("descriptor_key", "SOAP")
    step_counter = state.get("step_counter", 1)
    current_iter = state.get("iteration", 0)
    output_prefix_resolved = resolve_step_path(
        step_suffix="selection", iteration=current_iter, step_counter=step_counter
    )
    output_prefix = output_prefix_resolved.replace(".xyz", "")
    seed = selection_kwargs.get("seed", 10)

    logger.info("Initializing ConfigurationSelector")
    selector = ConfigurationSelector(
        inputs=state["configs"], output_prefix=output_prefix, seed=seed
    )

    logger.info("Calculating global descriptors")
    selector.calculate_global_descriptors(
        descs=[selection_kwargs["descriptor_string"]], key=desc_key
    )

    # Extract kwargs for run_two_stage_selection
    run_kwargs = {
        k: v
        for k, v in selection_kwargs.items()
        if k not in ["descriptor_string", "descriptor_key", "seed"]
    }

    logger.info("Running two-stage selection")
    _selected_configs = selector.run_two_stage_selection(**run_kwargs)

    # The selector returns ConfigSets/lists of atoms.
    # We need to flatten them and make them accessible for the next step.
    # Ideally, we write them to a file to update state['configs'].
    # The selector method select_final writes 'final_selection.xyz'.
    # We can point state['configs'] to that, or to the specific output generated.

    final_output_file = f"{output_prefix}_final_selection.xyz"
    # If the file exists, we use it.
    # run_two_stage_selection calls select_final which calls write_selected_and_clean...
    # wait, select_final writes to f'{self.output_prefix}_final_selection.xyz'.
    _log_config_counts(ConfigSet(final_output_file), msg="after selection")

    return {**state, "configs": [final_output_file], "step_counter": step_counter + 1}


def run_config_uncertainty_selection(state: EnsembleState) -> EnsembleState:
    """Select non-redundant uncertain configurations via Sequential Batch LLPR.

    Parameters
    ----------
    state : EnsembleState
        Current workflow state containing ``"configs"``, ``"mlip_strategy"``,
        and optional ``calculation_kwargs["uncertainty_selection"]``.

    Returns
    -------
    EnsembleState
        Updated state with ``"configs"`` pointing to the selected XYZ file and
        ``"selected_count"`` populated.

    Raises
    ------
    ValueError
        If ``state["configs"]`` is missing or empty.
    """
    logger.info("Running uncertainty-based configuration selection...")

    if not state.get("configs"):
        logger.error("No configurations provided in state")
        raise ValueError("No configurations provided in state")

    step_counter = state.get("step_counter", 1)
    current_iter = state.get("iteration", 0)

    selected_configs = resolve_step_path(
        step_suffix="selected_configs",
        iteration=current_iter,
        step_counter=step_counter,
    )

    selected_path = Path(selected_configs)
    if selected_path.exists():
        selected_count = (
            0 if selected_path.stat().st_size == 0 else count_configs(selected_configs)
        )
        logger.info(
            "Valid uncertainty selection output detected on disk (%d structures). Skipping execution.",
            selected_count,
        )
        return {
            **state,
            "configs": [selected_configs],
            "selected_count": selected_count,
            "step_counter": step_counter + 1,
        }

    sel_kwargs = state.get("calculation_kwargs", {}).get("uncertainty_selection", {})
    mlip_strategy = state["mlip_strategy"]
    uq_file = _resolve_uq_file(state)
    device = sel_kwargs.get("device") or (
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    selected = select_by_uncertainty(
        pool_file=state["configs"],
        out_file=selected_configs,
        mlip_strategy=mlip_strategy,
        uq_file=uq_file,
        force_tol_eVA=sel_kwargs.get("force_tol_eVA", 0.10),
        min_select_count=sel_kwargs.get("min_select_count", 0),
        max_select_count=sel_kwargs.get("max_select_count", None),
        atom_indices=sel_kwargs.get("atom_indices", None),
        exclude_fixed=sel_kwargs.get("exclude_fixed", True),
        delta=sel_kwargs.get("delta", 0.50),
        device=device,
        dtype=sel_kwargs.get("dtype", "float32"),
        element_metrics=state.get("element_metrics"),
        element_error_target=sel_kwargs.get("element_error_target", None),
        element_error_metric=sel_kwargs.get("element_error_metric", "p90"),
        use_inline_uq=sel_kwargs.get("use_inline_uq", True),
    )

    return {
        **state,
        "configs": [selected_configs],
        "selected_count": len(selected),
        "step_counter": step_counter + 1,
    }


def run_topology_relabel(state: EnsembleState) -> EnsembleState:
    """Run topology-based relabelling and bypass-route ``"unknown"`` configurations.

    Parameters
    ----------
    state : EnsembleState
        Current workflow state containing ``"configs"`` and
        ``calculation_kwargs["relabel_check"]["reference_configs"]``.

    Returns
    -------
    EnsembleState
        Updated state with ``"configs"`` pointing to known configurations and
        ``"unknown_configs"`` tracking novel topologies for downstream merging.

    Raises
    ------
    ValueError
        If ``state["configs"]`` is empty or ``reference_configs`` is missing.
    """
    logger.info("Running topology-based re-labelling...")

    if not state.get("configs"):
        logger.error("No configurations provided in state")
        raise ValueError("No configurations provided in state")

    gcml_kwargs = state.get("calculation_kwargs", {}).get("relabel_check", {}).copy()
    if not gcml_kwargs.get("reference_configs"):
        logger.error("reference_configs not found in gcml_kwargs")
        raise ValueError("reference_configs not found in gcml_kwargs")

    known_configs, unknown_configs = relabel_configs(
        in_file=state["configs"], **gcml_kwargs
    )

    step_counter = state.get("step_counter", 1)
    current_iter = state.get("iteration", 0)

    out_file = resolve_step_path(
        step_suffix="known_configs", iteration=current_iter, step_counter=step_counter
    )
    unknown_file = resolve_step_path(
        step_suffix="unknown_configs", iteration=current_iter, step_counter=step_counter
    )

    if not known_configs:
        logger.warning(
            "No known configs found by relabeller, falling back to treating all configs as known"
        )
        known_configs = list(ConfigSet(state["configs"]))
        unknown_configs = []

    OutputSpec(out_file).write(ConfigSet(known_configs))
    OutputSpec(unknown_file).write(ConfigSet(unknown_configs))

    updated_unknown_files = list(state.get("unknown_configs") or [])
    if unknown_file not in updated_unknown_files:
        updated_unknown_files.append(unknown_file)

    return {
        **state,
        "configs": [out_file],
        "unknown_configs": updated_unknown_files,
        "step_counter": step_counter + 1,
    }


def run_rematch_basin_collapse(state: EnsembleState) -> EnsembleState:
    """Collapse redundant PES minima via species-chunked Louvain clustering.

    Configurations are cleaned, bucketed by species, and clustered using a
    topo-energetic network graph with Louvain community detection.  Within
    each basin the lowest-energy representative is retained.  Survivors
    are deterministically sorted, written to disk, and the state is
    updated for downstream NEB pairing.

    Parameters
    ----------
    state : EnsembleState
        Current workflow state.  Must contain ``"configs"`` and
        ``"mlip_strategy"`` keys.  Optional
        ``"calculation_kwargs"["rematch"]`` dict may supply
        ``energy_tol``, ``network_threshold``, ``resolution``,
        ``gamma``, ``zeta``, ``block_size``, ``max_force``, and
        ``atom_slice``.

    Returns
    -------
    EnsembleState
        Updated state with collapsed configuration file list.

    Raises
    ------
    ValueError
        If ``state["configs"]`` is missing or empty.
    KeyError
        If ``state["mlip_strategy"]`` is missing.
    """
    from mlipflow.data.rematch import species_chunked_louvain_clustering

    logger.info("Executing ReMATCH structural basin collapse.")

    if not state.get("configs"):
        raise ValueError("No configurations provided in state.")

    if "mlip_strategy" not in state:
        raise KeyError("mlip_strategy not found in state.")

    # Read parameters from state
    rematch_kwargs = state.get("calculation_kwargs", {}).get("rematch", {})
    energy_tol = rematch_kwargs.get("energy_tol", 0.05)
    network_threshold = rematch_kwargs.get("network_threshold", 0.95)
    resolution = rematch_kwargs.get("resolution", 1.0)
    gamma = rematch_kwargs.get("gamma", 0.1)
    zeta = rematch_kwargs.get("zeta", 1)
    block_size = rematch_kwargs.get("block_size", 512)
    max_force = rematch_kwargs.get("max_force", 15.0)
    atom_slice = rematch_kwargs.get("atom_slice", None)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    current_files = state["configs"]

    # Clean and standardise configurations
    mlip = state["mlip_strategy"]
    calc_type = getattr(state.get("structure_gen_strategy"), "calc_prefix", "opt")
    gen_kwargs = state.get("calculation_kwargs", {}).get("mlip_gen", {})
    active_prefix = mlip.active_prefix(
        dispersion=gen_kwargs.get("dispersion", True),
        record_raw_mace=gen_kwargs.get("record_raw_mace", True),
    )
    if not isinstance(active_prefix, str):
        active_prefix = None
    atoms_list = list(ConfigSet(current_files))
    atoms_list = check_maxforce_and_cleanarrays(
        in_file=atoms_list,
        out_file=None,
        mlip_prefix=mlip.mlip_prefix,
        calc=calc_type,
        max_force=max_force,
        target_prefix=active_prefix,
    )

    num_structures = len(atoms_list)

    if num_structures < 2:
        logger.info("Fewer than 2 configurations; skipping basin collapse.")
        return {**state}

    # Resolve MLIP prefix
    prefix = getattr(mlip, "mlip_prefix", "MACE_")
    if not isinstance(prefix, str):
        prefix = "MACE_"

    # Lazy-load calculator and delegate to core clustering
    mlip_calc = MACECalculator(mlip.model_file, device=device)
    collapsed_configs = species_chunked_louvain_clustering(
        atoms_list,
        mlip_calc,
        prefix,
        device,
        energy_tol=energy_tol,
        network_threshold=network_threshold,
        resolution=resolution,
        gamma=gamma,
        zeta=zeta,
        block_size=block_size,
        atom_slice=atom_slice,
    )

    step_counter = state.get("step_counter", 1)
    current_iter = state.get("iteration", 0)

    # Write survivors to disk
    out_file = resolve_step_path(
        step_suffix="collapsed_basin_configs",
        iteration=current_iter,
        step_counter=step_counter,
    )
    OutputSpec(out_file).write(ConfigSet(collapsed_configs))

    logger.info(
        "Basin collapse complete. Compressed %d -> %d distinct states.",
        num_structures,
        len(collapsed_configs),
    )

    return {
        **state,
        "pre_collapsed_configs": state.get("configs", []),
        "configs": [out_file],
        "step_counter": step_counter + 1,
    }


def analyse_neb_pathways(state: EnsembleState) -> EnsembleState:
    """Execute NEB trajectory analysis and write figures to the iteration directory.

    Parses configuration files in ``state["configs"]``, runs
    [`NEBAnalysis`][mlipflow.core.neb_analysis.NEBAnalysis], and exports
    standardised matplotlib figures directly to the active iteration's output
    directory. Does not mutate state dictionary payloads beyond step counting.

    Parameters
    ----------
    state : EnsembleState
        Current workflow state. Must contain ``"configs"``. Optional
        ``"calculation_kwargs"["neb_analysis"]`` dict may supply
        ``prefixes`` (default: ``("MACE", "DFT")``), ``n_frames``, ``dpi``,
        and ``fmt``.

    Returns
    -------
    EnsembleState
        State with incremented ``step_counter``.

    Raises
    ------
    ValueError
        If ``state["configs"]`` is missing or empty.
    """
    from mlipflow.core import NEBAnalysis

    logger.info("Executing NEB trajectory analysis and writing figures.")

    if not state.get("configs"):
        logger.error("No configurations provided in state.")
        raise ValueError("No configurations provided in state.")

    # Read kwargs and state parameters
    calc_kwargs = state.get("calculation_kwargs", {})
    analysis_kwargs = calc_kwargs.get("neb_analysis", {})
    prefixes = analysis_kwargs.get("prefixes", ("MACE", "DFT"))
    n_frames = analysis_kwargs.get("n_frames", None)
    dpi = analysis_kwargs.get("dpi", 150)
    fmt = analysis_kwargs.get("fmt", "png")
    show_uq = analysis_kwargs.get("show_uq", True)
    force_tol_eVA = analysis_kwargs.get(
        "force_tol_eVA",
        calc_kwargs.get("uncertainty_selection", {}).get("force_tol_eVA"),
    )

    current_iter = state.get("iteration", 0)
    step_counter = state.get("step_counter", 1)

    # Resolve output directory under iteration folder
    output_dir = Path("iterations") / f"iter_{current_iter}" / "NEB_plots"

    fig_count = 0
    for config_file in state["configs"]:
        try:
            # Isolate each config file's outputs in its own subdirectory
            file_stem = Path(config_file).stem
            file_out_dir = output_dir / file_stem
            file_out_dir.mkdir(parents=True, exist_ok=True)

            analyzer = NEBAnalysis.from_file(config_file, n_frames=n_frames)
            saved_dict = analyzer.save_plots(
                output_dir=file_out_dir,
                prefixes=prefixes,
                dpi=dpi,
                fmt=fmt,
                show_uq=show_uq,
                force_tol_eVA=force_tol_eVA,
            )
            fig_count += sum(len(lst) for lst in saved_dict.values())
        except Exception as exc:
            logger.warning("NEBAnalysis skipped for file '%s': %s", config_file, exc)

    logger.info("NEB analysis complete. Saved %d figures to %s", fig_count, output_dir)

    return {**state, "step_counter": step_counter + 1}
