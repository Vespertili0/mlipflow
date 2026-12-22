from __future__ import annotations

import logging
import tempfile
from contextlib import ExitStack
from itertools import islice
from pathlib import Path
from typing import Any

from wfl.autoparallelize import AutoparaInfo
from wfl.calculators.generic import calculate as generic_calc
from wfl.configset import ConfigSet, OutputSpec

from mlipflow.data import clean_up, merge_clean_chunks

logger = logging.getLogger(__name__)


def resolve_calculator_output_prefix(calculator: Any, default_prefix: str) -> str:
    """Resolve the effective ``output_prefix`` for a calculator recipe or instance.

    Uses a duck-typed protocol so ``mlipflow.core`` remains decoupled from
    specific calculator adapters:

    - For ``(cls, args, kwargs)`` recipes, invokes
      ``cls.resolve_output_prefix_from_kwargs(default_prefix, **kwargs)`` if present.
    - For live calculator instances, invokes
      ``calculator.resolve_output_prefix(default_prefix)`` if present.
    - Otherwise returns ``default_prefix`` unchanged.

    Parameters
    ----------
    calculator : tuple or Calculator
        Pickle-safe ``(cls, args, kwargs)`` recipe or live ASE calculator instance.
    default_prefix : str
        Caller-requested output prefix (e.g. ``"MACE_"``).

    Returns
    -------
    str
        Effective output prefix to pass to ``wfl`` result serialisation.
    """
    if isinstance(calculator, tuple) and len(calculator) >= 3:
        calc_cls, calc_kwargs = calculator[0], calculator[2]
        resolver = getattr(calc_cls, "resolve_output_prefix_from_kwargs", None)
        if callable(resolver) and isinstance(calc_kwargs, dict):
            return str(resolver(default_prefix, **calc_kwargs))
    resolver = getattr(calculator, "resolve_output_prefix", None)
    if callable(resolver):
        return str(resolver(default_prefix))
    return default_prefix


def _adapt_calculator_for_output_prefix(calculator: Any, output_prefix: str) -> Any:
    """Adapt a calculator recipe or instance so it will not collide with ``wfl`` output keys."""
    if isinstance(calculator, tuple) and len(calculator) >= 3:
        calc_cls, calc_args, calc_kwargs = calculator[0], calculator[1], calculator[2]
        adapter = getattr(calc_cls, "adapt_kwargs_for_output_prefix", None)
        if callable(adapter) and isinstance(calc_kwargs, dict):
            adapted_kwargs = adapter(output_prefix, **calc_kwargs)
            return (calc_cls, calc_args, adapted_kwargs, *calculator[3:])
    adapter = getattr(calculator, "with_output_prefix", None)
    if callable(adapter):
        return adapter(output_prefix)
    return calculator


def _is_file_backed_input(in_file: Any) -> bool:
    """Return True if ``in_file`` is a path or non-empty sequence of paths."""
    return isinstance(in_file, str | Path) or (
        isinstance(in_file, list | tuple)
        and len(in_file) >= 1
        and all(isinstance(p, str | Path) for p in in_file)
    )


def _xyz_file_may_have_keys(path: str | Path, keys: tuple[str, ...]) -> bool | None:
    """Return False if an extxyz file's frame headers contain none of ``keys``, True if any match, or None on fallback."""
    p = Path(path)
    if p.suffix.lower() not in {".xyz", ".extxyz"} or not p.exists():
        return None
    if p.stat().st_size == 0:
        return False
    try:
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if not stripped:
                    continue
                n_atoms = int(stripped)
                comment = fh.readline()
                if not comment:
                    return None
                if any(key in comment for key in keys):
                    return True
                if sum(1 for _ in islice(fh, n_atoms)) < n_atoms:
                    return None
    except (ValueError, OSError):
        return None
    return False


def _strip_output_prefix_properties(
    in_file: Any, output_prefix: str, stack: ExitStack
) -> ConfigSet:
    """Strip pre-existing ``output_prefix`` properties so ``wfl`` can save results cleanly."""
    if not output_prefix:
        return ConfigSet(in_file)

    info_keys = (f"{output_prefix}energy", f"{output_prefix}stress")
    array_keys = (f"{output_prefix}forces",)
    all_keys = (*info_keys, *array_keys)

    def _has_conflicting_keys(frames: list[Any]) -> bool:
        return any(
            any(key in at.info for key in info_keys)
            or any(key in at.arrays for key in array_keys)
            for at in frames
        )

    def _clean_frame(at: Any) -> Any:
        at_copy = at.copy()
        for key in info_keys:
            at_copy.info.pop(key, None)
        for key in array_keys:
            at_copy.arrays.pop(key, None)
        return at_copy

    is_single_path = isinstance(in_file, str | Path)
    is_path_seq = (
        isinstance(in_file, list | tuple)
        and len(in_file) >= 1
        and all(isinstance(p, str | Path) for p in in_file)
    )
    if is_single_path or is_path_seq:
        paths = [in_file] if is_single_path else list(in_file)
        scan_results = [_xyz_file_may_have_keys(p, all_keys) for p in paths]
        if all(res is False for res in scan_results):
            return ConfigSet(in_file)
        file_frames = [
            [] if res is False else list(ConfigSet(str(p)))
            for p, res in zip(paths, scan_results, strict=False)
        ]
        if not any(_has_conflicting_keys(frames) for frames in file_frames):
            return ConfigSet(in_file)
        tmp_dir = stack.enter_context(tempfile.TemporaryDirectory())
        cleaned_paths: list[str] = []
        for idx, (p, frames) in enumerate(zip(paths, file_frames, strict=False)):
            if scan_results[idx] is False:
                cleaned_paths.append(str(p))
                continue
            cleaned_path = Path(tmp_dir) / f"cleaned_{idx}.xyz"
            cleaned_frames = [_clean_frame(at) for at in frames]
            if cleaned_frames:
                OutputSpec(str(cleaned_path), overwrite=True).write(
                    ConfigSet(cleaned_frames)
                )
            else:
                cleaned_path.touch()
            cleaned_paths.append(str(cleaned_path))
        return (
            ConfigSet(cleaned_paths[0]) if is_single_path else ConfigSet(cleaned_paths)
        )

    frames = list(ConfigSet(in_file))
    if not _has_conflicting_keys(frames):
        return ConfigSet(in_file)
    return ConfigSet([_clean_frame(at) for at in frames])


def run_single_point(
    in_file: str,
    out_file: str,
    output_prefix: str,
    calculator: tuple,
    remote_info: object = None,
) -> None:
    """Run a single-point calculation using the provided calculator.

    When ``calculator`` implements the dual-recording prefix resolution protocol
    (e.g., ``MACELLPRCalculator(dispersion=True, record_raw_mace=True)``) and
    ``output_prefix`` matches the calculator's raw prefix (``"MACE_"``), the
    prefix passed to ``wfl.calculators.generic.calculate`` automatically resolves
    to ``"MACED3_"`` so ``wfl`` stores dispersion-corrected properties under
    ``MACED3_*`` while preserving dispersion-free ``MACE_*`` attached by the
    calculator. Custom prefixes are never rewritten.

    Parameters
    ----------
    in_file : str
        Input file path (or list of Atoms/paths accepted by ``ConfigSet``).
    out_file : str
        Output file path.
    output_prefix : str
        Base prefix for output properties.
    calculator : tuple
        Calculator recipe ``(cls, args, kwargs)`` or live calculator instance.
    remote_info : object or None, optional
        Remote execution info for ``wfl`` autoparallelize. Defaults to ``None``.
    """
    effective_prefix = resolve_calculator_output_prefix(calculator, output_prefix)
    effective_calculator = _adapt_calculator_for_output_prefix(
        calculator, effective_prefix
    )
    if (
        not _is_file_backed_input(in_file)
        and isinstance(out_file, list)
        and len(out_file) == 1
    ):
        out_config = OutputSpec(out_file[0])
    else:
        out_config = OutputSpec(out_file)
    with ExitStack() as stack:
        in_config = _strip_output_prefix_properties(in_file, effective_prefix, stack)
        if remote_info is None:
            generic_calc(
                inputs=in_config,
                outputs=out_config,
                calculator=effective_calculator,
                output_prefix=effective_prefix,
                properties=["energy", "forces"],
            )
        else:
            generic_calc(
                inputs=in_config,
                outputs=out_config,
                calculator=effective_calculator,
                output_prefix=effective_prefix,
                properties=["energy", "forces"],
                autopara_info=AutoparaInfo(
                    remote_info=remote_info, num_inputs_per_python_subprocess=1
                ),
            )


def run_chunked_qe_sp(
    in_file: str,
    out_file: str,
    chunk_size: int,
    qchem_strategy: object,
    keep_info_keys: list | None = None,
    ecut_eV: int = 450,
    kpts: tuple = (3, 3, 1),
    num_inputs_per_queued_job: int = 2,
    dipole: bool = False,
    dftd3: bool = False,
) -> None:
    """Run chunked Quantum ESPRESSO single-point calculations.

    Splits the input configurations into batches of ``chunk_size``, runs
    single-point calculations on each chunk, and merges the results into a
    single output file.

    Parameters
    ----------
    in_file : str
        Input file path (or iterable accepted by ``ConfigSet``).
    out_file : str
        Output file path.
    chunk_size : int
        Maximum number of configurations per chunk.
    qchem_strategy : object
        Quantum chemistry strategy instance providing ``qe_prefix``,
        ``get_calculator``, and ``remote_info``.
    keep_info_keys : list of str or None, optional
        Keys in ``atoms.info`` preserved when merging chunks. Defaults to
        ``["DFT_energy"]``.
    ecut_eV : int, default=450
        Plane-wave energy cutoff in eV.
    kpts : tuple, default=(3, 3, 1)
        Monkhorst-Pack k-point grid.
    num_inputs_per_queued_job : int, default=2
        Number of inputs bundled per queued remote job.
    dipole : bool, default=False
        Whether to include dipole correction.
    dftd3 : bool, default=False
        Whether to include DFT-D3 dispersion correction.
    """
    if keep_info_keys is None:
        keep_info_keys = ["DFT_energy"]

    # Load all configurations once via ConfigSet
    all_atoms_list = list(ConfigSet(in_file))
    n_configs = len(all_atoms_list)
    chunk_slices = [
        slice(i, min(i + chunk_size, n_configs))
        for i in range(0, n_configs, chunk_size)
    ]
    chunk_files = [f"tmp_{n}.xyz" for n in range(len(chunk_slices))]

    logger.info(f"Preparing {len(chunk_slices)} batches of {chunk_size} for DFT-SP")

    # run single point calculations on each chunk
    for n, chunk_slice in enumerate(chunk_slices):
        atoms = all_atoms_list[chunk_slice]

        run_single_point(
            in_file=atoms,
            out_file=f"tmp_{n}.xyz",
            output_prefix=qchem_strategy.qe_prefix,
            calculator=qchem_strategy.get_calculator(
                job_name="QE_",
                ecut_eV=ecut_eV,
                kpts=kpts,
                dipole=dipole,
                dftd3=dftd3,
                num_inputs_per_queued_job=num_inputs_per_queued_job,
            ),
            remote_info=qchem_strategy.remote_info,
        )
        clean_up()

    # merge all chunks into one file
    logger.info("Merging chunks into single file")

    if isinstance(out_file, list) and len(out_file) == 1:
        out_file_write = out_file[0]
    else:
        out_file_write = out_file

    merge_clean_chunks(
        in_files=chunk_files, out_file=out_file_write, keep_info_keys=keep_info_keys
    )

    # remove the temporary files
    clean_up(key="tmp_")
    logger.info("Chunked DFT-SP calculations completed successfully")


def _chunk_indices(in_file: str, chunk_size: int = 50) -> list[str]:
    """Generate slice index strings for splitting a configuration file.

    Parameters
    ----------
    in_file : str
        Input file path or ``ConfigSet`` object.
    chunk_size : int, default=50
        Size of each chunk.

    Returns
    -------
    list of str
        Index range strings in ``"start:end"`` format.
    """
    configs = list(ConfigSet(in_file))
    n_configs = len(configs)
    return [
        f"{i}:{min(i + chunk_size, n_configs)}" for i in range(0, n_configs, chunk_size)
    ]
