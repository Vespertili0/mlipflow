from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from ase.io import read, write
from wfl.configset import ConfigSet, OutputSpec
from wfl.map import map as wfl_map
from wfl.utils.misc import atoms_to_list

if TYPE_CHECKING:
    from ase import Atoms

logger = logging.getLogger(__name__)


def update_training_data(
    training_xyz: str, add_xyz: str, out_file: str
) -> None:  # !!! modify to ConfigSet
    """Update training data by merging two XYZ files and tagging ``data_type="train"``.

    Parameters
    ----------
    training_xyz : str
        Path to the existing training XYZ file.
    add_xyz : str
        Path to the new labelled XYZ file to append.
    out_file : str
        Destination path for the merged training XYZ file.
    """
    update_configset_tag(
        [training_xyz, add_xyz], out_file, {"data_type": "train"}, tag_type="info"
    )


def check_maxforce_and_cleanarrays(
    in_file: str | list[Atoms] | ConfigSet,
    out_file: str | None = None,
    mlip_prefix: str = "MACE",
    calc: str = "opt",
    max_force: float = 12.0,
    target_prefix: str | None = None,
) -> list[Atoms]:
    """Remove structures with forces exceeding ``max_force`` and rename energy/force keys.

    Also acts as a strict filter dropping configurations that carry no energy value.

    Parameters
    ----------
    in_file : str or list of ase.Atoms or ConfigSet
        Input configurations to filter and normalise.
    out_file : str or None, optional
        If provided, write the retained configurations to this path.
    mlip_prefix : str, default="MACE"
        Base MLIP prefix used to locate energy and force properties.
    calc : str, default="opt"
        Calculation type identifier (e.g. ``"md"`` or ``"opt"``) for ``last_op__*`` keys.
    max_force : float, default=12.0
        Maximum allowed absolute force component (eV/A).
    target_prefix : str or None, optional
        Optional target prefix when renaming ``last_op__*`` keys.

    Returns
    -------
    list of ase.Atoms
        Retained configurations with normalised energy and force keys.
    """
    configs = atoms_to_list(ConfigSet(in_file))

    keys = {"md": "md", "opt": "optimize"}
    calc_key = keys.get(calc, calc)
    op_forces_key = f"last_op__{calc_key}_forces"
    op_energy_key = f"last_op__{calc_key}_energy"
    clean_prefix = mlip_prefix.rstrip("_")
    d3_prefix = f"{clean_prefix}D3"
    resolved_target = (
        target_prefix.rstrip("_") if target_prefix is not None else clean_prefix
    )

    selected_configs = []
    dropped_missing_energy = 0  # Counter for missing energies

    for config in configs:
        forces = None
        if "DFT_forces" in config.arrays:
            forces = config.arrays["DFT_forces"]
        elif op_forces_key in config.arrays:
            forces = config.arrays[op_forces_key]
        elif f"{d3_prefix}_forces" in config.arrays:
            forces = config.arrays[f"{d3_prefix}_forces"]
        elif f"{clean_prefix}_forces" in config.arrays:
            forces = config.arrays[f"{clean_prefix}_forces"]
        elif "forces" in config.arrays:
            forces = config.arrays["forces"]

        if forces is not None and np.max(np.abs(forces)) > max_force:
            continue

        # Strict Energy Check
        energy = None
        for key in [
            "DFT_energy",
            op_energy_key,
            f"{d3_prefix}_energy",
            f"{clean_prefix}_energy",
            f"{mlip_prefix}energy",
            "energy",
        ]:
            if key in config.info:
                energy = config.info[key]
                break

        if energy is None:
            dropped_missing_energy += 1
            continue

        selected_configs.append(config)

    # Clean batched logging
    if dropped_missing_energy > 0:
        logger.info(
            f"Dropped {dropped_missing_energy} configurations due to missing energy data."
        )

    # Rename keys for downstream consistency (never clobber raw MACE_* when MACED3_* is present)
    for config in selected_configs:
        if op_forces_key in config.arrays:
            dest_f = (
                f"{d3_prefix}_forces"
                if target_prefix is None and f"{d3_prefix}_forces" in config.arrays
                else f"{resolved_target}_forces"
            )
            config.arrays[dest_f] = config.arrays[op_forces_key]
            del config.arrays[op_forces_key]
        if op_energy_key in config.info:
            dest_e = (
                f"{d3_prefix}_energy"
                if target_prefix is None and f"{d3_prefix}_energy" in config.info
                else f"{resolved_target}_energy"
            )
            config.info[dest_e] = config.info[op_energy_key]
            del config.info[op_energy_key]

    if out_file is not None:
        write(out_file, selected_configs)

    return selected_configs


def _rename_configset_tags(at, old_tag, new_tag, tag_type="info") -> Atoms:
    """Rename a tag inside ``atoms.info`` or ``atoms.arrays``."""
    assert tag_type in ["array", "info"], "invalid tag"
    if tag_type == "array":
        at.arrays = {
            (new_tag if key == old_tag else key): v for key, v in at.arrays.items()
        }
    elif tag_type == "info":
        at.info = {
            (new_tag if key == old_tag else key): v for key, v in at.info.items()
        }
    return at


def update_configset_tag(
    in_config,
    out_file,
    tag_dict,
    tag_type,
    drop_keys: list[str] | tuple[str, ...] | None = None,
) -> None:
    """Update (rename and/or drop) tags in a ``ConfigSet`` via ``wfl.map``.

    Parameters
    ----------
    in_config : str or list or ConfigSet
        Input configuration source.
    out_file : str or Path
        Destination XYZ file path (safe for in-place updates via a temporary file).
    tag_dict : dict of str to str
        Mapping of ``{old_key: new_key}`` renames to apply.
    tag_type : {"info", "array"}
        Target ``Atoms`` dictionary to modify.
    drop_keys : Sequence of str or None, optional
        Optional keys to delete after renaming.
    """

    def _apply_renames(at, tags, t_type, drops):
        for old, new in tags.items():
            _rename_configset_tags(at, old, new, t_type)
        if drops:
            target = at.arrays if t_type == "array" else at.info
            for key in drops:
                target.pop(key, None)
        return at

    # Create temp file to avoid overwriting input if in_config matches out_file
    dir_name = Path(out_file).parent if out_file else Path()
    fd, tmp_path = tempfile.mkstemp(suffix=".xyz", dir=dir_name)
    os.close(fd)

    try:
        wfl_map(
            inputs=ConfigSet(in_config),
            outputs=OutputSpec(tmp_path, overwrite=True),
            map_func=_apply_renames,
            args=[tag_dict, tag_type, list(drop_keys) if drop_keys else []],
        )
        Path(tmp_path).replace(out_file)
    except Exception:
        if Path(tmp_path).exists():
            Path(tmp_path).unlink()
        raise


def add_configset_tag(in_config, out_file, tag_dict) -> None:
    """Write a ``ConfigSet`` to ``out_file`` with extra ``info`` tags attached.

    Parameters
    ----------
    in_config : str or list or ConfigSet
        Input configuration source.
    out_file : str or Path
        Destination XYZ file path.
    tag_dict : dict
        Key-value tags passed to ``OutputSpec(..., tags=tag_dict)``.
    """
    configs = ConfigSet(in_config)
    OutputSpec(out_file, tags=tag_dict, overwrite=True).write(configs)


def filter_info_dict(info_dict: dict, keep_info: list) -> dict:
    """Filter an ``atoms.info`` dictionary to retain only specified keys.

    Parameters
    ----------
    info_dict : dict
        Source metadata dictionary.
    keep_info : list of str
        Keys to retain.

    Returns
    -------
    dict
        Filtered dictionary containing only keys present in both inputs.
    """
    return {key: info_dict[key] for key in keep_info if key in info_dict}


def split_success_failed_configs(
    configs: list, key: str = "DFT_energy"
) -> tuple[list, list]:
    """Split configurations into successful and failed lists based on an ``info`` key.

    Parameters
    ----------
    configs : list of ase.Atoms
        Configurations to inspect.
    key : str, default="DFT_energy"
        ``atoms.info`` key indicating a completed calculation.

    Returns
    -------
    tuple[list, list]
        Tuple of ``(success_configs, failed_configs)``.
    """
    success_configs = []
    failed_configs = []
    for config in configs:
        if key not in config.info:
            failed_configs.append(config)
        else:
            success_configs.append(config)

    return success_configs, failed_configs


def merge_clean_chunks(
    in_files: list, out_file: str, keep_info_keys: list | None = None
) -> None:
    """Merge chunk XYZ files into one file and separate failed configurations.

    Parameters
    ----------
    in_files : list of str
        Paths to chunk XYZ files produced by single-point batches.
    out_file : str
        Destination path for successful configurations (failed frames are written
        to ``"<stem>_failed<suffix>"``).
    keep_info_keys : list of str or None, optional
        Keys retained in ``atoms.info`` on successful frames. Defaults to
        ``["DFT_energy"]``.
    """
    if keep_info_keys is None:
        keep_info_keys = ["DFT_energy"]
    success_configs = []
    failed_configs = []

    for file in in_files:
        success, failed = split_success_failed_configs(
            configs=read(file, ":"), key="DFT_energy"
        )
        for config in success:
            config.info = filter_info_dict(
                info_dict=config.info, keep_info=keep_info_keys
            )
        success_configs += success
        failed_configs += failed
    OutputSpec(out_file, tags={"data_type": "train"}).write(ConfigSet(success_configs))
    name, ext = Path(out_file).stem, Path(out_file).suffix
    OutputSpec(f"{name}_failed{ext}").write(ConfigSet(failed_configs))


def _clean_atoms_attributes(
    at: Atoms, keep_info_keys: list, keep_array_keys: list
) -> Atoms:
    """Filter ``atoms.info`` and ``atoms.arrays`` to retain only specified keys.

    Parameters
    ----------
    at : ase.Atoms
        Atoms object to clean.
    keep_info_keys : list
        List of keys to keep in ``atoms.info``.
    keep_array_keys : list
        List of keys to keep in ``atoms.arrays``.

    Returns
    -------
    ase.Atoms
        Cleaned ``Atoms`` object.
    """
    at.info = {k: v for k, v in at.info.items() if k in keep_info_keys}
    at.arrays = {k: v for k, v in at.arrays.items() if k in keep_array_keys}

    return at


def clean_configset_data(inputs, outputs, keep_info_keys=None, keep_array_keys=None):
    """
    Clean the info and array attributes of a configset.

    Parameters
    ----------
    inputs : wfl.configset.ConfigSet or list(Atoms) or list(str)
        Input configurations.
    outputs : wfl.configset.OutputSpec or str
        Output configuration.
    keep_info_keys : list, optional
        List of keys to keep in atoms.info. Default is ['slab', 'species'].
    keep_array_keys : list, optional
        List of keys to keep in atoms.arrays. Default is ['numbers', 'positions', 'tags'].

    Returns
    -------
    wfl.configset.OutputSpec
        The output specification containing the processed configurations.
    """
    if keep_info_keys is None:
        keep_info_keys = ["slab", "species"]
    if keep_array_keys is None:
        keep_array_keys = ["numbers", "positions", "tags"]

    # Merge defaults with user provided lists to ensure minimum keys are always kept
    default_info = {"slab", "species"}
    default_arrays = {"numbers", "positions", "tags"}

    keep_info_keys = list(set(keep_info_keys) | default_info)
    keep_array_keys = list(set(keep_array_keys) | default_arrays)

    return wfl_map(
        inputs=inputs,
        outputs=outputs,
        map_func=_clean_atoms_attributes,
        args=[keep_info_keys, keep_array_keys],
    )
