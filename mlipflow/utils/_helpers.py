from __future__ import annotations

from datetime import datetime, timezone
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING, Any

import expyre
import numpy as np
from ase.constraints import FixAtoms
from expyre.resources import Resources
from wfl.autoparallelize import RemoteInfo
from wfl.configset import ConfigSet

if TYPE_CHECKING:
    from ase import Atoms

expyre.config.init(root_dir=str(Path.cwd()))


def _as_path_list(value: str | list[str] | None) -> list[str]:
    """Normalize an optional file path or list of file paths to a list of strings."""
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return list(value)


def _count_xyz_frames(path: str | Path) -> int | None:
    """Count frames in an extxyz/xyz file without instantiating ``Atoms`` objects."""
    p = Path(path)
    if p.suffix.lower() not in {".xyz", ".extxyz"} or not p.exists():
        return None
    if p.stat().st_size == 0:
        return 0
    count = 0
    try:
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if not stripped:
                    continue
                n_atoms = int(stripped)
                if sum(1 for _ in islice(fh, n_atoms + 1)) < n_atoms + 1:
                    return None
                count += 1
    except (ValueError, OSError):
        return None
    return count


def count_configs(configs: Any) -> int:
    """Count configurations in a path, path sequence, ``Atoms`` list, or ``ConfigSet``.

    Parameters
    ----------
    configs : str or Path or Sequence or ConfigSet
        Input configuration source to count.

    Returns
    -------
    int
        Number of atomic configurations found.
    """
    if isinstance(configs, str | Path):
        fast = _count_xyz_frames(configs)
        if fast is not None:
            return fast
        return len(list(ConfigSet(str(configs))))
    if isinstance(configs, list | tuple):
        if not configs:
            return 0
        if all(isinstance(item, str | Path) for item in configs):
            total = 0
            for item in configs:
                fast = _count_xyz_frames(item)
                total += fast if fast is not None else len(list(ConfigSet(str(item))))
            return total
        return len(configs)
    return len(list(ConfigSet(configs)))


def get_fixed_atom_mask(atoms: Atoms) -> np.ndarray:
    """Return a boolean mask of length ``len(atoms)`` marking fully fixed atoms.

    Only atoms constrained by ASE ``FixAtoms`` are marked ``True``;
    bond-constrained and partially constrained atoms remain ``False``.

    Parameters
    ----------
    atoms : ase.Atoms
        Atomic configuration to inspect for ASE constraints.

    Returns
    -------
    np.ndarray
        Boolean array of shape ``(len(atoms),)`` where ``True`` marks fixed atoms.
    """
    fixed_mask = np.zeros(len(atoms), dtype=bool)
    for constraint in atoms.constraints:
        if isinstance(constraint, FixAtoms):
            fixed_mask[constraint.get_indices()] = True
    return fixed_mask


def find_robust_elbow(distances: list[float], start_idx: int = 20) -> int:
    """Identify the elbow (knee) of an FPS distance curve.

    Determines an optimal number of samples by normalising the truncated curve
    and applying the Kneedle maximum-distance criterion.

    Parameters
    ----------
    distances : list of float
        Distances recorded during Farthest Point Sampling (FPS).
    start_idx : int, default=20
        Index from which to search for the elbow, skipping the initial sharp drop.

    Returns
    -------
    int
        Optimal number of samples (elbow index + 1).
    """
    # 1. Convert to numpy array for vector math
    y_full = np.array(distances)

    # 2. Safety Check
    if len(y_full) <= start_idx + 2:
        return len(y_full)

    # 3. Truncate the "Cliff"
    y_subset = y_full[start_idx:]
    x_subset = np.arange(start_idx, len(y_full))

    # 4. normalise Data
    x_norm = (x_subset - x_subset.min()) / (x_subset.max() - x_subset.min())
    y_norm = (y_subset - y_subset.min()) / (y_subset.max() - y_subset.min())

    # 5. Kneedle Algorithm
    line_vec = np.array([x_norm[-1] - x_norm[0], y_norm[-1] - y_norm[0]])
    vec_from_start = np.stack([x_norm - x_norm[0], y_norm - y_norm[0]], axis=1)
    line_len = np.linalg.norm(line_vec)

    if line_len == 0:
        return len(distances)

    vec_cross = np.cross(line_vec, vec_from_start)
    dist_to_line = np.abs(vec_cross) / line_len

    # 6. Find the index with the maximum distance
    elbow_idx_local = np.argmax(dist_to_line)

    # 7. Convert back to the original index
    n_optimal = start_idx + elbow_idx_local

    return n_optimal + 1


def time_str_to_seconds(time_str: str) -> int:
    """Convert a time string in ``HH:MM:SS`` format to seconds.

    Parameters
    ----------
    time_str : str
        Time string in format ``"HH:MM:SS"``.

    Returns
    -------
    int
        Total duration in seconds.
    """
    t = datetime.strptime(time_str, "%H:%M:%S").replace(tzinfo=timezone.utc)
    return t.hour * 3600 + t.minute * 60 + t.second


def prepare_remote(
    max_time: int | str,
    n_cores: int,
    num_inputs_per_queued_job: int,
    job_name: str,
    max_mem_tot: str = "32GB",
    env_vars: list[str] | None = None,
    pre_cmds: list[str] | None = None,
    post_cmds: list[str] | None = None,
    input_files: list[str] | None = None,
    output_files: list[str] | None = None,
    sys_name: str = "local",
) -> RemoteInfo:
    """Prepare a ``wfl`` ``RemoteInfo`` object for job submission.

    Parameters
    ----------
    max_time : int or str
        Maximum walltime for the job in seconds or ``"HH:MM:SS"`` format.
    n_cores : int
        Number of CPU cores to request.
    num_inputs_per_queued_job : int
        Number of inputs bundled per queued job.
    job_name : str
        Name of the submitted job.
    max_mem_tot : str, default="32GB"
        Total memory requested per job.
    env_vars : list of str or None, optional
        Environment variables to export for the job.
    pre_cmds : list of str or None, optional
        Shell commands to execute before the job.
    post_cmds : list of str or None, optional
        Shell commands to execute after the job.
    input_files : list of str or None, optional
        Input files to stage for the job.
    output_files : list of str or None, optional
        Output files to retrieve after the job.
    sys_name : str, default="local"
        System name as defined in ``expyre`` configuration.

    Returns
    -------
    wfl.autoparallelize.RemoteInfo
        Configured ``RemoteInfo`` instance.
    """
    if output_files is None:
        output_files = []
    if input_files is None:
        input_files = []
    if post_cmds is None:
        post_cmds = []
    if pre_cmds is None:
        pre_cmds = []
    if env_vars is None:
        env_vars = []
    return RemoteInfo(
        resources=Resources(
            max_time=max_time,
            num_cores=n_cores,
            max_mem_tot=max_mem_tot,
            partitions="work",
        ),
        sys_name=sys_name,
        num_inputs_per_queued_job=num_inputs_per_queued_job,
        job_name=job_name,
        input_files=input_files,
        output_files=output_files,
        pre_cmds=pre_cmds,
        post_cmds=post_cmds,
        env_vars=env_vars,
        exact_fit=False,
        partial_node=True,
        resubmit_killed_jobs=False,
        ignore_failed_jobs=True,
    )
