from __future__ import annotations

import logging
import math
from abc import ABC, abstractmethod

import numpy as np
from wfl.autoparallelize import AutoparaInfo
from wfl.configset import ConfigSet, OutputSpec
from wfl.generate.neb import NEB as run_neb

from mlipflow.adapters.wflio import (
    DEFAULT_P90_DELTA,
    DEFAULT_PRIMARY_DELTA,
    ForceCheck,
    uq_key_to_delta_field,
)
from mlipflow.core.md_nvt import md as run_md
from mlipflow.core.relaxation_fire import optimise
from mlipflow.data.llpr import PerElementLLPR

logger = logging.getLogger(__name__)
#####################################################################


# Base Strategy class for structure generator approach
class StructureGenStrategy(ABC):
    """Abstract base class for structure generation strategies.

    Attributes
    ----------
    calc_prefix : str
        Short identifier prefix for the generation method (e.g. ``"md"``,
        ``"opt"``, ``"neb"``).
    params : dict
        Strategy-specific keyword arguments forwarded to the underlying generator.
    """

    def __init__(self) -> None:
        """Initialise the ``StructureGenStrategy``."""
        super().__init__()
        self.calc_prefix = "base"
        self.params = {}

    @abstractmethod
    def generate_new_structures(self):
        """Generate new atomic configurations using the configured strategy."""


def _validate_md_uq_bound(calculator, uq_key: str) -> None:
    """Fail fast when an MD uncertainty stop cannot be served by the calculator.

    Parameters
    ----------
    calculator : tuple or object
        Calculator recipe ``(class, args, kwargs)`` as built by ``MACEModel.get_calculator``.
    uq_key : str
        ``atoms.info`` key the abort criterion reads; mapped to ``p90_delta`` or
        ``primary_delta`` via [`uq_key_to_delta_field`][mlipflow.adapters.wflio.uq_key_to_delta_field].

    Raises
    ------
    ValueError
        If UQ is disabled/absent, ``uq_key`` is unsupported, or the artefact lacks
        the required calibrated delta.
    """
    if not (isinstance(calculator, tuple | list) and len(calculator) == 3):
        return
    kwargs = calculator[2] if isinstance(calculator[2], dict) else {}
    if "uq_file" not in kwargs and "compute_uq" not in kwargs:
        return
    uq_file = kwargs.get("uq_file")
    if not kwargs.get("compute_uq", True) or uq_file is None:
        raise ValueError(
            f"MD uncertainty stop requested (uq_key={uq_key!r}) but the calculator "
            "does not compute UQ (needs compute_uq=True and a calibrated uq_file)."
        )
    # Mirror MACELLPRCalculator defaults when keywords are omitted; an explicit
    delta_key = uq_key_to_delta_field(uq_key)
    default_delta = (
        DEFAULT_P90_DELTA if delta_key == "p90_delta" else DEFAULT_PRIMARY_DELTA
    )
    delta = kwargs.get(delta_key, default_delta)
    if delta is None:
        hint = (
            " Consider uq_key='MACE_max_uq' (primary bound)."
            if delta_key == "p90_delta"
            else ""
        )
        raise ValueError(
            f"MD uncertainty key {uq_key!r} requires a delta that the calculator "
            f"does not define.{hint}"
        )
    llpr = PerElementLLPR.load(uq_file, device="cpu")
    try:
        llpr.get_calibration(delta)
    except KeyError as exc:
        hint = (
            " Consider uq_key='MACE_max_uq' (primary bound)."
            if delta_key == "p90_delta"
            else ""
        )
        raise ValueError(
            f"MD uncertainty key {uq_key!r} needs calibration delta={delta}, which is "
            f"absent from {uq_file!r}. Set uq_key to a calibrated bound or recalibrate."
            f"{hint}"
        ) from exc


# Strategy using MD as generator
class MDGen(StructureGenStrategy):
    """Molecular dynamics structure generation strategy using NVT MD.

    Attributes
    ----------
    uncertainty_thrs : float
        Maximum allowed absolute force component (eV/A) before aborting MD.
    n_failed_steps : int
        Consecutive failed steps required to trigger an MD abort.
    uq_threshold : float or None
        Optional maximum allowed calibrated LLPR uncertainty bound (eV/A).
    uq_key : str
        ``atoms.info`` key read for LLPR uncertainty gating.
    params : dict
        Keyword arguments forwarded to ``mlipflow.core.md_nvt.md``.
    calc_prefix : str
        Always ``"md"``.
    """

    def __init__(
        self,
        uncertainty_thrs,
        n_failed_steps=10,
        params=None,
        uq_threshold: float | None = None,
        uq_key: str = "MACE_max_uq_p90",
    ) -> None:
        """Initialise the ``MDGen`` strategy.

        Parameters
        ----------
        uncertainty_thrs : float
            Maximum allowed absolute force component (eV/A) for abort checking.
        n_failed_steps : int, default=10
            Number of consecutive failed steps required to abort an MD trajectory.
        params : dict or None, optional
            MD parameters forwarded to ``md`` (defaults to ``steps=500``, ``dt=1``,
            ``temperature=300.0``, ``traj_step_interval=1``).
        uq_threshold : float or None, optional
            Optional maximum allowed calibrated LLPR worst-atom bound (eV/A).
        uq_key : str, default="MACE_max_uq_p90"
            ``atoms.info`` key checked when ``uq_threshold`` is set.
        """
        if params is None:
            params = {
                "steps": 500,
                "dt": 1,
                "temperature": 300.0,
                "traj_step_interval": 1,
            }
        super().__init__()
        self.uncertainty_thrs = uncertainty_thrs
        self.n_failed_steps = n_failed_steps
        self.uq_threshold = uq_threshold
        self.uq_key = uq_key
        self.params = params
        self.calc_prefix = "md"

    def generate_new_structures(
        self,
        in_file,
        out_file,
        calculator,
        traj_select_after_func=None,
        remote_info=None,
    ) -> None:
        """Generate new configurations via ``mlipflow.core.md_nvt.md``.

        Parameters
        ----------
        in_file : str or list of Atoms or ConfigSet
            Input starting configurations for MD trajectories.
        out_file : str or OutputSpec
            Output destination for sampled trajectory configurations.
        calculator : tuple or Calculator
            ASE calculator or pickle-safe ``(cls, args, kwargs)`` recipe.
        traj_select_after_func : callable or None, optional
            Optional callback applied to each completed trajectory to select frames.
        remote_info : RemoteInfo or None, optional
            Optional ``wfl`` remote execution configuration.

        Raises
        ------
        ValueError
            If ``uq_threshold`` is set but the calculator cannot supply ``uq_key``.
        """
        in_config = ConfigSet(in_file)
        out_config = OutputSpec(out_file)
        rng = np.random.default_rng(1)
        total_inputs = len(list(in_config))

        # running MD
        if self.uq_threshold is not None:
            _validate_md_uq_bound(calculator, self.uq_key)
        abort_check = ForceCheck(
            threshold=self.uncertainty_thrs,
            n_failed_steps=self.n_failed_steps,
            uq_threshold=self.uq_threshold,
            uq_key=self.uq_key,
        )

        if remote_info is None:
            run_md(
                inputs=in_config,
                outputs=out_config,
                calculator=calculator,
                rng=rng,
                traj_select_after_func=traj_select_after_func,
                abort_check=abort_check,
                **self.params,
            )

        elif remote_info:
            requested_cores = remote_info.resources.n[0]
            chunk_size = math.ceil(total_inputs / requested_cores)

            run_md(
                inputs=in_config,
                outputs=out_config,
                calculator=calculator,
                rng=rng,
                traj_select_after_func=traj_select_after_func,
                abort_check=abort_check,
                autopara_info=AutoparaInfo(
                    remote_info=remote_info,
                    num_inputs_per_python_subprocess=chunk_size,
                    num_python_subprocesses=requested_cores,
                ),
                **self.params,
            )


# Strategy using optimisation as generator
class OPTGen(StructureGenStrategy):
    """Geometry optimisation structure generation strategy using ASE FIRE.

    Attributes
    ----------
    traj_subselect : str or None
        Rule passed to ``subselect_from_traj`` (e.g. ``"last"`` or ``"last_converged"``).
    params : dict
        Keyword arguments forwarded to ``mlipflow.core.relaxation_fire.optimise``.
    calc_prefix : str
        Always ``"opt"``.
    """

    def __init__(self, traj_subselect="last", params=None) -> None:
        """Initialise the ``OPTGen`` strategy.

        Parameters
        ----------
        traj_subselect : str or None, default="last"
            Sub-selection rule applied to each optimisation trajectory.
        params : dict or None, optional
            Optimisation parameters forwarded to ``optimise`` (defaults to
            ``fmax=0.005``, ``steps=250``).
        """
        if params is None:
            params = {"fmax": 0.005, "steps": 250}
        super().__init__()
        self.traj_subselect = traj_subselect
        self.params = params
        self.calc_prefix = "opt"

    def generate_new_structures(
        self, in_file, out_file, calculator, remote_info=None
    ) -> None:
        """Relax input configurations via ``mlipflow.core.relaxation_fire.optimise``.

        Any constraints (such as fixed slab atoms) must already be attached to the
        input structures.

        Parameters
        ----------
        in_file : str or list of Atoms or ConfigSet
            Configurations to be relaxed.
        out_file : str or OutputSpec
            Destination file in which the relaxation trajectories are stored.
        calculator : tuple or Calculator
            ASE calculator or pickle-safe ``(cls, args, kwargs)`` recipe.
        remote_info : RemoteInfo or None, optional
            Optional ``wfl`` remote execution configuration.
        """
        in_config = ConfigSet(in_file)
        out_config = OutputSpec(out_file)
        total_inputs = len(list(in_config))

        if remote_info is None:
            optimise(
                inputs=in_config,
                outputs=out_config,
                calculator=calculator,
                traj_subselect=self.traj_subselect,
                **self.params,
            )

        elif remote_info:
            requested_cores = remote_info.resources.n[0]
            chunk_size = math.ceil(total_inputs / requested_cores)

            optimise(
                inputs=in_config,
                outputs=out_config,
                calculator=calculator,
                traj_subselect=self.traj_subselect,
                autopara_info=AutoparaInfo(
                    remote_info=remote_info,
                    num_inputs_per_python_subprocess=chunk_size,
                    num_python_subprocesses=requested_cores,
                ),
                **self.params,
            )


# Strategy using CI-NEB as generator
class NEBGen(StructureGenStrategy):
    """Climbing-Image Nudged Elastic Band (CI-NEB) structure generation strategy.

    Attributes
    ----------
    traj_subselect : str or None
        Rule for sub-selecting configurations from each NEB trajectory.
    params : dict
        Keyword arguments forwarded to ``wfl.generate.neb.NEB``.
    n_images : int
        Number of frames per band when grouping flat input sequences.
    calc_prefix : str
        Always ``"neb"``.
    """

    def __init__(self, traj_subselect="last", params=None, n_images=9) -> None:
        """Initialise the ``NEBGen`` strategy.

        Parameters
        ----------
        traj_subselect : str or None, default="last"
            Sub-selection rule applied to each NEB trajectory.
        params : dict or None, optional
            NEB parameters forwarded to ``wfl.generate.neb.NEB`` (defaults to
            ``fmax=0.05``, ``steps=250``).
        n_images : int, default=9
            Number of images per NEB band in the flattened input sequence.
        """
        if params is None:
            params = {"fmax": 0.05, "steps": 250}
        super().__init__()
        self.traj_subselect = traj_subselect
        self.params = params
        self.n_images = n_images
        self.calc_prefix = "neb"

    def generate_new_structures(
        self, in_file, out_file, calculator, remote_info=None
    ) -> None:
        """Generate new configurations via ``wfl.generate.neb.NEB``.

        Parameters
        ----------
        in_file : str or list of Atoms or ConfigSet
            Flattened sequence of NEB band frames, grouped in chunks of ``self.n_images``.
        out_file : str or OutputSpec
            Destination file in which the NEB relaxation trajectories are stored.
        calculator : tuple or Calculator
            ASE calculator or pickle-safe ``(cls, args, kwargs)`` recipe.
        remote_info : RemoteInfo or None, optional
            Optional ``wfl`` remote execution configuration.
        """
        in_config = list(ConfigSet(in_file))
        n_configs = len(in_config)
        neb_sets = [
            in_config[i : i + self.n_images] for i in range(0, n_configs, self.n_images)
        ]
        out_config = OutputSpec(out_file)

        if remote_info is None:
            run_neb(
                inputs=neb_sets,
                outputs=out_config,
                calculator=calculator,
                traj_subselect=self.traj_subselect,
                **self.params,
            )

        elif remote_info:
            requested_cores = remote_info.resources.n[0]
            chunk_size = math.ceil(len(neb_sets) / requested_cores)

            run_neb(
                inputs=neb_sets,
                outputs=out_config,
                calculator=calculator,
                traj_subselect=self.traj_subselect,
                autopara_info=AutoparaInfo(
                    remote_info=remote_info,
                    num_inputs_per_python_subprocess=chunk_size,
                    num_python_subprocesses=requested_cores,
                ),
                **self.params,
            )
