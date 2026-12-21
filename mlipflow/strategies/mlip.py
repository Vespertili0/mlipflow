from __future__ import annotations

import itertools
import json
import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING

from mace.calculators import MACECalculator
from quippy.potential import Potential
from universalSOAP import SOAP_hypers
from wfl.configset import ConfigSet
from wfl.fit.gap.multistage import fit as multi_gap_fit
from wfl.fit.mace import fit as mace_fit

from mlipflow.adapters.wflio import GAPCalc, MACELLPRCalculator
from mlipflow.utils import prepare_remote

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy as np

logger = logging.getLogger(__name__)

#####################################################################


# Base Strategy class for MLIP approach
class MLIPStrategy(ABC):
    """Base class for MLIP strategy classes in ``mlipflow``.

    Attributes
    ----------
    mlip_name : str
        Name of the MLIP.
    run_mode : str
        Run mode (``"local"`` or ``"remote"``).
    """

    def __init__(self, mlip_name: str, run_mode: str) -> None:
        """Initialise the ``MLIPStrategy``.

        Parameters
        ----------
        mlip_name : str
            Name of the MLIP.
        run_mode : str
            Run mode. Must be ``"local"`` or ``"remote"``.
        """
        assert run_mode in ["local", "remote"], 'run_mode is "local" or "remote"'
        self.run_mode = run_mode
        self.mlip_name = mlip_name
        self.remote_info = None

    def set_model_name(self, mlip_name: str) -> None:
        """Update the model name for this MLIP strategy.

        Parameters
        ----------
        mlip_name : str
            New model name identifier.
        """
        self.mlip_name = mlip_name

    @abstractmethod
    def get_calculator(self, job_name: str) -> tuple:
        """Return the calculator configuration tuple.

        Parameters
        ----------
        job_name : str
            Name of the job.

        Returns
        -------
        tuple
            Calculator configuration tuple ``(cls, args, kwargs)``.
        """

    @abstractmethod
    def fit_new_model(self, in_file: str, model_name: str, run_dir: str) -> None:
        """Fit a new MLIP model.

        Parameters
        ----------
        in_file : str
            Input file path.
        model_name : str
            Name of the model.
        run_dir : str
            Run directory.
        """


# MACE strategy class
class MACEModel(MLIPStrategy):
    """MACE strategy class defining the MACE interface for ``mlipflow``.

    Attributes
    ----------
    model_file : str
        File name of the MACE model.
    uq_file : str or None
        File name of the serialised LLPR uncertainty artefact associated with this model.
    run_mode : str
        ``"local"`` or ``"remote"``. If ``"local"``, the MACE model runs in the
        current job; if ``"remote"``, it is submitted via a ``wfl`` ``RemoteInfo`` object.
    """

    def __init__(
        self,
        mlip_name: str,
        mace_config: str | None = None,
        run_mode: str = "remote",
        uq_file: str | None = None,
    ) -> None:
        """Initialise the ``MACEModel``.

        Parameters
        ----------
        mlip_name : str
            Name of the MLIP.
        mace_config : str or None, optional
            Path to MACE configuration file. Defaults to ``None``.
        run_mode : str, optional
            Run mode (``"local"`` or ``"remote"``). Defaults to ``"remote"``.
        uq_file : str or None, optional
            Path to the serialised UQ artefact. Defaults to ``f"{mlip_name}_llpr.pt"``.
        """
        super().__init__(run_mode=run_mode, mlip_name=mlip_name)
        self.mlip_prefix = "MACE_"
        self.d3_prefix = "MACED3_"
        self.mace_config = mace_config
        self.model_file = f"{mlip_name}.model"
        self.uq_file: str | None = (
            uq_file if uq_file is not None else f"{mlip_name}_llpr.pt"
        )

    def active_prefix(
        self, dispersion: bool = True, record_raw_mace: bool = True
    ) -> str:
        """Return the effective output prefix for the active PES.

        Parameters
        ----------
        dispersion : bool, default=True
            Whether DFT-D3 dispersion is enabled.
        record_raw_mace : bool, default=True
            Whether raw dispersion-free ``MACE_*`` properties are recorded alongside
            dispersion-corrected ``MACED3_*`` properties.

        Returns
        -------
        str
            ``"MACED3_"`` when both flags are ``True``, otherwise ``"MACE_"``.
        """
        if dispersion and record_raw_mace:
            return self.d3_prefix
        return self.mlip_prefix

    def set_model_name(self, mlip_name: str, uq_file: str | None = None) -> None:
        """Update model name and synchronise ``model_file`` and ``uq_file``.

        Parameters
        ----------
        mlip_name : str
            New model name identifier (e.g. ``"model_v1"``).
        uq_file : str or None, optional
            Explicit UQ artefact path. If ``None``, defaults to ``f"{mlip_name}_llpr.pt"``.
        """
        self.mlip_name = mlip_name
        self.model_file = f"{mlip_name}.model"
        self.uq_file = uq_file if uq_file is not None else f"{mlip_name}_llpr.pt"

    def get_calculator(
        self,
        job_name: str,
        dispersion: bool = True,
        dtype: str = "float32",
        device: str = "cpu",
        n_cores: int = 1,
        max_time: str = "00:10:00",
        num_inputs_per_queued_job: int = 4,
        max_mem_tot: str = "12GB",
        uq_file: str | Path | None = None,
        atom_indices: slice | Sequence[int] | np.ndarray | None = None,
        exclude_fixed: bool = True,
        compute_uq: bool = True,
        primary_delta: float = 0.50,
        p90_delta: float | None = 0.10,
        record_raw_mace: bool = True,
    ) -> tuple:
        """Return a pickle-safe calculator recipe ``(cls, args, kwargs)``.

        Creates ``self.remote_info`` when ``self.run_mode == "remote"``. Uses
        [`MACELLPRCalculator`][mlipflow.adapters.wflio.MACELLPRCalculator] with resolved
        absolute paths whenever inline LLPR UQ is active (``compute_uq=True`` and a
        non-empty ``.pt`` artefact exists) or ``dispersion=True`` (avoiding unpicklable
        live ``SumCalculator`` objects in remote ``expyre`` workers).

        Parameters
        ----------
        job_name : str
            Name of the job.
        dispersion : bool, default=True
            Whether to include BJ-damped DFT-D3 dispersion.
        dtype : str, default="float32"
            Calculator floating-point precision (``"float32"`` or ``"float64"``).
        device : str, default="cpu"
            PyTorch device for calculator execution.
        n_cores : int, default=1
            Number of cores for remote jobs.
        max_time : str, default="00:10:00"
            Maximum walltime for remote jobs.
        num_inputs_per_queued_job : int, default=4
            Number of inputs per queued remote job.
        max_mem_tot : str, default="12GB"
            Total memory requested for remote jobs.
        uq_file : str or Path or None, optional
            Explicit path to a serialised ``PerElementLLPR`` ``.pt`` artefact.
            Defaults to ``self.uq_file``.
        atom_indices : slice or Sequence of int or np.ndarray, optional
            Optional active atom indices for inline LLPR scoring.
        exclude_fixed : bool, default=True
            If ``True``, excludes ASE ``FixAtoms`` constrained atoms from LLPR scoring.
        compute_uq : bool, default=True
            If ``True`` (and a valid ``.pt`` exists), enable inline LLPR UQ evaluation.
        primary_delta : float, default=0.50
            Miscoverage level for ``MACE_atom_uq`` / ``MACE_max_uq``.
        p90_delta : float or None, default=0.10
            Optional secondary miscoverage level for ``MACE_max_uq_p90``.
        record_raw_mace : bool, default=True
            If ``True`` and ``dispersion=True``, record dispersion-free ``MACE_*``
            alongside dispersion-corrected ``MACED3_*`` in a single pass.

        Returns
        -------
        tuple
            Pickle-safe ``(calculator_cls, args, kwargs)`` recipe.
        """
        if self.run_mode == "local":
            self.remote_info = None

        elif self.run_mode == "remote":
            self.remote_info = prepare_remote(
                max_time=max_time,
                n_cores=n_cores,
                num_inputs_per_queued_job=num_inputs_per_queued_job,
                job_name=job_name,
                max_mem_tot=max_mem_tot,
                sys_name="local_mace",
                pre_cmds=[
                    "export OMP_NUM_THREADS=1",
                    "export MKL_NUM_THREADS=1",
                    "export OPENBLAS_NUM_THREADS=1",
                ],
            )

        resolved_model = str(Path(self.model_file).resolve())
        uq_candidate = uq_file if uq_file is not None else self.uq_file
        has_valid_uq = bool(
            compute_uq
            and uq_candidate is not None
            and Path(uq_candidate).exists()
            and Path(uq_candidate).stat().st_size > 0
        )

        if compute_uq and not has_valid_uq:
            if uq_candidate is None:
                logger.warning(
                    "Inline LLPR UQ requested (compute_uq=True) but no uq_file is "
                    "configured; falling back to compute_uq=False."
                )
            else:
                logger.warning(
                    "Calibrated LLPR artefact not found or empty at %r (resolved: %s); "
                    "falling back to compute_uq=False.",
                    str(uq_candidate),
                    Path(uq_candidate).resolve(),
                )

        if has_valid_uq:
            return (
                MACELLPRCalculator,
                [],
                {
                    "model_paths": resolved_model,
                    "uq_file": str(Path(uq_candidate).resolve()),
                    "dispersion": dispersion,
                    "dtype": dtype,
                    "device": device,
                    "atom_indices": atom_indices,
                    "exclude_fixed": exclude_fixed,
                    "prefix": self.mlip_prefix,
                    "d3_prefix": self.d3_prefix,
                    "record_raw_mace": record_raw_mace,
                    "primary_delta": primary_delta,
                    "p90_delta": p90_delta,
                    "compute_uq": True,
                },
            )

        if dispersion:
            return (
                MACELLPRCalculator,
                [],
                {
                    "model_paths": resolved_model,
                    "uq_file": None,
                    "dispersion": True,
                    "dtype": dtype,
                    "device": device,
                    "atom_indices": atom_indices,
                    "exclude_fixed": exclude_fixed,
                    "prefix": self.mlip_prefix,
                    "d3_prefix": self.d3_prefix,
                    "record_raw_mace": record_raw_mace,
                    "primary_delta": primary_delta,
                    "p90_delta": p90_delta,
                    "compute_uq": False,
                },
            )

        return (
            MACECalculator,
            [],
            {"model_paths": resolved_model, "device": device, "default_dtype": dtype},
        )

    def fit_new_model(
        self,
        in_file: str,
        test_configs: str,
        ref_property_prefix: str = "DFT_",
        seed: int = 123,
        restart: bool = False,
        n_cores: int = 64,
        max_time: str = "10:00:00",
    ) -> None:
        """Run ``wfl.fit.mace.fit`` to train or refine a MACE model.

        Parameters
        ----------
        in_file : str
            Path to file containing the input configurations for the MACE fit.
        test_configs : str
            Path to file containing the held-out test configurations.
        ref_property_prefix : str, default="DFT_"
            Prefix for reference energy and force properties.
        seed : int, default=123
            Random seed forwarded to MACE training.
        restart : bool, default=False
            Whether to restart from the latest checkpoint.
        n_cores : int, default=64
            Number of CPU cores requested for the remote training job.
        max_time : str, default="10:00:00"
            Maximum walltime for the remote training job.
        """
        # load MACE fitting parameters from JSON file
        with Path(self.mace_config).open() as param_json:
            mace_params = json.load(param_json)

        # set random seed and restart option
        mace_params["seed"] = seed
        if restart:
            mace_params["restart_latest"] = None

        # run the MACE fitting
        mace_fit(
            fitting_configs=ConfigSet(in_file),
            test_configs=ConfigSet(test_configs),
            mace_name=self.mlip_name,
            mace_fit_params=mace_params,
            ref_property_prefix=ref_property_prefix,
            remote_info=prepare_remote(
                max_time=max_time,
                n_cores=n_cores,
                num_inputs_per_queued_job=1,
                job_name="MACEfit",
                sys_name="local_mace",
            ),
        )


# GAP strategy class
class GAPModel(MLIPStrategy):
    """GAP strategy class defining the GAP interface for ``mlipflow``.

    Attributes
    ----------
    mlip_file : str
        File name of the GAP model.
    run_mode : str
        ``"local"`` or ``"remote"``. If ``"local"``, the GAP model runs in the
        current job; if ``"remote"``, it is submitted via a ``wfl`` ``RemoteInfo`` object.
    """

    def __init__(self, mlip_file: str, run_mode: str = "remote") -> None:
        """Initialise the ``GAPModel``.

        Parameters
        ----------
        mlip_file : str
            File name of the GAP model.
        run_mode : str, default="remote"
            Run mode (``"local"`` or ``"remote"``).
        """
        super().__init__(run_mode=run_mode, mlip_name=mlip_file)
        self.mlip_file = mlip_file
        self.mlip_prefix = "GAP"

        # defining GAP-specific variables
        self.Zs = [1, 6, 8, 29]
        self.length_scales = {
            1: {
                "bond_len": [1.2, "NB VASP auto_length_scale"],
                "min_bond_len": [0.75, "NB VASP auto_length_scale"],
                "other links": {},
                "vol_per_atom": [3.4, "NB VASP auto_length_scale"],
            },
            6: {
                "bond_len": [1.4, "NB VASP auto_length_scale"],
                "min_bond_len": [1.3, "NB VASP auto_length_scale"],
                "other links": {},
                "vol_per_atom": [5.7, "NB VASP auto_length_scale"],
            },
            8: {
                "bond_len": [1.7, "NB VASP auto_length_scale"],
                "min_bond_len": [1.2, "NB VASP auto_length_scale"],
                "other links": {},
                "vol_per_atom": [11, "NB VASP auto_length_scale"],
            },
            29: {
                "bond_len": [2.6, "NB VASP auto_length_scale"],
                "min_bond_len": [2.2, "NB VASP auto_length_scale"],
                "other links": {},
                "vol_per_atom": [12, "NB VASP auto_length_scale"],
            },
        }

    def get_calculator(self, job_name: str) -> tuple:
        """Return the GAP calculator configuration tuple.

        Parameters
        ----------
        job_name : str
            Name of the job.

        Returns
        -------
        tuple
            Calculator configuration tuple ``(cls, args, kwargs)``.
        """
        if self.run_mode == "local":
            calculator = (
                Potential,
                [],
                {"param_filename": self.mlip_file, "calc_args": "local_gap_variance"},
            )
            self.remote_info = None

        elif self.run_mode == "remote":
            calculator = (
                GAPCalc,
                [],
                {
                    "keep_files": None,
                    "rundir_prefix": "GAP_",
                    "param_filename": str(Path(self.mlip_file).resolve()),
                    "calc_args": "local_gap_variance",
                },
            )

            self.remote_info = prepare_remote(
                max_time="02:00:00",
                n_cores=1,
                num_inputs_per_queued_job=5,
                job_name=job_name,
                pre_cmds=["export OMP_NUM_THREADS=1"],
            )

        return calculator

    def fit_new_model(self, in_file: str, model_name: str, run_dir: str) -> None:
        """Run ``wfl.fit.gap.multistage.fit`` to train a GAP model.

        Parameters
        ----------
        in_file : str
            Path to file containing the input configurations for the GAP fit.
        model_name : str
            File name of the written GAP model.
        run_dir : str
            Name of the directory in which the GAP files will be written.
        """
        in_config = ConfigSet(in_file)

        gap_params = self._get_multistage_params()
        multi_gap_fit(
            fitting_configs=in_config,
            GAP_name=model_name,
            params=gap_params,
            run_dir=run_dir,
            ref_property_prefix="DFT_",
        )
        return

    def _get_multistage_params(self, stage_list: list[str] | None = None) -> dict:
        """Build multistage GAP fitting parameters.

        Parameters
        ----------
        stage_list : list of str or None, optional
            List of descriptor stages to include. Defaults to ``["2B", "SOAP"]``.

        Returns
        -------
        dict
            Multistage parameters dictionary with ``"stages"`` and ``"gap_params"``.
        """
        # default settings for Two-Body
        if stage_list is None:
            stage_list = ["2B", "SOAP"]
        atom_list = list(itertools.combinations_with_replacement(self.Zs, 2))
        desc_2B = {"distance_Nb": True, "order": 2, "cutoff": 5.0}
        fit_2B = {
            "n_sparse": 50,
            "theta_uniform": 1.0,
            "covariance_type": "ard_se",
            "sparse_method": "uniform",
        }

        # default settings for Many-body SOAPs
        hypers = SOAP_hypers(
            Zs=self.Zs,
            length_scales=self.length_scales,
            spacing=1.5,
            no_extra_inner=True,
            no_extra_outer=True,
        )
        desc_MB = {"soap": True, "n_max": 9, "l_max": 3}
        fit_MB = {
            "zeta": 4,
            "covariance_type": "dot_product",
            "sparse_method": "CUR_POINTS",
        }

        stages = []
        for stage in stage_list:
            stage_dict = {"error_scale_factor": 1.0 if "SOAP" in stage else 10.0}
            stage_desc = []
            # prepare Two-Body
            if "2B" in stage:
                for pair in atom_list:
                    pair_dict = {}
                    basic_2B = desc_2B.copy()
                    add_2B = {"Z": [pair[0], pair[1]]}
                    basic_2B.update(add_2B)
                    pair_dict.update({"descriptor": basic_2B})
                    pair_dict.update({"fit": fit_2B, "add_species": False})
                    stage_desc.append(pair_dict)

            # prepare Many-Body SOAPs
            if "SOAP" in stage:
                for Z in self.Zs:
                    Z_dict = {}
                    basic_SOAP = desc_MB.copy()
                    basic_SOAP.update(hypers[Z][0])
                    basic_SOAP.update(
                        {"n_species": len(self.Zs), "Z": Z}
                    )  # 'delta': 0.03,
                    basic_SOAP.update({"species_Z": self.Zs})
                    Z_dict.update({"descriptor": basic_SOAP})

                    fit_SOAP = fit_MB.copy()
                    fit_SOAP.update(
                        {"n_sparse": 100 if Z != 29 else 50}
                    )  # !!! DEBUGGING
                    Z_dict.update({"fit": fit_SOAP})
                    Z_dict.update({"add_species": False})
                    stage_desc.append(Z_dict)

            stage_dict.update({"descriptors": stage_desc})
            stages.append(stage_dict)

        params_dict = {
            "default_sigma": [0.001, 0.01, 0.0, 0.0],
            "sparse_jitter": 1e-08,
            "do_copy_at_file": False,
            "sparse_separate_file": False,
            "energy_parameter_name": "DFT_energy",
            "force_parameter_name": "DFT_forces",
        }

        return {"stages": stages, "gap_params": params_dict}
