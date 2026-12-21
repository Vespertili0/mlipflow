from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path

from ase.calculators.emt import EMT
from ase.calculators.espresso import EspressoProfile
from wfl.calculators.espresso import Espresso

from mlipflow.utils import prepare_remote, time_str_to_seconds

#####################################################################


# Base Strategy class for QChem method
class QChemStrategy(ABC):
    """Abstract base class for Quantum Chemistry strategies.

    Attributes
    ----------
    qe_prefix : str
        Prefix for Quantum ESPRESSO calculation properties.
    """

    def __init__(self) -> None:
        """Initialise the ``QChemStrategy``."""
        self.qe_prefix = "DFT_"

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
            Tuple of ``(calculator_class, args, kwargs)``.
        """


# EMT strategy class for debugging
class EMTCalc(QChemStrategy):
    """EMT strategy class for debugging and testing."""

    def __init__(self) -> None:
        """Initialise the ``EMTCalc`` strategy."""
        super().__init__()
        self.remote_info = None

    def get_calculator(self, job_name: str, **kwargs) -> tuple:
        """Return the EMT calculator configuration tuple.

        Parameters
        ----------
        job_name : str
            Name of the job (unused).
        **kwargs : Any
            Additional keyword arguments forwarded to ``EMT`` to match the
            ``QECalculator`` signature.

        Returns
        -------
        tuple
            Tuple of ``(EMT, None, kwargs_dict)``.
        """
        _ = job_name
        emt_kwargs = {"fixed_cutoff": True, **kwargs}
        return (EMT, None, emt_kwargs)


# Quantum Espresso DFT-strategy class
class QECalculator(QChemStrategy):
    """Quantum ESPRESSO DFT-strategy class.

    Attributes
    ----------
    basic_params : str
        Path to the basic parameters JSON file.
    pseudo_dir : str
        Directory containing pseudopotential files.
    pseudopotentials : dict
        Mapping of element symbol to pseudopotential filename.
    """

    def __init__(self, basic_params: str, pseudopots: dict, pseudo_dir: str) -> None:
        """Initialise the ``QECalculator``.

        Parameters
        ----------
        basic_params : str
            Path to the basic parameters JSON file.
        pseudopots : dict
            Mapping of chemical element symbol to pseudopotential filename.
        pseudo_dir : str
            Directory containing pseudopotential files.
        """
        super().__init__()
        self.basic_params = basic_params
        self.pseudo_dir = pseudo_dir
        self.pseudopotentials = pseudopots
        self.ecut_eV = None
        self.kpts = None
        self.calc_type = None
        self.dipole = None
        self.dftd3 = None
        self.spin = None

    def get_calculator(
        self,
        job_name: str,
        ecut_eV: int = 450,
        kpts: tuple = (3, 3, 1),
        calc_type: str = "scf",
        dipole: bool = False,
        dftd3: bool = False,
        spin: bool = False,
        num_inputs_per_queued_job: int = 2,
    ) -> tuple:
        """Return the Quantum ESPRESSO calculator configuration tuple.

        Parameters
        ----------
        job_name : str
            Name of the job.
        ecut_eV : int, default=450
            Energy cutoff in eV.
        kpts : tuple, default=(3, 3, 1)
            Monkhorst-Pack k-point grid.
        calc_type : str, default="scf"
            Type of calculation (``"scf"`` or ``"relax"``).
        dipole : bool, default=False
            Whether to include dipole correction.
        dftd3 : bool, default=False
            Whether to include DFT-D3 dispersion correction.
        spin : bool, default=False
            Whether to include spin polarisation.
        num_inputs_per_queued_job : int, default=2
            Number of inputs per queued remote job.

        Returns
        -------
        tuple
            Tuple of ``(Espresso, [], kwargs_dict)``.
        """
        self.ecut_eV = ecut_eV
        self.kpts = kpts
        self.calc_type = calc_type
        self.dipole = dipole
        self.dftd3 = dftd3
        self.spin = spin

        # prepare remote settings based on calculation type
        assert self.calc_type in ["scf", "relax"], (
            f"Unknown calculation type: {self.calc_type}"
        )
        remote_settings = {
            "scf": {
                "max_time": "02:00:00" if self.spin else "01:25:00",
                "n_cores": 48 if self.spin else 32,
                "num_inputs_per_queued_job": 1
                if self.spin
                else num_inputs_per_queued_job,
                "job_name": job_name,
                "sys_name": "local_qe",
            },
            "relax": {
                "max_time": "06:25:00",
                "n_cores": 32,
                "num_inputs_per_queued_job": 1,
                "job_name": job_name,
                "sys_name": "local_qe",
            },
        }
        self.remote_info = prepare_remote(**remote_settings[self.calc_type])
        self.max_time_sec = time_str_to_seconds(
            remote_settings[self.calc_type]["max_time"]
        )
        self.max_time_sec += 300  # add 5 minutes buffer

        # prepare input-data for QE
        input_data = self._prepare_params()
        assert input_data, "parameters for QE missing"

        # update calculation type
        input_data["control"]["calculation"] = self.calc_type

        if self.calc_type == "scf":
            for para in ["nstep", "etot_conv_thr", "forc_conv_thr"]:
                input_data["control"].pop(para)

        # modify default-input removing Dipole or D3-correction
        if not self.dipole:
            dipole_paras = {
                "system": ["eamp", "edir", "emaxpos", "eopreg"],
                "control": ["dipfield", "tefield"],
            }
            for key in dipole_paras:
                for para in dipole_paras.get(key):
                    input_data[key].pop(para)

        if not self.dftd3:
            dftd3_paras = {"system": ["dftd3_version", "vdw_corr"]}
            for key in dftd3_paras:
                for para in dftd3_paras.get(key):
                    input_data[key].pop(para)

        if self.spin:
            input_data["system"].update(
                {
                    "nbnd": 628,
                    "nspin": 2,
                    "starting_magnetization(1)": 0.263,  # for Cu
                }
            )

        # set up ase-related QE-calculator
        profile = EspressoProfile(command="srun pw.x", pseudo_dir=self.pseudo_dir)

        return (
            Espresso,
            [],
            {
                "keep_files": None,
                "rundir_prefix": "QE_",
                "profile": profile,
                "input_data": input_data,
                "pseudopotentials": self.pseudopotentials,
                "kpts": self.kpts,
            },
        )

    def _prepare_params(self, level: str = "fine") -> dict:
        """Prepare input-file parameters for Quantum ESPRESSO ``pw.x``.

        Uses hardcoded values for SSSP-efficiency pseudopotentials.

        Parameters
        ----------
        level : str, default="fine"
            Precision level (``"fine"`` or ``"normal"``).

        Returns
        -------
        dict
            Dictionary of Quantum ESPRESSO input parameters.
        """
        # ecut_Ry = self.ecut_eV * units.eV / units.Ry

        if level == "fine":
            conv_thr = 7.4e-9  # 60 * 2e-10
            ecut_Ry = 64.97
            # kps = 0.2
            # kpts = None
            degauss = 0.00735  # 1.47e-02

        with Path(self.basic_params).open() as f:
            qe_params = json.loads(f.read())

        qe_params["control"].update(
            {
                "outdir": "./files",
                "pseudo_dir": self.pseudo_dir,
                "max_seconds": self.max_time_sec,
            }
        )

        qe_params["system"].update(
            {
                "degauss": degauss,
                "ecutwfc": round(ecut_Ry, 2),
                "ecutrho": round(ecut_Ry * 8, 2),
            }
        )

        qe_params["electrons"].update({"conv_thr": conv_thr})

        return qe_params
