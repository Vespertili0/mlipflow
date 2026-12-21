from __future__ import annotations

from mlipflow.core.single_point import run_single_point
from mlipflow.strategies.dft import QECalculator


def run_qe_relaxation(
    in_file: str,
    out_file: str,
    basic_params: str,
    pseudopots: dict,
    pseudo_dir: str,
    ecut_eV: int = 450,
    kpts: tuple = (3, 3, 1),
    dipole: bool = False,
    dftd3: bool = True,
) -> None:
    """Run a geometry relaxation directly with Quantum ESPRESSO.

    Parameters
    ----------
    in_file : str
        Path to the input configuration file.
    out_file : str
        Path to the output configuration file.
    basic_params : str
        Path to the Quantum ESPRESSO base parameters JSON file.
    pseudopots : dict
        Mapping of element symbol to pseudopotential filename.
    pseudo_dir : str
        Directory containing pseudopotential files.
    ecut_eV : int, default=450
        Plane-wave energy cutoff in eV.
    kpts : tuple, default=(3, 3, 1)
        Monkhorst-Pack k-point grid.
    dipole : bool, default=False
        Whether to enable dipole correction.
    dftd3 : bool, default=True
        Whether to enable DFT-D3 dispersion correction.
    """
    dft = QECalculator(
        basic_params=basic_params, pseudopots=pseudopots, pseudo_dir=pseudo_dir
    )
    calculator = dft.get_calculator(
        job_name="QE_",
        ecut_eV=ecut_eV,
        kpts=kpts,
        calc_type="relax",
        dipole=dipole,
        dftd3=dftd3,
    )
    run_single_point(
        in_file=in_file,
        out_file=out_file,
        output_prefix="DFT_",
        calculator=calculator,
        remote_info=dft.remote_info,
    )
