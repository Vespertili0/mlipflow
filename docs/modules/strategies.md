# Strategies (`mlipflow.strategies`)

The strategies layer decouples `mlipflow` workflows from specific simulation engines and structure-sampling algorithms. Concrete implementations share three abstract interfaces: `MLIPStrategy` (`MACEModel`, `GAPModel`) supplies pickle-safe calculator recipes and training routines, `QChemStrategy` (`QECalculator`, `EMTCalc`) wraps reference quantum chemistry or debug calculators, and `StructureGenStrategy` (`MDGen`, `OPTGen`, `NEBGen`) runs molecular dynamics, FIRE relaxation, or CI-NEB sampling.

Within the active-learning loop, strategy instances live on `EnsembleState` so LangGraph nodes can swap generation phases (for example, moving from `MDGen` to `OPTGen` to `NEBGen`) or switch between local debugging (`EMTCalc`, `run_mode="local"`) and remote HPC execution (`QECalculator`, `run_mode="remote"`) without modifying workflow logic.

## Working Example

```python
import tempfile
from pathlib import Path

from ase.build import fcc111
from ase.constraints import FixAtoms
from ase.io import read, write

from mlipflow.strategies.dft import EMTCalc
from mlipflow.strategies.mlip import MACEModel
from mlipflow.strategies.structure_generators import MDGen, NEBGen, OPTGen

with tempfile.TemporaryDirectory() as tmpdir:
    slab = fcc111("Cu", size=(2, 2, 3), vacuum=6.0)
    slab.set_constraint(FixAtoms(indices=[0, 1, 2, 3]))
    slab.positions[-1, 2] += 0.2

    in_xyz = Path(tmpdir) / "cu_slab.xyz"
    opt_xyz = Path(tmpdir) / "cu_opt.xyz"
    md_xyz = Path(tmpdir) / "cu_md.xyz"
    write(in_xyz, [slab])

    # Use EMTCalc offline (swap for QECalculator / MACEModel in production)
    emt = EMTCalc()
    calc_recipe = emt.get_calculator(job_name="demo_emt")

    # Configure a MACE strategy recipe without running GPU training
    mace_strategy = MACEModel(mlip_name="demo_mace", run_mode="local")
    print("MACE prefix:", mace_strategy.active_prefix(dispersion=True))

    # Relax the slab using OPTGen
    opt_gen = OPTGen(traj_subselect="last", params={"fmax": 0.05, "steps": 15})
    opt_gen.generate_new_structures(
        in_file=str(in_xyz),
        out_file=str(opt_xyz),
        calculator=calc_recipe,
    )

    # Sample short NVT MD burst using MDGen
    md_gen = MDGen(
        uncertainty_thrs=50.0,
        params={"steps": 10, "dt": 1.0, "temperature": 300.0, "traj_step_interval": 2},
    )
    md_gen.generate_new_structures(
        in_file=str(opt_xyz),
        out_file=str(md_xyz),
        calculator=calc_recipe,
    )

    # NEBGen groups flat frame lists into bands of n_images
    neb_gen = NEBGen(n_images=5, params={"fmax": 0.1, "steps": 10})
    print("NEB prefix:", neb_gen.calc_prefix, "n_images:", neb_gen.n_images)
    print("Sampled MD frames:", len(read(md_xyz, ":")))
```

## API Reference

### MLIP Strategies (`mlipflow.strategies.mlip`)

::: mlipflow.strategies.mlip

### DFT & Reference Strategies (`mlipflow.strategies.dft`)

::: mlipflow.strategies.dft

### Structure Generation Strategies (`mlipflow.strategies.structure_generators`)

::: mlipflow.strategies.structure_generators
