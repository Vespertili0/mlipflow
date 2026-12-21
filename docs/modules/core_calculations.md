# Core Calculations (`mlipflow.core`)

The core calculation modules provide the low-level atomistic execution routines wrapped by strategies and LangGraph nodes. `single_point` runs `wfl` single-point evaluations with duck-typed dual-prefix resolution (preserving raw `MACE_*` alongside dispersion-corrected `MACED3_*`) and chunked Quantum ESPRESSO batching (`run_chunked_qe_sp`). `md_nvt` runs autoparallelised NVT trajectories using Langevin or Bussi thermostats, `relaxation_fire` runs FIRE geometry optimisations with trajectory sub-selection, `relaxation_qe` triggers direct QE relaxations, and `calculate_error` computes and plots MLIP-vs-DFT atomisation-energy and force errors.

In the active-learning loop, these functions execute the underlying PES evaluations during both iteration-0 exploration and subsequent refinement cycles, keeping `mlipflow.core` decoupled from specific calculator wrappers via protocol methods like `resolve_calculator_output_prefix`.

## Working Example

```python
import tempfile
from pathlib import Path

import numpy as np
from ase.build import fcc111
from ase.constraints import FixAtoms
from ase.io import read
from wfl.configset import ConfigSet, OutputSpec

from mlipflow.core.md_nvt import md
from mlipflow.core.relaxation_fire import optimise, subselect_from_traj
from mlipflow.core.single_point import (
    resolve_calculator_output_prefix,
    run_single_point,
)
from mlipflow.strategies.dft import EMTCalc

with tempfile.TemporaryDirectory() as tmpdir:
    slab = fcc111("Cu", size=(2, 2, 2), vacuum=5.0)
    slab.set_constraint(FixAtoms(indices=[0, 1, 2, 3]))
    slab.positions[-1, 2] += 0.15

    emt = EMTCalc()
    calc = emt.get_calculator(job_name="core_demo")
    print("Resolved prefix:", resolve_calculator_output_prefix(calc, "DFT_"))

    # 1. Single-point energy and forces
    sp_out = Path(tmpdir) / "sp.xyz"
    run_single_point(
        in_file=[slab],
        out_file=str(sp_out),
        output_prefix=emt.qe_prefix,
        calculator=calc,
    )

    # 2. FIRE relaxation returning the full trajectory and sub-selecting last frame
    opt_out = Path(tmpdir) / "opt.xyz"
    optimise(
        inputs=ConfigSet(str(sp_out)),
        outputs=OutputSpec(str(opt_out)),
        calculator=calc,
        fmax=0.05,
        steps=10,
        traj_subselect=None,
    )
    opt_traj = read(opt_out, ":")
    last_frame = subselect_from_traj(opt_traj, subselect="last")

    # 3. Short NVT Langevin MD burst
    md_out = Path(tmpdir) / "md.xyz"
    md(
        inputs=[last_frame],
        outputs=OutputSpec(str(md_out)),
        calculator=calc,
        steps=6,
        dt=1.0,
        integrator="Langevin",
        temperature=300.0,
        traj_step_interval=2,
        rng=np.random.default_rng(42),
    )
    print("OPT frames:", len(opt_traj), "MD frames:", len(read(md_out, ":")))
```

## API Reference

### Single-Point & Chunked QE (`mlipflow.core.single_point`)

::: mlipflow.core.single_point

### NVT Molecular Dynamics (`mlipflow.core.md_nvt`)

::: mlipflow.core.md_nvt

### FIRE Relaxation (`mlipflow.core.relaxation_fire`)

::: mlipflow.core.relaxation_fire

### Quantum ESPRESSO Relaxation (`mlipflow.core.relaxation_qe`)

::: mlipflow.core.relaxation_qe

### Error Analysis (`mlipflow.core.calculate_error`)

::: mlipflow.core.calculate_error
