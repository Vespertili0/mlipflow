<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/logo-light.svg">
    <img alt="mlipflow" src="assets/logo-light.svg" width="320">
  </picture>
</p>

**Automating Reaction Pathway Exploration with Machine-Learned Interatomic Potentials (MLIPs)**

`mlipflow` bridges the gap between high-level machine learning development and practical heterogeneous catalysis research. It provides a modular, scalable framework to automate the exploration of complex reaction pathways with near-quantum accuracy at a fraction of the computational cost, employing a LangGraph- and WFL-orchestrated active-learning loop powered by **Per-Element Last-Layer Prediction Rigidity (LLPR)** uncertainty quantification.

## The Catalysis Bottleneck

Traditional catalysis pathway discovery faces three recurring constraints that `mlipflow` is designed to overcome:

- **Cost–accuracy trade-off:** Density Functional Theory (DFT) provides quantum-level accuracy but is too expensive for exhaustive sampling across complex potential energy surfaces (PES).
- **Human selection bias:** Manually constructed reaction coordinates can overlook competing low-barrier pathways or rate-determining intermediates.
- **Data scarcity:** Generating labelled DFT frames is costly, so `mlipflow` uses calibrated per-element uncertainty bounds and Sequential Batch LLPR selection to acquire only non-redundant, informative configurations.

## Key Features

- **Modular strategies:** Clean abstract interfaces for MLIPs (**MACE**, **GAP**), quantum chemistry (**Quantum ESPRESSO**, plus `EMTCalc` for offline testing), and structure generators (**MD**, **FIRE optimisation**, **CI-NEB**).
- **HPC scalability:** Built on [ASE](https://wiki.fysik.dtu.dk/ase/) and [WFL](https://github.com/libAtoms/workflow) (`expyre` / `RemoteInfo`) for parallel local or queued cluster execution.
- **Calibrated active-learning UQ:** Uses `PerElementLLPR` with split-conformal calibration (`q_atom_by_z`) for physical force-error bounds (eV/Å), inline MD abort checks (`MACELLPRCalculator` + `ForceCheck`), and non-redundant greedy selection (`select_sequential_batch`).
- **Topology-aware pathway workflows:** Combines Coulomb-matrix / topology relabelling, species-chunked ReMATCH + Louvain basin collapse, SOAP-similarity NEB pair generation, and standardised MACE-vs-DFT `NEBAnalysis`.
- **Resumable LangGraph orchestration:** State-driven subgraphs with SQLite checkpointing and on-disk idempotency guards for fault-tolerant multi-iteration runs.

## Installation

### Prerequisites

- **Python 3.10+** (tested on 3.10, 3.11, and 3.12).
- **Linux** (recommended/required for `wfl`, HPC schedulers, and Quantum ESPRESSO).
- **PyTorch** (CPU build works for offline tests and LLPR scoring; CUDA GPU recommended for MACE training).
- **Optional HPC / DFT tools:** Quantum ESPRESSO (`pw.x`) on `PATH` and `expyre` configured for remote Slurm/PBS submission.

### Using `pip`

```bash
# Install directly from GitHub
pip install git+https://github.com/Vespertili0/mlipflow.git

# Or install a local checkout in editable mode
git clone https://github.com/Vespertili0/mlipflow.git
cd mlipflow
pip install -e .
```

For development (tests and linting), install with `pip install -e ".[dev]"`. Contributors who need to build or preview this documentation site locally can install the optional docs dependencies with `pip install -e ".[docs]"` and run `mkdocs serve`.

For CUDA-enabled MACE training, install the matching PyTorch wheel from the [PyTorch installation guide](https://pytorch.org/get-started/locally/) before installing `mlipflow`.

## Active-Learning Architecture

`mlipflow` orchestrates a `Generate → Compute → Train` loop via `LangGraph` and `WFL`. Iteration 0 performs initial basin and pathway exploration with SOAP/FPS selection; subsequent iterations perturb minima, relax via FIRE, collapse redundant basins with ReMATCH + Louvain, run CI-NEB, and select new DFT candidates via Sequential Batch LLPR.

```mermaid
flowchart TD
    S(["Start Iteration k"]) --> C{"Iteration k == 0?"}
    C -- Yes --> I0["Basin MD -> Relabel -> OPT -> Relabel -> ReMATCH Collapse -> Path MD -> MLIP-SP -> FPS"]
    C -- No --> I1["Validate LLPR -> Rattle -> OPT -> Relabel -> ReMATCH Collapse -> CI-NEB -> MLIP-SP -> LLPR Select"]
    I0 --> G{"Selected > 0?"}
    I1 --> G
    G -- No --> Conv["Element-wise Convergence Gate"]
    G -- Yes --> DFT["Chunked DFT Single-Point (QE)"]
    DFT --> Split["Unbiased Stratified Train/Test Split"]
    Split --> Train["Fit Versioned MACE Model (v_k)"]
    Train --> Cal["Post-fit PerElementLLPR Calibration"]
    Cal --> Conv
    Conv --> End(["Final State / Checkpointed Output"])
```

## Quick Start (Offline Example)

The snippet below demonstrates assembling the core `mlipflow` building blocks completely offline using ASE's `EMT` calculator (no live DFT, MACE training, or HPC scheduler required):

```python
import tempfile
from pathlib import Path

from ase.build import fcc111
from ase.constraints import FixAtoms
from ase.io import write
from wfl.configset import ConfigSet, OutputSpec

from mlipflow.core.relaxation_fire import optimise
from mlipflow.core.single_point import run_single_point
from mlipflow.graphflow.graphs import execute_dft_single_point_block
from mlipflow.strategies.dft import EMTCalc
from mlipflow.utils import create_iteration_directory, resolve_step_path

with tempfile.TemporaryDirectory() as tmpdir:
    dirs = create_iteration_directory(iteration=0, workdir=tmpdir)
    slab = fcc111("Cu", size=(2, 2, 3), vacuum=6.0)
    slab.set_constraint(FixAtoms(indices=[0, 1, 2, 3]))
    slab.info["species"] = "Cu_slab"
    slab.positions[-1, 2] += 0.15

    input_xyz = Path(dirs["iter_dir"]) / "initial.xyz"
    write(input_xyz, [slab])

    # Run a local single-point calculation using EMTCalc
    emt = EMTCalc()
    sp_out = resolve_step_path(
        step_suffix="emt_sp", iteration=0, step_counter=1, workdir=tmpdir
    )
    run_single_point(
        in_file=str(input_xyz),
        out_file=sp_out,
        output_prefix=emt.qe_prefix,
        calculator=emt.get_calculator(job_name="EMT_SP"),
    )

    # Relax the top surface layer with FIRE
    opt_out = resolve_step_path(
        step_suffix="emt_opt", iteration=0, step_counter=2, workdir=tmpdir
    )
    optimise(
        inputs=ConfigSet(sp_out),
        outputs=OutputSpec(opt_out),
        calculator=emt.get_calculator(job_name="EMT_OPT"),
        fmax=0.05,
        steps=20,
        traj_subselect="last",
    )

    # Compile a LangGraph workflow block without invoking live QE/HPC jobs
    dft_subgraph = execute_dft_single_point_block()
    print("Compiled DFT subgraph nodes:", list(dft_subgraph.nodes))
```

## Practical Tips

- **Use chunked DFT batches:** Configure `calculation_kwargs["dft_scf"]["chunk_size"]` so large candidate pools are split across manageable HPC jobs and merged cleanly.
- **Keep an unbiased held-out test set:** `split_configset` defaults to species-stratified random splitting so both convergence monitoring and split-conformal LLPR calibration remain unbiased.
- **Inspect state and logs:** `mlipflow.data.io.setup_logging` provides idempotent file and console logging, and every LangGraph node returns a self-contained `EnsembleState` snapshot with deterministic paths from `resolve_step_path`.
- **Prefer short rattled bursts:** On iteration ≥ 1, tuning `thermal_perturb.sigma` helps FIRE + CI-NEB escape deterministic basin collapse without flooding trajectories.

## Next Steps

Browse the combined [Module Directory](modules/index.md), where every page pairs a concise overview and an offline working example directly above its `mkdocstrings` API reference.
