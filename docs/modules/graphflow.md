# GraphFlow Workflows (`mlipflow.graphflow`)

`mlipflow.graphflow` orchestrates the active-learning loop as composable `LangGraph` `StateGraph` workflows. `nodes.py` defines the shared `EnsembleState` schema, `WorkflowError`, and modular execution nodes (basin constraints, topology relabelling with `unknown_configs` bypass routing, active-atom rattle perturbation, ReMATCH basin collapse, NEB pairing, single-point evaluation, FPS and Sequential Batch LLPR selection, chunked DFT, unbiased splitting, MACE fitting, post-fit `PerElementLLPR` calibration, convergence checking, and `NEBAnalysis`).

`graphs.py` compiles four reusable subgraphs, and `activelearner.py` wraps them into the top-level `ActiveLearningFlow` loop with SQLite checkpointing (`governance_state.db`) or in-memory execution (`storage_db_path="memory"`):

- `execute_initial_basin_pathsampling_md_block()` — iteration-0 exploration (`Basin MD → Relabel → OPT → Relabel → ReMATCH → Path MD → MLIP-SP → FPS`).
- `execute_opt_neb_combination_block()` — iteration ≥ 1 exploration (`Validate LLPR → Rattle → OPT → Relabel → ReMATCH → CI-NEB → MLIP-SP → LLPR Select`).
- `execute_dft_single_point_block()` — chunked DFT single-point calculations and unbiased train/test splitting (`dft_sp → assess&select`).
- `execute_mlip_training_block()` — versioned model training, post-fit `PerElementLLPR` calibration, and element-wise convergence checking (`train_mace → calibrate_llpr → check_convergence`).

## `calculation_kwargs` Quick Reference

All stage parameters are passed through `EnsembleState["calculation_kwargs"]`:

| Key | Consumed By | Key Options |
| :--- | :--- | :--- |
| `"dft_scf"` | `run_dft_sp_chunked` | `kpts`, `ecut_eV`, `chunk_size`, `dipole`, `dftd3`, `keep_info_keys` |
| `"dft_split"` | `assess_n_select` | `split_mode` (`"stratified_random"` / `"random"`), `test_fraction`, `seed`, `stratify_key` |
| `"thermal_perturb"` | `run_rattle_perturbation` | `sigma`, `seed`, `constraints`, `atom_indices` |
| `"mlip_sp"` / `"mlip_gen"` | `run_mlip_sp`, generation nodes | `dispersion`, `compute_uq`, `dtype`, `device`, `num_inputs_per_queued_job`, `max_time` |
| `"initial_sampling"` | `run_apply_basin_constraints`, `switch_to_pathmd_generation` | `basin_constraints`, `basin__mlip_gen`, `basin__structure_gen_params`, `neb_config` |
| `"fps_selection"` | `run_config_fps_selection` | `descriptor_key`, `descriptor_string`, `info_field`, `n_optimal`, `n_max` |
| `"rematch"` | `run_rematch_basin_collapse` | `energy_tol`, `network_threshold`, `resolution`, `gamma`, `zeta`, `block_size`, `atom_slice` |
| `"llpr_calibration"` | `run_post_fit_calibration` | `dispersion`, `dtype`, `device`, `lambda_reg`, `deltas`, `default_delta`, `tune_lambdas` |
| `"uncertainty_selection"` | `run_config_uncertainty_selection` | `force_tol_eVA`, `min_select_count`, `max_select_count`, `delta`, `use_inline_uq` |
| `"convergence"` | `run_convergence_check` | `max_element_mae`, `max_element_p90`, `max_element_max_err`, `require_zero_candidates` |
| `"neb_analysis"` | `analyse_neb_pathways` | `prefixes`, `n_frames`, `dpi`, `fmt`, `show_uq`, `force_tol_eVA` |

## Working Example

```python
from ase.constraints import FixAtoms

from mlipflow.graphflow.activelearner import ActiveLearningFlow
from mlipflow.graphflow.graphs import (
    execute_dft_single_point_block,
    execute_initial_basin_pathsampling_md_block,
    execute_mlip_training_block,
    execute_opt_neb_combination_block,
)
from mlipflow.graphflow.nodes import EnsembleState
from mlipflow.strategies.dft import EMTCalc
from mlipflow.strategies.mlip import MACEModel
from mlipflow.strategies.structure_generators import MDGen

# Construct an EnsembleState and ActiveLearningFlow without executing live HPC jobs
ensemble_state: EnsembleState = {
    "configs": ["initial_structures.xyz"],
    "qchem_strategy": EMTCalc(),
    "mlip_strategy": MACEModel(mlip_name="demo_catalyst", run_mode="local"),
    "structure_gen_strategy": MDGen(uncertainty_thrs=12.0),
    "calculation_kwargs": {
        "dft_split": {"split_mode": "stratified_random", "test_fraction": 0.2},
        "thermal_perturb": {"sigma": 0.15, "seed": 42},
        "llpr_calibration": {"deltas": (0.50, 0.20, 0.10), "default_delta": 0.20},
        "uncertainty_selection": {
            "force_tol_eVA": 0.10,
            "delta": 0.50,
            "use_inline_uq": True,
        },
        "convergence": {"max_element_p90": 0.15, "require_zero_candidates": True},
        "initial_sampling": {
            "basin_constraints": [FixAtoms(indices=[0, 1, 2, 3])],
            "neb_config": {
                "rxn_constraints_dict": {
                    "reactant -> product": [FixAtoms(indices=[0, 1, 2, 3])]
                },
                "method": "similarity",
                "n_pathways": 4,
                "n_images": 5,
            },
        },
    },
}

flow_state: ActiveLearningFlow = {
    "reaction_data": ["initial_structures.xyz"],
    "training_data": [],
    "iteration": 0,
    "model_name": "demo_catalyst",
    "ensemble_state": ensemble_state,
}

# Compile all four reusable LangGraph subgraphs offline
for name, builder in [
    ("iter0_gen", execute_initial_basin_pathsampling_md_block),
    ("iterN_gen", execute_opt_neb_combination_block),
    ("dft_sp", execute_dft_single_point_block),
    ("mlip_train", execute_mlip_training_block),
]:
    compiled = builder()
    print(f"{name}: {list(compiled.nodes)}")

print("Flow ready for model:", flow_state["model_name"])
```

## API Reference

### Workflow State & Nodes (`mlipflow.graphflow.nodes`)

::: mlipflow.graphflow.nodes

### Compiled Subgraph Blocks (`mlipflow.graphflow.graphs`)

::: mlipflow.graphflow.graphs

### Active-Learning Loop (`mlipflow.graphflow.activelearner`)

::: mlipflow.graphflow.activelearner
