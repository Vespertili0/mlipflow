# Adapters (`mlipflow.adapters.wflio`)

The adapter module bridges ASE/PyTorch calculators and `wfl` autoparallelisation across local and remote `expyre` workers. `GAPCalc` and `MACECalc` mix `WFLFileIOCalculator` into `Potential` and `MACECalculator` for isolated run directories, while `MACELLPRCalculator` is a pickle-safe ASE `Calculator` that lazily instantiates MACE, optional DFT-D3 dispersion (`TorchDFTD3Calculator`), and inline `PerElementLLPR` uncertainty scoring in a single descriptor pass.

During molecular dynamics, `ForceCheck` extends `wfl.generate.md.abort_base.AbortSimBase` to halt unstable trajectories when either absolute forces or calibrated LLPR uncertainty bounds (`uq_key`, mapped via `uq_key_to_delta_field`) exceed physical tolerances. `select_config` provides a lightweight post-trajectory snapshot rule.

## Working Example

```python
from ase.build import fcc111
from ase.calculators.emt import EMT

from mlipflow.adapters.wflio import (
    ForceCheck,
    MACELLPRCalculator,
    select_config,
    uq_key_to_delta_field,
)

# Inspect how atoms.info UQ keys map to MACELLPRCalculator delta parameters
print("Delta field:", uq_key_to_delta_field("MACE_max_uq_p90"))

# Evaluate a synthetic slab with EMT and test ForceCheck
slab = fcc111("Cu", size=(2, 2, 2), vacuum=5.0)
slab.calc = EMT()
slab.get_forces()
slab.info["MACE_max_uq_p90"] = 0.08

abort_check = ForceCheck(
    threshold=10.0,
    n_failed_steps=5,
    uq_threshold=0.15,
    uq_key="MACE_max_uq_p90",
)
print("Frame OK:", abort_check.atoms_ok(slab))

# Sub-select a snapshot from a mock trajectory
traj = [slab.copy() for _ in range(15)]
print("Selected frames:", len(select_config(traj)))

# Instantiate a lazy, pickle-safe MACELLPRCalculator without loading weights
calc = MACELLPRCalculator(
    model_paths="dummy.model",
    uq_file="dummy_llpr.pt",
    dispersion=True,
    record_raw_mace=True,
)
print("Effective WFL prefix:", calc.resolve_output_prefix("MACE_"))
```

## API Reference

::: mlipflow.adapters.wflio
