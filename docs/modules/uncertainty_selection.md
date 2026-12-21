# Uncertainty & Selection (`mlipflow.data.llpr`, `mlipflow.data.selection`, `mlipflow.data.selector`)

This module group implements `mlipflow`'s primary uncertainty quantification and active-learning selection pipeline. `PerElementLLPR` accumulates per-element `float64` Gram matrices from frozen MACE descriptors, computes Cholesky factors without explicit matrix inversion, and performs single-pass split-conformal calibration (`q_atom_by_z` and `q_struct`) across multiple miscoverage levels (`deltas=(0.50, 0.20, 0.10)`) to deliver physical force-error bounds in eV/Å.

`mlipflow.data.selection` builds on `PerElementLLPR` with unbiased species-stratified train/test splitting (`split_configset`), non-vacuous element-wise convergence gating (`evaluate_element_convergence`, `log_convergence_table`), and non-redundant **Sequential Batch LLPR** selection (`select_by_uncertainty`), while `ConfigurationSelector` provides SOAP-based two-stage CUR, flat-histogram, and FPS sampling for iteration 0.

!!! note "Legacy Compatibility (`mlipflow.data.gmm`)"
    `PerElementLLPR` supersedes the legacy `TorchGMM` uncertainty pipeline (`mlipflow.data.gmm`) following `AGY-68`. `TorchGMM` remains in the package solely for compatibility with `GMMLabelChecker` and `species_chunked_louvain_clustering`.

## Working Example

```python
import tempfile
from pathlib import Path

import numpy as np
from ase import Atoms

from mlipflow.data.llpr import PerElementLLPR, uq_scope_signature
from mlipflow.data.selection import (
    evaluate_element_convergence,
    log_convergence_table,
    split_configset,
)


class StubDescriptorCalc:
    """Minimal offline descriptor stub mimicking MACECalculator.get_descriptors."""

    def __init__(self, dim: int = 8, seed: int = 0) -> None:
        self.dim = dim
        self.rng = np.random.default_rng(seed)

    def get_descriptors(self, atoms: Atoms, invariants_only: bool = True) -> np.ndarray:
        _ = invariants_only
        pos = atoms.get_positions()
        basis = np.linspace(0.5, 2.0, self.dim)
        return np.sin(pos[:, :1] * basis) + 0.05 * self.rng.normal(
            size=(len(atoms), self.dim)
        )


def make_frame(shift: float, label: str, err_scale: float = 0.05) -> Atoms:
    at = Atoms("Cu2H", positions=[[0, 0, 0], [2.5, 0, 0], [1.0 + shift, 0, 1.5]])
    at.info["species"] = label
    at.info["DFT_energy"] = -1.0 + shift
    rng = np.random.default_rng(int(abs(shift) * 1000) + 1)
    at.arrays["MACE_forces"] = np.zeros((3, 3))
    at.arrays["DFT_forces"] = rng.normal(0.0, err_scale, size=(3, 3))
    return at


with tempfile.TemporaryDirectory() as tmpdir:
    train = [make_frame(0.05 * i, "A") for i in range(6)]
    val = [make_frame(0.1 * i, "B", err_scale=0.06) for i in range(4)]

    # 1. Fit and calibrate PerElementLLPR offline
    stub_calc = StubDescriptorCalc(dim=6, seed=7)
    llpr = PerElementLLPR(lambda_reg=1e-3, device="cpu")
    llpr.fit(train, stub_calc)
    diag = llpr.calibrate(
        val,
        stub_calc,
        ref_forces_key="DFT_forces",
        pred_forces_key="MACE_forces",
        tune_lambdas=(1e-4, 1e-3, 1e-2),
    )

    # 2. Score a candidate structure and check scope provenance
    probe = make_frame(0.45, "A")
    atom_uq, max_uq = llpr.score_atoms(probe, stub_calc, delta=0.50)
    print(f"max_uq={max_uq:.4f} eV/A, scope={uq_scope_signature(probe)}")

    # 3. Greedy non-redundant batch selection via Lazy Greedy Gram updates
    cand_descs = [stub_calc.get_descriptors(f) for f in val]
    cand_nums = [f.get_atomic_numbers() for f in val]
    picked = llpr.select_sequential_batch(
        cand_descs, cand_nums, force_tol_eVA=0.01, delta=0.50, max_select_count=2
    )
    print("Selected candidate indices:", picked)

    # 4. Unbiased species-stratified train/test split
    split_configset(
        in_file=train + val,
        out_file={
            "train": str(Path(tmpdir) / "train.xyz"),
            "test": str(Path(tmpdir) / "test.xyz"),
        },
        test_fraction=0.25,
        seed=42,
        clean_data=True,
    )

    # 5. Element-wise convergence gate
    converged, report = evaluate_element_convergence(
        diag["per_element"], max_element_mae=0.20, max_element_p90=0.30
    )
    print(log_convergence_table(report, iteration=1))
    print("Converged:", converged)
```

## API Reference

### Per-Element LLPR (`mlipflow.data.llpr`)

::: mlipflow.data.llpr

### Selection, Splitting & Convergence (`mlipflow.data.selection`)

::: mlipflow.data.selection

### Two-Stage Descriptor Selector (`mlipflow.data.selector`)

::: mlipflow.data.selector
