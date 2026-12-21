# NEB Pairing & Analysis (`mlipflow.core.neb_pairing`, `mlipflow.core.neb_analysis`)

The NEB modules automate both transition-state path generation and standardised post-hoc pathway comparison. `NEBPairFinder` and `create_neb_pairs` take pools of relaxed reactant and product configurations (each tagged with `atoms.info["species"]`) and construct interpolated NEB bands with ASE constraints attached. Two pairing strategies are supported:

- **Similarity (`method="similarity"`):** Computes a normalised SOAP similarity matrix via `create_similarity_matrix` and selects the most structurally similar compatible pairs (preferred for physically smooth reaction paths).
- **Random (`method="random"`):** Randomly pairs composition-compatible reactant and product structures for unbiased exploration.

Each item returned by `create_neb_pairs` is a `wfl.configset.ConfigSet` containing lists of `ase.Atoms` objects representing individual NEB bands (`initial + n_images intermediates + final`).

Downstream, `NEBAnalysis` parses multi-pathway NEB trajectories grouped automatically by `"{educt} -> {product}"`, decomposes active-atom forces into path-parallel and path-perpendicular components, compares barriers across method prefixes (for example, `MACE` vs `DFT`), and optionally renders a 3-panel Minimum Energy Pathway (MEP) figure with per-image `PerElementLLPR` force-uncertainty bands.

## Working Example

```python
import tempfile
from pathlib import Path

import matplotlib
import numpy as np
from ase import Atoms
from ase.constraints import FixAtoms
from ase.io import write

from mlipflow.core.neb_analysis import NEBAnalysis
from mlipflow.core.neb_pairing import NEBPairFinder

matplotlib.use("Agg")

with tempfile.TemporaryDirectory() as tmpdir:
    # Build synthetic reactant and product structures with matching info["species"]
    reactant = Atoms("Cu2H", positions=[[0, 0, 0], [2.5, 0, 0], [0.5, 0, 1.5]])
    reactant.set_cell([6.0, 6.0, 8.0])
    reactant.set_pbc(True)
    reactant.set_constraint(FixAtoms(indices=[0, 1]))
    reactant.info["species"] = "Cu+H_siteA"

    product = reactant.copy()
    product.positions[2] = [2.0, 0.0, 1.5]
    product.info["species"] = "Cu+H_siteB"

    pool_xyz = Path(tmpdir) / "pool.xyz"
    write(pool_xyz, [reactant, product])

    # Pair endpoints randomly (use create_neb_pairs(..., method="similarity") with SOAP in production)
    finder = NEBPairFinder(str(pool_xyz))
    ok, reason = finder.has_species_pair("Cu+H_siteA -> Cu+H_siteB")
    assert ok, reason

    pathways = finder.generate_random(
        transition_string="Cu+H_siteA -> Cu+H_siteB",
        n_pairings=1,
        n_images=3,
        method="linear",
    )
    band = pathways[0]

    # Attach synthetic MACE/DFT energies, forces, and LLPR UQ metadata for analysis
    n_frames = len(band)
    for i, atoms in enumerate(band):
        x = i / (n_frames - 1)
        barrier = 0.8 * np.sin(np.pi * x) ** 2
        atoms.info["species"] = "Cu+H_siteA" if i == 0 else "Cu+H_siteB"
        atoms.info["MACE_energy"] = float(barrier)
        atoms.info["DFT_energy"] = float(barrier + 0.05 * x)
        atoms.info["MACE_max_uq"] = float(0.04 + 0.06 * np.sin(np.pi * x))
        atoms.info["MACE_max_uq_p90"] = float(0.07 + 0.08 * np.sin(np.pi * x))
        atoms.arrays["MACE_forces"] = np.array(
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.2 * np.cos(np.pi * x), 0.0, 0.0]]
        )
        atoms.arrays["DFT_forces"] = atoms.arrays["MACE_forces"] * 1.05

    analysis = NEBAnalysis(images=band, n_frames=n_frames)
    e_fwd, e_rev, d_e = analysis.get_barrier(path_index=0, prefix="MACE", fit=False)
    print(f"Barrier fwd={e_fwd:.2f} eV, rev={e_rev:.2f} eV, dE={d_e:.2f} eV")

    saved = analysis.save_plots(
        output_dir=Path(tmpdir) / "plots",
        prefixes=("MACE", "DFT"),
        show_uq=True,
        force_tol_eVA=0.10,
    )
    print("Saved plot categories:", sorted(saved.keys()))
```

## API Reference

### NEB Pairing (`mlipflow.core.neb_pairing`)

::: mlipflow.core.neb_pairing

### NEB Analysis (`mlipflow.core.neb_analysis`)

::: mlipflow.core.neb_analysis
