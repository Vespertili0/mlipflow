# Labelling & Clustering (`mlipflow.data.labeller`, `mlipflow.data.rematch`, `mlipflow.data.semi_supervised_gmm`)

This module group handles chemical species tracking and structural deduplication across the active-learning loop. `GaussianCMLabeller` and `relabel_configs` classify configurations against reference species using partitioned organic/hydrogen Coulomb-matrix sub-blocks and distance-based bonding topologies, flagging novel intermediates as `"unknown"` so they are bypass-routed into training rather than silently dropped.

`mlipflow.data.rematch` implements tiled, numerically stabilised ReMATCH optimal-transport similarity (`compute_rematch_matrix`) and species-chunked Louvain community detection (`species_chunked_louvain_clustering`) to collapse redundant PES minima before NEB pairing. `GMMLabelChecker` provides an alternative semi-supervised fixed-K GMM relabelling pipeline (backed by the legacy `mlipflow.data.gmm` utilities).

## Working Example

```python
import torch
from ase import Atoms

from mlipflow.data.labeller import GaussianCMLabeller
from mlipflow.data.rematch import compute_rematch_matrix


def make_slab_frame(h_z: float, c_shift: float = 0.0) -> Atoms:
    positions = [
        [0.0, 0.0, 0.0],
        [2.5, 0.0, 0.0],
        [0.0, 2.5, 0.0],
        [2.5, 2.5, 0.0],
        [1.0 + c_shift, 1.0, 2.0],
        [2.2 + c_shift, 1.0, 2.0],
        [1.0 + c_shift, 1.0, 2.0 + h_z],
        [4.0, 4.0, 4.0],
    ]
    return Atoms("Cu4C2H2", positions=positions, cell=[6.0, 6.0, 12.0], pbc=True)


# 1. Partitioned Coulomb-matrix and topology relabelling
refs = {
    "iso_A": make_slab_frame(h_z=1.10, c_shift=0.0),
    "iso_B": make_slab_frame(h_z=1.10, c_shift=0.8),
}
labeller = GaussianCMLabeller(refs, idx_org=slice(4, 6), idx_h=slice(6, 8))
probe = make_slab_frame(h_z=1.12, c_shift=0.02)
print("Matched topology label:", labeller.match_by_topology(probe))

# 2. Normalised ReMATCH similarity matrix on synthetic L2-normalised descriptors
gen = torch.Generator().manual_seed(0)
feats = torch.randn(4, 5, 8, generator=gen, dtype=torch.float64)
feats = torch.nn.functional.normalize(feats, dim=-1)
mask = torch.ones(4, 5, dtype=torch.bool)
sim_matrix = compute_rematch_matrix(feats, mask, gamma=0.1, zeta=1, block_size=2)
print("ReMATCH diagonal:", torch.diagonal(sim_matrix).tolist())
```

## API Reference

### Coulomb-Matrix & Topology Labelling (`mlipflow.data.labeller`)

::: mlipflow.data.labeller

### ReMATCH Similarity & Louvain Clustering (`mlipflow.data.rematch`)

::: mlipflow.data.rematch

### Semi-Supervised GMM Labelling (`mlipflow.data.semi_supervised_gmm`)

::: mlipflow.data.semi_supervised_gmm
