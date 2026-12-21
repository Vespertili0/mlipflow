# Data I/O & Utilities (`mlipflow.data.io`, `mlipflow.data.processing`, `mlipflow.utils`)

These modules provide the operational backbone for filesystem routing, logging, dataset sanitisation, and HPC job preparation. `mlipflow.data.io` configures idempotent package logging (`setup_logging`), builds model paths (`get_model_name`), copies compiled MACE models, and cleans up temporary chunk directories. `mlipflow.data.processing` filters extreme forces and missing energies (`check_maxforce_and_cleanarrays`), merges single-point chunks (`merge_clean_chunks`), and safely updates `atoms.info` / `atoms.arrays` tags via `wfl.map`.

`mlipflow.utils` re-exports centralised path-factory helpers (`resolve_step_path`, `create_iteration_directory`) alongside `get_fixed_atom_mask`, `find_robust_elbow`, `time_str_to_seconds`, and `prepare_remote` for constructing `wfl.autoparallelize.RemoteInfo` objects.

## Working Example

```python
import tempfile
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.constraints import FixAtoms

from mlipflow.data.io import get_model_name, setup_logging
from mlipflow.data.processing import check_maxforce_and_cleanarrays
from mlipflow.utils import (
    create_iteration_directory,
    find_robust_elbow,
    get_fixed_atom_mask,
    resolve_step_path,
    time_str_to_seconds,
)

with tempfile.TemporaryDirectory() as tmpdir:
    # 1. Configure idempotent file + console logging
    logger = setup_logging(log_file=Path(tmpdir) / "demo.log")
    logger.info("Initialised offline utilities demo.")

    # 2. Create deterministic iteration folders and step paths
    dirs = create_iteration_directory(iteration=0, workdir=tmpdir)
    step_path = resolve_step_path(
        step_suffix="mace_sp", iteration=0, step_counter=3, workdir=tmpdir
    )
    print(
        "Model path:", get_model_name(dirs["mlip_dir"], fit_idx=0, mlip_prefix="MACE")
    )
    print("Step path:", step_path)

    # 3. Inspect constraint masks and clean forces/energies
    atoms = Atoms("Cu2H", positions=[[0, 0, 0], [2.5, 0, 0], [1.0, 0, 1.5]])
    atoms.set_constraint(FixAtoms(indices=[0, 1]))
    atoms.info["last_op__optimize_energy"] = -4.2
    atoms.arrays["last_op__optimize_forces"] = np.zeros((3, 3))
    print("Fixed mask:", get_fixed_atom_mask(atoms).tolist())

    cleaned = check_maxforce_and_cleanarrays([atoms], mlip_prefix="MACE", calc="opt")
    print("Cleaned energy key:", "MACE_energy" in cleaned[0].info)

    # 4. Elbow heuristic and walltime conversion
    distances = [float(np.exp(-0.1 * i)) for i in range(50)]
    print("Elbow N:", find_robust_elbow(distances, start_idx=5))
    print("Seconds in 01:30:00:", time_str_to_seconds("01:30:00"))
```

## API Reference

### Data I/O & Logging (`mlipflow.data.io`)

::: mlipflow.data.io

### Configuration Processing (`mlipflow.data.processing`)

::: mlipflow.data.processing

### Path Factory & Helpers (`mlipflow.utils`)

::: mlipflow.utils
