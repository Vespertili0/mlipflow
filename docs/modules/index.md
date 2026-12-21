# Module Directory

`mlipflow` organises its documentation into eight combined module pages. Each page opens with a short overview and a self-contained, offline Python example (using synthetic ASE `Atoms` / `EMT` calculators or mocked state) followed directly by its `mkdocstrings` API reference.

| Module Group | Modules Covered | Summary |
| :--- | :--- | :--- |
| [Strategies](strategies.md) | `strategies.mlip`, `strategies.dft`, `strategies.structure_generators` | Abstract and concrete interfaces for MLIPs (`MACEModel`, `GAPModel`), DFT/EMT calculators (`QECalculator`, `EMTCalc`), and structure generators (`MDGen`, `OPTGen`, `NEBGen`). |
| [Adapters](adapters.md) | `adapters.wflio` | WFL-compatible and pickle-safe calculator wrappers (`MACELLPRCalculator`, `MACECalc`, `GAPCalc`), MD abort checks (`ForceCheck`), and trajectory sub-selection helpers. |
| [Core Calculations](core_calculations.md) | `core.single_point`, `core.md_nvt`, `core.relaxation_fire`, `core.relaxation_qe`, `core.calculate_error` | Single-point evaluation, chunked QE execution, NVT MD (Langevin/Bussi), FIRE and QE relaxation, and MLIP-vs-DFT error plotting. |
| [NEB Pairing & Analysis](neb.md) | `core.neb_pairing`, `core.neb_analysis` | Automated SOAP-similarity or random NEB pathway pairing plus multi-method MACE-vs-DFT barrier, force-decomposition, and UQ analysis. |
| [Uncertainty & Selection](uncertainty_selection.md) | `data.llpr`, `data.selection`, `data.selector` | Primary UQ path (`PerElementLLPR` with split-conformal calibration), unbiased dataset splitting, element-wise convergence gating, Sequential Batch LLPR, and two-stage FPS selection. |
| [Labelling & Clustering](labelling_clustering.md) | `data.labeller`, `data.rematch`, `data.semi_supervised_gmm` | Partitioned Coulomb-matrix / topology relabelling, GPU/CPU-tiled ReMATCH + Louvain basin collapse, and semi-supervised GMM labelling. |
| [Data I/O & Utilities](data_io.md) | `data.io`, `data.processing`, `utils` | Logging, model naming, cleanup, dataset tag/force filtering, centralised path routing (`resolve_step_path`), constraint masking, elbow detection, and `RemoteInfo` helpers. |
| [GraphFlow Workflows](graphflow.md) | `graphflow.nodes`, `graphflow.graphs`, `graphflow.activelearner` | `EnsembleState`, `ActiveLearningFlow`, modular LangGraph nodes, compiled workflow subgraphs, and SQLite-checkpointed loop orchestration. |

!!! note "Legacy GMM Uncertainty Module (`mlipflow.data.gmm`)"
    The original `TorchGMM` uncertainty pipeline in `mlipflow.data.gmm` has been superseded by `PerElementLLPR` (migrated in `AGY-68`). It is retained in the package only for backwards compatibility with `GMMLabelChecker` and `species_chunked_louvain_clustering`, and does not have a standalone module page. See [Uncertainty & Selection](uncertainty_selection.md) for the primary UQ workflow.
