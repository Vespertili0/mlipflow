from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, TypedDict

import numpy as np
from wfl.configset import ConfigSet

if TYPE_CHECKING:
    from ase import Atoms

logger = logging.getLogger(__name__)


class RefData(TypedDict):
    """Precomputed Coulomb matrix sub-blocks and topology for one reference species.

    Attributes
    ----------
    isomer_block : np.ndarray
        Sub-block of the Coulomb matrix covering organic atoms.
    reaction_block : np.ndarray
        Cross sub-block between organic atoms and reacting hydrogen atoms.
    topology : tuple
        Bonding topology signature for the reference configuration.
    """

    isomer_block: np.ndarray
    reaction_block: np.ndarray
    topology: tuple


class GaussianCMLabeller:
    """Match configurations to reference structures via partitioned Coulomb matrices.

    Uses organic/hydrogen Coulomb sub-blocks and optional distance-based bonding
    topologies to assign ``atoms.info[label_key]`` labels or flag novel
    configurations as ``"unknown"``.
    """

    def __init__(
        self,
        references: dict[str, Atoms],
        idx_org: list | np.ndarray | slice,
        idx_h: list | np.ndarray | slice,
        sigma_isomer: float = 50.0,
        sigma_reaction: float = 10.0,
        threshold_isomer: float = 0.90,
        threshold_reaction: float = 0.85,
        bond_cutoff: float = 1.45,
        h2_cutoff: float = 1.0,
        label_key: str = "label",
    ):
        """Initialise the ``GaussianCMLabeller``.

        Parameters
        ----------
        references : dict of str to ase.Atoms
            Mapping from species labels to reference ``Atoms`` structures.
        idx_org : list, np.ndarray, or slice
            Atom indices corresponding to the organic framework.
        idx_h : list, np.ndarray, or slice
            Atom indices corresponding to reacting hydrogen atoms.
        sigma_isomer : float, default=50.0
            Gaussian kernel width for the isomer Coulomb sub-block.
        sigma_reaction : float, default=10.0
            Gaussian kernel width for the reaction Coulomb sub-block.
        threshold_isomer : float, default=0.90
            Minimum Gaussian similarity for isomer matching.
        threshold_reaction : float, default=0.85
            Minimum Gaussian similarity for reaction matching.
        bond_cutoff : float, default=1.45
            C-H / X-H distance cutoff (A) for topology assignment.
        h2_cutoff : float, default=1.0
            H-H distance cutoff (A) used to detect ``H2_gas`` formation.
        label_key : str, default="label"
            ``atoms.info`` key read during fast-path matching.

        Raises
        ------
        ValueError
            If ``references`` is empty.
        """
        self.bond_cutoff = bond_cutoff
        self.h2_cutoff = h2_cutoff
        self.threshold_isomer = threshold_isomer
        self.threshold_reaction = threshold_reaction
        self.label_key = label_key

        # Precompute math denominators for the Gaussian kernels
        self._denom_isomer = 2.0 * (sigma_isomer**2)
        self._denom_reaction = 2.0 * (sigma_reaction**2)

        if not references:
            raise ValueError("References dictionary cannot be empty.")

        # Precompute indices as NumPy arrays once
        n_atoms = len(next(iter(references.values())))
        self.idx_org_arr = self._get_indices(idx_org, n_atoms)
        self.idx_h_arr = self._get_indices(idx_h, n_atoms)

        # Precompute reference matrix blocks and topologies
        self.ref_blocks: dict[str, RefData] = {}
        for label, atoms in references.items():
            dist_mat = self._get_distance_matrix(atoms)
            numbers = atoms.get_atomic_numbers()
            self.ref_blocks[label] = {
                "isomer_block": self._compute_isomer_block(numbers, dist_mat),
                "reaction_block": self._compute_reaction_block(numbers, dist_mat),
                "topology": self._get_topology(atoms, dist_mat=dist_mat),
            }

    def _get_indices(self, idx, size: int) -> np.ndarray:
        if isinstance(idx, slice):
            return np.arange(*idx.indices(size))
        return np.array(idx)

    @staticmethod
    def _get_distance_matrix(atoms: Atoms) -> np.ndarray:
        dist_mat = atoms.get_all_distances(mic=True)
        np.fill_diagonal(dist_mat, np.inf)
        return dist_mat

    def _get_topology(self, atoms: Atoms, dist_mat: np.ndarray | None = None) -> tuple:
        if dist_mat is None:
            dist_mat = self._get_distance_matrix(atoms)

        # Check for H2 formation
        if len(self.idx_h_arr) >= 2:
            h_h_dists = dist_mat[np.ix_(self.idx_h_arr, self.idx_h_arr)]
            if np.any(h_h_dists < self.h2_cutoff):
                return ("H2_gas",)

        # Organic Topology Logic
        h_org_dists = dist_mat[np.ix_(self.idx_h_arr, self.idx_org_arr)]
        _, bonded_org_local_indices = np.where(h_org_dists < self.bond_cutoff)
        bonded_org_global_indices = self.idx_org_arr[bonded_org_local_indices]

        return tuple(sorted(set(bonded_org_global_indices)))

    def _compute_isomer_block(
        self, numbers: np.ndarray, dist_mat: np.ndarray
    ) -> np.ndarray:
        """Compute the ``(n_org, n_org)`` Coulomb sub-block directly."""
        z_org = numbers[self.idx_org_arr]
        d_org = dist_mat[np.ix_(self.idx_org_arr, self.idx_org_arr)]
        block = (z_org[:, np.newaxis] * z_org[np.newaxis, :]) / d_org
        diag_vals = 0.5 * (z_org**2.4)
        same_idx = self.idx_org_arr[:, np.newaxis] == self.idx_org_arr[np.newaxis, :]
        if np.any(same_idx):
            block = np.where(same_idx, diag_vals[:, np.newaxis], block)
        return block

    def _compute_reaction_block(
        self, numbers: np.ndarray, dist_mat: np.ndarray
    ) -> np.ndarray:
        """Compute the ``(n_org, n_h)`` Coulomb sub-block directly."""
        z_org = numbers[self.idx_org_arr]
        z_h = numbers[self.idx_h_arr]
        d_rxn = dist_mat[np.ix_(self.idx_org_arr, self.idx_h_arr)]
        block = (z_org[:, np.newaxis] * z_h[np.newaxis, :]) / d_rxn
        same_idx = self.idx_org_arr[:, np.newaxis] == self.idx_h_arr[np.newaxis, :]
        if np.any(same_idx):
            diag_vals = 0.5 * (z_org[:, np.newaxis] ** 2.4)
            block = np.where(same_idx, diag_vals, block)
        return block

    def _gaussian_similarity(
        self, block1: np.ndarray, block2: np.ndarray, denom: float
    ) -> float:
        dist_sq = np.sum((block1 - block2) ** 2)
        return float(np.exp(-dist_sq / denom))

    def _get_similarity_to_ref(
        self, isomer_block: np.ndarray, reaction_block: np.ndarray, ref_label: str
    ) -> tuple[float, float]:
        ref = self.ref_blocks[ref_label]
        sim_iso = self._gaussian_similarity(
            isomer_block, ref["isomer_block"], self._denom_isomer
        )
        sim_rxn = self._gaussian_similarity(
            reaction_block, ref["reaction_block"], self._denom_reaction
        )
        return sim_iso, sim_rxn

    def match_config(self, atoms: Atoms) -> str:
        """Match a configuration using both isomer and reaction Coulomb sub-blocks.

        Parameters
        ----------
        atoms : ase.Atoms
            Configuration to classify.

        Returns
        -------
        str
            Matched reference species label, or ``"unknown"`` if no threshold is met.
        """
        dist_mat = self._get_distance_matrix(atoms)
        numbers = atoms.get_atomic_numbers()
        isomer_block = self._compute_isomer_block(numbers, dist_mat)
        reaction_block = self._compute_reaction_block(numbers, dist_mat)

        current_label = atoms.info.get(self.label_key)

        # Fast-path: Check if the current label is still valid
        if current_label in self.ref_blocks:
            sim_iso, sim_rxn = self._get_similarity_to_ref(
                isomer_block, reaction_block, current_label
            )
            if sim_iso >= self.threshold_isomer and sim_rxn >= self.threshold_reaction:
                return current_label

        best_label = "unknown"
        max_combined_sim = -1.0

        for label in self.ref_blocks:
            if label == current_label:
                continue

            sim_iso, sim_rxn = self._get_similarity_to_ref(
                isomer_block, reaction_block, label
            )

            # Only calculate combined sim if both thresholds are met
            if sim_iso >= self.threshold_isomer and sim_rxn >= self.threshold_reaction:
                combined_sim = sim_iso * sim_rxn
                if combined_sim > max_combined_sim:
                    max_combined_sim = combined_sim
                    best_label = label

        return best_label

    def match_by_topology(self, atoms: Atoms) -> str:
        """Match a configuration by bonding topology and isomer Coulomb similarity.

        Parameters
        ----------
        atoms : ase.Atoms
            Configuration to classify.

        Returns
        -------
        str
            Matched reference species label, or ``"unknown"`` if unmatched or ``H2_gas``.
        """
        dist_mat = self._get_distance_matrix(atoms)
        frame_topology = self._get_topology(atoms, dist_mat=dist_mat)

        if frame_topology == ("H2_gas",):
            return "unknown"

        valid_refs = {
            label: data
            for label, data in self.ref_blocks.items()
            if data["topology"] == frame_topology
        }

        if not valid_refs:
            return "unknown"

        numbers = atoms.get_atomic_numbers()
        isomer_block = self._compute_isomer_block(numbers, dist_mat)

        current_label = atoms.info.get(self.label_key)

        # Fast-path
        if current_label in valid_refs:
            sim_iso = self._gaussian_similarity(
                isomer_block,
                valid_refs[current_label]["isomer_block"],
                self._denom_isomer,
            )
            if sim_iso >= self.threshold_isomer:
                return current_label

        best_label = "unknown"
        max_sim = -1.0

        for label, ref_data in valid_refs.items():
            if label == current_label:
                continue

            sim_iso = self._gaussian_similarity(
                isomer_block, ref_data["isomer_block"], self._denom_isomer
            )
            if sim_iso >= self.threshold_isomer and sim_iso > max_sim:
                max_sim = sim_iso
                best_label = label

        return best_label

    def evaluate_frame(
        self, atoms: Atoms, use_topology: bool = False
    ) -> dict[str, Any]:
        """Compute similarities and normalised probabilities against all references.

        Parameters
        ----------
        atoms : ase.Atoms
            Configuration to evaluate.
        use_topology : bool, default=False
            If ``True``, filter candidate references by bonding topology and score
            only the isomer sub-block.

        Returns
        -------
        dict of str to Any
            Dictionary with ``"similarities"``, ``"probabilities"``, and
            (when ``use_topology=True``) ``"topology"``.
        """
        dist_mat = self._get_distance_matrix(atoms)
        numbers = atoms.get_atomic_numbers()
        isomer_block = self._compute_isomer_block(numbers, dist_mat)

        results = {"similarities": {}, "probabilities": {}}
        total_sim = 0.0

        if use_topology:
            frame_topology = self._get_topology(atoms, dist_mat=dist_mat)
            results["topology"] = frame_topology

            for label, ref_data in self.ref_blocks.items():
                if (ref_data["topology"] != frame_topology) or (
                    frame_topology == ("H2_gas",)
                ):
                    results["similarities"][label] = 0.0
                    continue

                sim_iso = self._gaussian_similarity(
                    isomer_block, ref_data["isomer_block"], self._denom_isomer
                )
                results["similarities"][label] = sim_iso
                total_sim += sim_iso
        else:
            reaction_block = self._compute_reaction_block(numbers, dist_mat)
            for label in self.ref_blocks:
                sim_iso, sim_rxn = self._get_similarity_to_ref(
                    isomer_block, reaction_block, label
                )
                combined_sim = sim_iso * sim_rxn
                results["similarities"][label] = combined_sim
                total_sim += combined_sim

        for label, sim in results["similarities"].items():
            results["probabilities"][label] = sim / (total_sim + 1e-12)

        return results


def relabel_configs(
    in_file: str,
    reference_configs: str,
    label_key: str = "species",
    use_topology: bool = True,
    **kwargs: Any,
) -> tuple[list[Atoms], list[Atoms]]:
    """Relabel configurations in a ``ConfigSet`` using ``GaussianCMLabeller``.

    Parameters
    ----------
    in_file : str
        Path to the input file containing configurations.
    reference_configs : str
        Path to the reference configurations file.
    label_key : str, default="species"
        Key in ``atoms.info`` used to read reference labels and store assigned labels.
    use_topology : bool, default=True
        Whether to use topology-based matching instead of combined Gaussian matching.
    **kwargs : Any
        Additional keyword arguments forwarded to ``GaussianCMLabeller``:

        - ``idx_org``: indices of the organic molecule atoms.
        - ``idx_h``: indices of the reacting H atoms.
        - ``threshold_isomer``: threshold for isomer matching.
        - ``threshold_reaction``: threshold for reaction matching.

    Returns
    -------
    tuple[list[ase.Atoms], list[ase.Atoms]]
        Tuple of ``(known_configs, unknown_configs)``.
    """
    logger.info(f"Starting {label_key} label check...")

    references = {at.info[label_key]: at for at in ConfigSet(reference_configs)}

    known_configs = []
    unknown_configs = []

    labeller = GaussianCMLabeller(references, **kwargs)

    for at in ConfigSet(in_file):
        if use_topology:
            new_label = labeller.match_by_topology(at)
        else:
            new_label = labeller.match_config(at)

        at.info[label_key] = new_label

        if new_label == "unknown":
            unknown_configs.append(at)
        else:
            known_configs.append(at)

    logger.info(
        f"{label_key} label check complete: {len(known_configs)} known + "
        f"{len(unknown_configs)} unknown configurations."
    )

    return known_configs, unknown_configs
