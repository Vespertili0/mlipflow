from __future__ import annotations

import logging
import random
from typing import TYPE_CHECKING

import numpy as np
from ase.mep import NEB
from quippy.descriptors import Descriptor
from wfl.configset import ConfigSet, OutputSpec
from wfl.map import map as wfl_map

if TYPE_CHECKING:
    from ase import Atoms

logger = logging.getLogger(__name__)


class NEBPairFinder:
    """Generate NEB pathways from a pool of structures using random or similarity-based selection.

    Attributes
    ----------
    structures : list of ase.Atoms
        List of ASE ``Atoms`` objects loaded from the input file.
    """

    def __init__(self, structures_file):
        """Initialise with a path to the structure file and log species statistics.

        Parameters
        ----------
        structures_file : str
            Path to the XYZ file containing structures.
        """
        self.structures = list(ConfigSet(structures_file))

        # Count and print structure statistics
        counts = {}
        for atoms in self.structures:
            species = atoms.info.get("species")
            counts[species] = counts.get(species, 0) + 1
        logger.info(f"Found structures: {counts}")

    def generate_pathway(
        self, initial_image: Atoms, final_image: Atoms, n_images=5, method="idpp"
    ):
        """Generate an interpolated NEB pathway between two images.

        Parameters
        ----------
        initial_image : ase.Atoms
            Reactant structure.
        final_image : ase.Atoms
            Product structure.
        n_images : int, default=5
            Number of intermediate images.
        method : str, default="idpp"
            ASE NEB interpolation method (e.g. ``"idpp"`` or ``"linear"``).

        Returns
        -------
        list of ase.Atoms
            List of ``Atoms`` objects representing the NEB band.
        """
        # Create a list of images for the band
        images = [initial_image]
        images.extend(initial_image.copy() for _ in range(n_images))
        images.append(final_image)

        # Setup NEB
        neb = NEB(images)
        neb.interpolate(method=method, apply_constraint=False)

        return images

    def generate_random(self, transition_string, n_pairings, n_images=5, method="idpp"):
        """Generate random NEB pathways for a specified transition.

        Parameters
        ----------
        transition_string : str
            Transition label in format ``"reactant -> product"``.
        n_pairings : int
            Number of random pathways to generate.
        n_images : int, default=5
            Number of intermediate images per pathway.
        method : str, default="idpp"
            Interpolation method forwarded to ``generate_pathway``.

        Returns
        -------
        list of list of ase.Atoms
            List of generated NEB pathways.
        """
        ok, reason = self.has_species_pair(transition_string)
        if not ok:
            logger.warning(
                "Skipping NEB pathway generation for '%s': %s",
                transition_string,
                reason,
            )
            return []

        start_pool, end_pool = self._get_pools_from_transition(transition_string)
        generated_pathways = []
        seen_pairs = set()
        for _ in range(n_pairings):
            # Try to find a unique pair
            start_image = None
            end_image = None

            # Simple retry mechanism to avoid duplicates
            for _attempt in range(100):
                start_image = random.choice(start_pool)
                end_image = random.choice(end_pool)

                # Check composition compatibility
                if (
                    start_image.get_chemical_formula()
                    != end_image.get_chemical_formula()
                ):
                    continue

                pair_id = (id(start_image), id(end_image))
                if pair_id not in seen_pairs:
                    seen_pairs.add(pair_id)
                    break
            else:
                logger.warning(
                    "Could not find unique, compatible pair after 100 attempts."
                )
                break
            pathway = self.generate_pathway(start_image, end_image, n_images, method)
            generated_pathways.append(pathway)

        return generated_pathways

    def generate_similarity_pathways(
        self,
        transition_string,
        n_pathways,
        descriptor_string,
        atom_slice=None,
        n_images=5,
        method="idpp",
    ):
        """Generate pathways based on highest structural similarity between pools.

        Parameters
        ----------
        transition_string : str
            Transition label in format ``"reactant -> product"``.
        n_pathways : int
            Number of top-similarity pathways to generate.
        descriptor_string : str
            SOAP descriptor string for similarity calculation.
        atom_slice : slice or None, optional
            Slice selecting atoms for descriptor calculation.
        n_images : int, default=5
            Number of intermediate images per pathway.
        method : str, default="idpp"
            Interpolation method forwarded to ``generate_pathway``.

        Returns
        -------
        list of list of ase.Atoms
            List of generated NEB pathways.
        """
        if atom_slice is None:
            atom_slice = slice(None)

        ok, reason = self.has_species_pair(transition_string)
        if not ok:
            logger.warning(
                "Skipping NEB pathway generation for '%s': %s",
                transition_string,
                reason,
            )
            return []

        start_pool, end_pool = self._get_pools_from_transition(transition_string)
        # Calculate similarity matrix between start and end pools
        sim_matrix = create_similarity_matrix(
            start_pool, descriptor_string, atom_slice, mols2=end_pool
        )

        # Identify top n_pathways indices (i, j) with largest values
        # Flatten matrix and sort indices
        flat_indices = np.argsort(sim_matrix.flatten())[::-1]  # Descending order

        generated_pathways = []
        seen_pairs = set()

        count = 0
        for idx in flat_indices:
            if count >= n_pathways:
                break

            i, j = np.unravel_index(idx, sim_matrix.shape)
            start_image = start_pool[i]
            end_image = end_pool[j]

            # Check composition compatibility
            if start_image.get_chemical_formula() != end_image.get_chemical_formula():
                continue

            # Check if pair has been processed
            pair_id = (id(start_image), id(end_image))
            if pair_id in seen_pairs:
                continue

            seen_pairs.add(pair_id)

            # Generate pathway
            pathway = self.generate_pathway(start_image, end_image, n_images, method)
            generated_pathways.append(pathway)
            count += 1

        if count < n_pathways:
            logger.warning(
                f"Only generated {count} pathways out of requested {n_pathways}."
            )

        return generated_pathways

    def has_species_pair(self, transition_string: str) -> tuple[bool, str]:
        """Check whether both species referenced in a transition string exist in the pool.

        Performs a lightweight label scan without allocating any descriptor arrays
        or ``Atoms`` copies. Intended as a pre-flight guard before any pairing logic.

        Parameters
        ----------
        transition_string : str
            Reaction label in format ``"reactant -> product"``.

        Returns
        -------
        tuple[bool, str]
            A 2-tuple of ``(True, "")`` if both species labels are present in
            ``self.structures``, or ``(False, reason)`` describing why the string
            is malformed or which label is missing.
        """
        try:
            start_label, end_label = map(str.strip, transition_string.split("->"))
        except ValueError:
            return (
                False,
                f"Malformed transition string: '{transition_string}' (expected 'label1 -> label2')",
            )

        available = {atoms.info.get("species") for atoms in self.structures}

        if start_label not in available:
            return False, f"Missing reactant species '{start_label}' in structure pool"
        if end_label not in available:
            return False, f"Missing product species '{end_label}' in structure pool"

        return True, ""

    def _get_pools_from_transition(self, transition_string):
        """Extract and validate reactant and product pools from a transition string.

        Parameters
        ----------
        transition_string : str
            Label in format ``"reactant -> product"``.

        Returns
        -------
        tuple[list[ase.Atoms], list[ase.Atoms]]
            Pair of ``(start_pool, end_pool)`` lists of ``Atoms`` objects.
        """
        try:
            start_label, end_label = map(str.strip, transition_string.split("->"))
        except ValueError:
            raise ValueError(
                "Transition string must be in format 'label1 -> label2'"
            ) from None

        start_pool = [
            atoms
            for atoms in self.structures
            if atoms.info.get("species") == start_label
        ]
        end_pool = [
            atoms for atoms in self.structures if atoms.info.get("species") == end_label
        ]

        if not start_pool:
            raise ValueError(f"No structures found with label '{start_label}'")
        if not end_pool:
            raise ValueError(f"No structures found with label '{end_label}'")

        return start_pool, end_pool


def create_similarity_matrix(mols1, descriptor_string, atom_slice=None, mols2=None):
    """Create a normalised dot-product similarity matrix using a SOAP descriptor.

    Parameters
    ----------
    mols1 : list of ase.Atoms
        First list of ``Atoms`` objects.
    descriptor_string : str
        SOAP descriptor specification string for ``quippy``.
    atom_slice : slice or None, optional
        Slice selecting atoms for descriptor calculation.
    mols2 : list of ase.Atoms or None, optional
        Second list of ``Atoms`` objects. If ``None``, computes self-similarity of ``mols1``.

    Returns
    -------
    np.ndarray
        Calculated similarity matrix (normalised dot product).
    """
    if atom_slice is None:
        atom_slice = slice(None)

    desc = Descriptor(descriptor_string)

    soaps1 = [desc.calc_descriptor(m[atom_slice]).flatten() for m in mols1]
    X1 = np.array(soaps1)
    norms1 = np.linalg.norm(X1, axis=1, keepdims=True)
    X1_norm = X1 / norms1

    if mols2 is None:
        return np.dot(X1_norm, X1_norm.T)

    soaps2 = [desc.calc_descriptor(m[atom_slice]).flatten() for m in mols2]
    X2 = np.array(soaps2)
    norms2 = np.linalg.norm(X2, axis=1, keepdims=True)
    X2_norm = X2 / norms2

    return np.dot(X1_norm, X2_norm.T)


def create_neb_pairs(
    xyz_file: str,
    rxn_constraints_dict: dict,
    method: str = "similarity",
    n_pathways: int = 10,
    n_images: int = 9,
    descriptor_string: str | None = None,
    atom_slice: slice | None = None,
) -> list:
    """Generate NEB pathways for a set of reactions using similarity or random pairing.

    Parameters
    ----------
    xyz_file : str
        Path to the XYZ file containing reactant and product pools.
    rxn_constraints_dict : dict
        Mapping from reaction strings (e.g. ``"slab+ads -> slab_ads"``) to lists
        of ASE constraints (e.g. ``[FixAtoms(indices=[...])]``).
    method : {"similarity", "random"}, default="similarity"
        Pairing strategy to use.
    n_pathways : int, default=10
        Number of pathways to generate per reaction.
    n_images : int, default=9
        Number of intermediate NEB images per pathway.
    descriptor_string : str or None, optional
        SOAP descriptor string; required when ``method="similarity"``.
    atom_slice : slice or None, optional
        Slice of atoms used for descriptor calculation. Defaults to ``slice(None)``.

    Returns
    -------
    list
        List of ``wfl_map`` outputs (one ``ConfigSet`` per reaction) containing the
        generated pathways with constraints applied.

    Raises
    ------
    ValueError
        If ``method`` is not ``"similarity"`` or ``"random"``, or if
        ``method="similarity"`` and ``descriptor_string`` is ``None``.
    """
    if atom_slice is None:
        atom_slice = slice(None)

    if method not in ["similarity", "random"]:
        raise ValueError(
            f"Invalid method '{method}'. tailored options: 'similarity', 'random'"
        )

    if method == "similarity" and descriptor_string is None:
        raise ValueError("descriptor_string must be provided for similarity method")

    npf = NEBPairFinder(xyz_file)

    def apply_constraints(at, constraint_list):
        if isinstance(at, list):
            for a in at:
                a.constraints = constraint_list
        else:
            at.constraints = constraint_list
        return at

    mapped_results = []
    for rxn_string, constraint_list in rxn_constraints_dict.items():
        try:
            if method == "similarity":
                paths = npf.generate_similarity_pathways(
                    transition_string=rxn_string,
                    n_pathways=n_pathways,
                    descriptor_string=descriptor_string,
                    atom_slice=atom_slice,
                    n_images=n_images,
                )
            elif method == "random":
                paths = npf.generate_random(
                    transition_string=rxn_string,
                    n_pairings=n_pathways,
                    n_images=n_images,
                )
        except ValueError as exc:
            logger.warning(
                "Skipping NEB pairing for '%s' due to unexpected error: %s",
                rxn_string,
                exc,
            )
            continue

        if not paths:
            logger.warning(
                "Skipping wfl_map for '%s': no pathways were generated.", rxn_string
            )
            continue

        mapped_results.append(
            wfl_map(
                inputs=ConfigSet(paths),
                outputs=OutputSpec(),
                map_func=apply_constraints,
                args=[constraint_list],
            )
        )

    return mapped_results
