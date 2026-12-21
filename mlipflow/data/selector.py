from __future__ import annotations

import logging
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from wfl.configset import ConfigSet, OutputSpec
from wfl.descriptors import quippy
from wfl.map import map as wfl_map
from wfl.select.by_descriptor import (
    CUR_conf_global,
    prep_descs_and_exclude,
    write_selected_and_clean,
)
from wfl.select.flat_histogram import biased_select_conf

from mlipflow.utils import find_robust_elbow

logger = logging.getLogger(__name__)


class ConfigurationSelector:
    """Two-stage descriptor-based configuration selector (CUR, histogram, and FPS).

    Attributes
    ----------
    inputs : ConfigSet
        Input configuration pool.
    output_prefix : str
        Prefix for output XYZ and diagnostic plot files.
    rng : numpy.random.Generator
        Random number generator used for stochastic sampling.
    global_desc : list or ConfigSet or None
        Configurations populated with global averaged descriptors.
    desc_key : str
        Key under which descriptors are stored in ``atoms.info``.
    """

    def __init__(
        self, inputs: ConfigSet | list[Any], output_prefix: str, seed: int = 10
    ):
        """Initialise the ``ConfigurationSelector``.

        Parameters
        ----------
        inputs : ConfigSet or list of ase.Atoms
            Input configurations.
        output_prefix : str
            Prefix for output files.
        seed : int, default=10
            Random seed for reproducibility.
        """
        self.inputs = ConfigSet(inputs)
        self.output_prefix = output_prefix
        self.rng = np.random.default_rng(seed)
        self.global_desc = None
        self.desc_key = "SOAP"

    def _get_average_desc(self, at: Any, descriptor_key: str) -> Any:
        at_desc = at.arrays.pop(descriptor_key)
        at_desc = np.sum(at_desc, axis=0)
        at_desc /= np.linalg.norm(at_desc)
        at.info[descriptor_key] = at_desc
        return at

    def calculate_global_descriptors(
        self, descs: list[str], key: str = "SOAP", write_xyz: bool = False
    ) -> ConfigSet:
        """Calculate global averaged descriptors (e.g. SOAP) for input configurations.

        Parameters
        ----------
        descs : list of str
            Descriptor specification strings passed to ``quippy``.
        key : str, default="SOAP"
            Key to store the descriptors in ``atoms.info`` / ``atoms.arrays``.
        write_xyz : bool, default=False
            Whether to write the global descriptors to an XYZ file.

        Returns
        -------
        ConfigSet or list of ase.Atoms
            Configurations with calculated global descriptors.
        """
        self.desc_key = key

        # Local Descriptors
        mols_desc_local = quippy.calculate(
            self.inputs, OutputSpec(), descs=descs, key=self.desc_key, per_atom=True
        )

        # Global Average Descriptors
        if write_xyz:
            out = OutputSpec(f"{self.output_prefix}_global_desc.xyz")
        else:
            out = OutputSpec()

        self.global_desc = wfl_map(
            inputs=mols_desc_local,
            outputs=out,
            map_func=self._get_average_desc,
            args=[self.desc_key],
        )
        if not write_xyz:
            # Force realization to list to allow multiple passes
            # We store it as a list because ConfigSet might be single-pass
            self.global_desc = list(self.global_desc)

        return self.global_desc

    def _ensure_descriptors_calculated(self):
        if self.global_desc is None:
            logger.warning(
                "Global descriptors have not been calculated. Call 'calculate_global_descriptors' first."
            )
            raise RuntimeError(
                "Global descriptors have not been calculated. Call 'calculate_global_descriptors' first."
            )

    def greedy_fps_with_tracking(
        self,
        inputs: ConfigSet,
        outputs: OutputSpec,
        num: int,
        at_descs: np.ndarray | None = None,
        at_descs_info_key: str | None = None,
        keep_descriptor_info: bool = True,
        exclude_list: list[int] | None = None,
        prev_selected_descs: list[Any] | np.ndarray | None = None,
        O_N_sq: bool = False,
        _verbose: bool = False,
    ) -> tuple[ConfigSet, list[float]]:
        """Run Farthest Point Sampling (FPS) while recording minimum distances.

        Parameters
        ----------
        inputs : ConfigSet
            Input configurations.
        outputs : OutputSpec
            Output specification receiving the selected configurations.
        num : int
            Number of configurations to select.
        at_descs : np.ndarray or None, optional
            Pre-calculated descriptor array.
        at_descs_info_key : str or None, optional
            Key in ``atoms.info`` where descriptors are stored.
        keep_descriptor_info : bool, default=True
            Whether to retain descriptor vectors in selected configurations.
        exclude_list : list of int or None, optional
            Indices excluded from selection.
        prev_selected_descs : list or np.ndarray or None, optional
            Descriptors of previously selected configurations used to seed FPS.
        O_N_sq : bool, default=False
            Whether to use the full ``O(N^2)`` similarity matrix path.
        _verbose : bool, default=False
            Reserved verbosity flag.

        Returns
        -------
        tuple[ConfigSet, list[float]]
            Tuple of ``(selected_configs, min_distances)``.
        """
        if outputs.all_written():
            return outputs.to_ConfigSet(), []

        if prev_selected_descs is not None and not isinstance(
            prev_selected_descs, np.ndarray
        ):
            prev_selected_descs = np.asarray(prev_selected_descs)

        # Default key if not provided
        if at_descs_info_key is None:
            at_descs_info_key = self.desc_key

        # Use the original WFL helper to handle exclusion and descriptor extraction
        at_descs, exclude_ind_list = prep_descs_and_exclude(
            inputs, at_descs, at_descs_info_key, exclude_list
        )

        n_avail = at_descs.shape[1] - len(exclude_ind_list)
        if n_avail < num:
            logger.warning(
                f"Asked for {num} configs but only {n_avail} are available. "
                f"Adjusting requested number to {n_avail}!!!"
            )
            num = n_avail

        min_distances = []
        max_similarity = 2.0

        # --- BLOCK: O(N^2) Path ---
        if O_N_sq:
            if prev_selected_descs is not None and len(prev_selected_descs) > 0:
                lhs = np.vstack([prev_selected_descs, at_descs.T])
                n_prev = len(prev_selected_descs)
            else:
                lhs = at_descs.T
                n_prev = 0

            similarities = np.matmul(lhs, at_descs)
            similarities[:, exclude_ind_list] = max_similarity + 1.0

            if n_prev == 0:
                p = np.ones(similarities.shape[1])
                p[exclude_ind_list] = 0.0
                p /= np.sum(p)
                first_idx = self.rng.choice(range(similarities.shape[1]), p=p)
                selected_indices = [first_idx]
                sims_to_nearest = similarities[first_idx].copy()
                sims_to_nearest[first_idx] = max_similarity + 1.0
                min_distances.append(0.0)
            else:
                selected_indices = []
                sims_to_nearest = np.max(similarities[:n_prev], axis=0)

            while len(selected_indices) < num:
                farthest_available = np.argmin(sims_to_nearest)

                # Distance capture
                val = 1.0 - sims_to_nearest[farthest_available]
                min_distances.append(np.sqrt(2.0 * val) if val > 0 else 0.0)

                selected_indices.append(farthest_available)
                if len(selected_indices) < num:
                    np.maximum(
                        sims_to_nearest,
                        similarities[farthest_available + n_prev],
                        out=sims_to_nearest,
                    )
                    sims_to_nearest[farthest_available] = max_similarity + 1.0

        # --- BLOCK: Memory-Efficient Path ---
        else:
            if prev_selected_descs is not None and len(prev_selected_descs) > 0:
                selected_indices = []
                sims_to_nearest = np.max(prev_selected_descs @ at_descs, axis=0)
            else:
                p = np.ones(at_descs.shape[1])
                p[exclude_ind_list] = 0.0
                p /= np.sum(p)
                first_idx = self.rng.choice(range(at_descs.shape[1]), p=p)
                selected_indices = [first_idx]
                sims_to_nearest = (at_descs[:, first_idx].T @ at_descs).copy()
                sims_to_nearest[first_idx] = max_similarity
                min_distances.append(0.0)

            sims_to_nearest[exclude_ind_list] = max_similarity

            while len(selected_indices) < num:
                farthest_available = np.argmin(sims_to_nearest)

                # Distance capture
                val = 1.0 - sims_to_nearest[farthest_available]
                min_distances.append(np.sqrt(2.0 * val) if val > 0 else 0.0)

                selected_indices.append(farthest_available)
                if len(selected_indices) < num:
                    similarity_row = at_descs[:, farthest_available].T @ at_descs
                    np.maximum(sims_to_nearest, similarity_row, out=sims_to_nearest)
                    sims_to_nearest[exclude_ind_list] = max_similarity
                    sims_to_nearest[farthest_available] = max_similarity

        write_selected_and_clean(
            inputs, outputs, selected_indices, at_descs_info_key, keep_descriptor_info
        )

        return outputs.to_ConfigSet(), min_distances

    def select_by_cur(self, num: int, inputs: ConfigSet | None = None, **kwargs) -> Any:
        """Select configurations using CUR decomposition.

        Parameters
        ----------
        num : int
            Number of configurations to select.
        inputs : ConfigSet or None, optional
            Input configurations. Defaults to ``self.global_desc``.
        **kwargs : Any
            Additional keyword arguments forwarded to
            ``wfl.select.by_descriptor.CUR_conf_global``.

        Returns
        -------
        ConfigSet
            Selected configurations.
        """
        self._ensure_descriptors_calculated()
        inputs = inputs or self.global_desc
        return CUR_conf_global(
            inputs,
            OutputSpec(),
            at_descs_info_key=self.desc_key,
            num=num,
            rng=self.rng,
            **kwargs,
        )

    def select_by_histogram(
        self, num: int, info_field: str, inputs: ConfigSet | None = None, **kwargs
    ) -> Any:
        """Select configurations based on a flat histogram of an ``atoms.info`` field.

        Parameters
        ----------
        num : int
            Number of configurations to select.
        info_field : str
            Key in ``atoms.info`` used to construct the histogram.
        inputs : ConfigSet or None, optional
            Input configurations. Defaults to ``self.global_desc``.
        **kwargs : Any
            Additional keyword arguments forwarded to
            ``wfl.select.flat_histogram.biased_select_conf``.

        Returns
        -------
        ConfigSet
            Selected configurations.
        """
        self._ensure_descriptors_calculated()
        inputs = inputs or self.global_desc
        return biased_select_conf(
            inputs, OutputSpec(), num=num, info_field=info_field, rng=self.rng, **kwargs
        )

    def select_optimal_n(self, max_n: int = 1000) -> tuple[int, list[float]]:
        """Determine the optimal number of configurations using FPS and the elbow method.

        Parameters
        ----------
        max_n : int, default=1000
            Maximum number of configurations to evaluate.

        Returns
        -------
        tuple[int, list[float]]
            Tuple of ``(n_optimal, distances)``.
        """
        self._ensure_descriptors_calculated()
        logger.info(f"Running FPS to find optimal N (max {max_n})...")
        _fps_out, distances = self.greedy_fps_with_tracking(
            inputs=self.global_desc,
            outputs=OutputSpec(),
            num=max_n,
            at_descs_info_key=self.desc_key,
        )

        n_optimal = find_robust_elbow(distances)

        # Round up to nearest multiple of 20
        n_optimal = round((1.1 * n_optimal) / 20) * 20

        logger.info(f"Optimal N determined: {n_optimal}")

        return n_optimal, distances

    def get_descriptors_from_configset(self, confs: Any) -> np.ndarray:
        """Extract descriptor vectors from a ``ConfigSet`` for seeding FPS.

        Parameters
        ----------
        confs : ConfigSet or Iterable of ase.Atoms
            Configurations carrying ``self.desc_key`` in ``atoms.info``.

        Returns
        -------
        np.ndarray
            Stacked descriptor matrix.
        """
        descs = [at.info[self.desc_key] for at in confs if self.desc_key in at.info]
        return np.array(descs)

    def select_final(
        self, n_optimal: int, info_field: str, **kwargs
    ) -> tuple[Any, Any, Any]:
        """Perform final selection combining CUR, histogram, and FPS sampling.

        Parameters
        ----------
        n_optimal : int
            Total number of configurations to select.
        info_field : str
            ``atoms.info`` field used for flat-histogram selection.
        **kwargs : Any
            Additional keyword arguments routed into CUR or histogram selection.

        Returns
        -------
        tuple
            Tuple of ``(cur_selected, hist_selected, fps_selected)``.
        """
        self._ensure_descriptors_calculated()
        logger.info(f"Performing final selection for N={n_optimal}...")
        n_cur = int(0.4 * n_optimal)
        n_hist = int(0.2 * n_optimal)
        n_fps = n_optimal - n_cur - n_hist  # Remainder to FPS

        # Distribute kwargs
        cur_keys = [
            "at_descs",
            "at_descs_info_key",
            "kernel_exp",
            "stochastic",
            "rng",
            "keep_descriptor_info",
            "exclude_list",
            "center",
            "leverage_score_key",
        ]
        hist_keys = [
            "kT",
            "bins",
            "by_bin",
            "replace",
            "verbose",
        ]  # info_field, num, rng are handled explicitly or via self

        cur_kwargs = {k: v for k, v in kwargs.items() if k in cur_keys}
        hist_kwargs = {k: v for k, v in kwargs.items() if k in hist_keys}

        # 1. CUR
        logger.info(f"Selecting {n_cur} via CUR...")
        cur_selected = self.select_by_cur(n_cur, **cur_kwargs)

        # 2. Hist
        logger.info(f"Selecting {n_hist} via Histogram...")
        hist_selected = self.select_by_histogram(
            n_hist, info_field=info_field, **hist_kwargs
        )

        # Combine selected descriptors for FPS exclusion/initialization
        prev_descs = [at.info[self.desc_key] for at in cur_selected]
        prev_descs.extend([at.info[self.desc_key] for at in hist_selected])

        prev_descs = np.array(prev_descs)

        # 3. FPS
        logger.info(f"Selecting {n_fps} via FPS (with prior knowledge)...")
        fps_selected, _ = self.greedy_fps_with_tracking(
            inputs=self.global_desc,
            outputs=OutputSpec(),
            num=n_fps,
            at_descs_info_key=self.desc_key,
            prev_selected_descs=prev_descs,
        )
        OutputSpec(f"{self.output_prefix}_final_selection.xyz").write(
            ConfigSet([cur_selected, hist_selected, fps_selected])
        )

        return cur_selected, hist_selected, fps_selected

    def plot_elbow(self, distances, n_optimal):
        """Save an FPS distance elbow plot marking ``n_optimal``.

        Parameters
        ----------
        distances : Sequence of float
            FPS minimum-distance curve.
        n_optimal : int
            Selected optimal sample count highlighted with a vertical marker.
        """
        plt.figure(figsize=(6, 4))
        plt.plot(range(1, len(distances) + 1), distances, label="FPS Distance")
        plt.axvline(
            x=n_optimal, color="r", linestyle="--", label=f"Optimal N = {n_optimal}"
        )
        plt.xlabel("Number of Configurations")
        plt.ylabel("Distance")
        plt.title("Elbow Test for Optimal Selection Number")
        plt.legend()
        plt.grid(True)
        plt.savefig(f"{self.output_prefix}_elbow_plot.png")
        plt.close()

    def run_two_stage_selection(
        self,
        n_optimal: int | None = None,
        n_max: int = 1000,
        info_field: str | None = None,
        **kwargs,
    ) -> tuple[Any, Any, Any]:
        """Orchestrate two-stage configuration selection.

        If ``n_optimal`` is provided, skips the FPS elbow search. Requires
        ``calculate_global_descriptors`` to have been called beforehand.

        Parameters
        ----------
        n_optimal : int or None, optional
            Optimal number of configurations to select.
        n_max : int, default=1000
            Maximum number of configurations for the elbow search.
        info_field : str or None, optional
            ``atoms.info`` field required for histogram selection.
        **kwargs : Any
            Additional keyword arguments forwarded to ``select_final``.

        Returns
        -------
        tuple
            Tuple of ``(cur_selected, hist_selected, fps_selected)``.
        """
        self._ensure_descriptors_calculated()

        if n_optimal is None:
            n_optimal, _distances = self.select_optimal_n(max_n=n_max)

        if info_field is None:
            raise ValueError(
                "info_field is required for the histogram selection part of the two-stage strategy."
            )

        return self.select_final(n_optimal, info_field=info_field, **kwargs)
