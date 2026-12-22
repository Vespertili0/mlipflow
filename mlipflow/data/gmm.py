"""Legacy PyTorch Gaussian Mixture Model (GMM) utilities.

Notes
-----
This module is retained for legacy compatibility with ``GMMLabelChecker`` and
``species_chunked_louvain_clustering``. Primary active-learning uncertainty
quantification has migrated to ``PerElementLLPR`` in ``mlipflow.data.llpr``.
"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING

import torch

from mlipflow.utils import find_robust_elbow

if TYPE_CHECKING:
    import ase
    import mace.calculators
    import numpy as np

logger = logging.getLogger(__name__)


class TorchGMM:
    """Gaussian Mixture Model (GMM) implemented in PyTorch with full covariances.

    Retained for legacy compatibility; see ``mlipflow.data.llpr.PerElementLLPR``
    for the primary active-learning UQ estimator.
    """

    def __init__(
        self,
        n_components: int,
        n_features: int,
        device: str = "cuda",
        jitter: float = 1e-4,
        dtype: torch.dtype = torch.float32,
    ):
        """Initialise the ``TorchGMM``.

        Parameters
        ----------
        n_components : int
            Number of Gaussian mixture components ``K``.
        n_features : int
            Input feature dimensionality ``D``.
        device : str, default="cuda"
            PyTorch device for parameter tensors.
        jitter : float, default=1e-4
            Diagonal regularisation added to covariance matrices for stability.
        dtype : torch.dtype, default=torch.float32
            Floating-point precision used for model parameters.
        """
        self.K = n_components
        self.D = n_features
        self.device = device
        self.jitter = jitter  # for numerical stability of covariance matrices
        self.dtype = dtype

        # Initialise parameters with explicit dtype
        self.mu = torch.randn(self.K, self.D, device=device, dtype=self.dtype)
        self.sigma = torch.stack(
            [torch.eye(self.D, device=device, dtype=self.dtype) for _ in range(self.K)]
        )
        self.pi = torch.ones(self.K, device=device, dtype=self.dtype) / self.K
        self._eye_jitter = (
            torch.eye(self.D, device=device, dtype=self.dtype) * self.jitter
        )

    def _component_log_pdf(self, x):
        x = x.to(self.dtype)
        sigma_reg = self.sigma + self._eye_jitter
        diff = x.unsqueeze(1) - self.mu.unsqueeze(
            0
        )  # Shape: (N, K, D), where N is the number of samples in x

        # Compute Cholesky decomposition for each component's covariance matrix, LxL^T = sigma_reg
        L = torch.linalg.cholesky(sigma_reg)  # Shape: (K, D, D)

        # Solve K batched triangular systems L @ Y = diff^T with RHS shape (K, D, N)
        y = torch.linalg.solve_triangular(
            L, diff.permute(1, 2, 0), upper=False
        )  # Shape: (K, D, N)

        # Calculate quadrance (Mahalanobis distance squared): Shape (N, K)
        quadrance = torch.sum(y**2, dim=1).T

        # Calculate log determinant and normalisation constant
        log_det = 2 * torch.sum(torch.log(torch.diagonal(L, dim1=-2, dim2=-1)), dim=-1)

        # Calculate log normalisation. `math.pi` avoids PyTorch scalar upcasting issues.
        pi_term = self.D * math.log(2 * math.pi)
        log_norm = -0.5 * (pi_term + log_det)

        # Return log probabilities. unsqueeze(0) broadcasts log_norm across N
        return -0.5 * quadrance + log_norm.unsqueeze(0)

    def fit(self, x: torch.Tensor, iters: int = 100):
        """Fit the GMM parameters via Expectation-Maximisation (EM).

        Parameters
        ----------
        x : torch.Tensor
            Training data of shape ``(N_samples, N_features)``.
        iters : int, default=100
            Number of EM iterations to run.
        """
        x = x.to(self.dtype)
        # Handle K=1 separately to avoid unnecessary loops
        if self.K == 1:
            self.mu = torch.mean(x, dim=0, keepdim=True)
            diff = x - self.mu
            self.sigma = (torch.mm(diff.t(), diff) / x.shape[0]).unsqueeze(0)
            self.pi = torch.tensor([1.0], device=self.device, dtype=self.dtype)
            return

        # Expectation-Maximisation Loop
        for _ in range(iters):
            # E-Step
            # Get the log likelihoods
            log_probs = self._component_log_pdf(x)
            # Add log(prior) -> equivalent to multiplying in normal space
            weighted_log_probs = log_probs + torch.log(self.pi)
            # The Log-Sum-Exp Trick for the denominator
            log_resp = weighted_log_probs - torch.logsumexp(
                weighted_log_probs, dim=1, keepdim=True
            )
            # Convert back to standard probability space [0, 1]
            resp = torch.exp(log_resp)

            # M-Step
            # Calculate effective number of points in each cluster
            N_k = resp.sum(dim=0) + 1e-6
            # Update Priors (pi)
            self.pi = N_k / x.shape[0]
            # Update Means (mu)
            self.mu = torch.mm(resp.t(), x) / N_k.unsqueeze(1)
            # Update Covariances (sigma)
            diff = x.unsqueeze(1) - self.mu.unsqueeze(0)
            self.sigma = torch.einsum("nki,nkj,nk->kij", diff, diff, resp) / N_k.view(
                -1, 1, 1
            )

    def score(self, x: torch.Tensor) -> torch.Tensor:
        """Compute the log-likelihood of each sample under the mixture model.

        Parameters
        ----------
        x : torch.Tensor
            Input data of shape ``(N_samples, N_features)``.

        Returns
        -------
        torch.Tensor
            Log-likelihood of each sample with shape ``(N_samples,)``.
        """
        x = x.to(self.dtype)
        log_probs = self._component_log_pdf(x)

        return torch.logsumexp(log_probs + torch.log(self.pi), dim=1)

    def posterior_log_probs(self, x: torch.Tensor) -> torch.Tensor:
        """Compute log posterior probabilities ``log P(k | x)`` using log-sum-exp.

        Parameters
        ----------
        x : torch.Tensor
            Input data of shape ``(N_samples, N_features)``.

        Returns
        -------
        torch.Tensor
            Log posterior probabilities of shape ``(N_samples, K)``.
        """
        x = x.to(self.dtype)
        log_probs = self._component_log_pdf(x)  # (N, K)
        weighted = log_probs + torch.log(self.pi)  # (N, K)
        # Subtract log-sum-exp over components → normalised log posteriors
        return weighted - torch.logsumexp(weighted, dim=1, keepdim=True)  # (N, K)

    def calculate_bic(self, x: torch.Tensor) -> float:
        """Calculate the Bayesian Information Criterion (BIC) for the current model.

        Parameters
        ----------
        x : torch.Tensor
            Input data of shape ``(N_samples, N_features)``.

        Returns
        -------
        float
            Computed BIC value.
        """
        x = x.to(self.dtype)
        N = x.shape[0]
        # Number of free parameters for FULL covariance
        num_params = self.K * (self.D + self.D * (self.D + 1) / 2) + (self.K - 1)

        log_likelihood = self.score(x).sum()
        bic = num_params * math.log(N) - 2 * log_likelihood

        return bic.item()


def train_gmm(
    X_reduced: torch.Tensor,
    k: int | None = None,
    max_k: int = 30,
    n_init: int = 5,
    n_iters: int = 100,
    device: str = "cuda",
) -> TorchGMM:
    """Train a Gaussian Mixture Model on PCA-reduced features.

    If ``k`` is provided, fits a GMM with exactly ``k`` components using
    ``n_init`` restarts and returns the model with the best log-likelihood.
    If ``k`` is ``None``, sweeps from ``K=1`` to ``max_k`` and selects the
    optimal ``K`` via the BIC elbow method.

    Parameters
    ----------
    X_reduced : torch.Tensor
        PCA-reduced features of shape ``(N_samples, n_components)``.
    k : int or None, optional
        Fixed number of components. If ``None``, sweeps up to ``max_k``.
    max_k : int, default=30
        Maximum ``K`` to evaluate when ``k`` is ``None``.
    n_init : int, default=5
        Number of random initialisations per ``K``.
    n_iters : int, default=100
        Maximum EM iterations per fit.
    device : str, default="cuda"
        PyTorch device string.

    Returns
    -------
    TorchGMM
        Best fitted ``TorchGMM`` instance.
    """
    logger.info("Running GMM-Fitting ...")

    # Determine the range of K to test
    k_range = [k] if k is not None else range(1, max_k + 1)

    bic_history = []
    gmm_history = []

    for current_k in k_range:
        best_init_ll = float("-inf")
        best_init_gmm = None

        # Run EM multiple times for this K to avoid local optima
        for _attempt in range(n_init):
            gmm = TorchGMM(
                n_components=current_k, n_features=X_reduced.shape[1], device=device
            )
            gmm.fit(X_reduced, iters=n_iters)

            # Score this specific initialisation
            with torch.no_grad():
                ll = gmm.score(X_reduced).sum().item()

            # Keep the best initialisation for this K
            if ll > best_init_ll:
                best_init_ll = ll
                best_init_gmm = gmm

        # If we are doing a BIC sweep, calculate BIC directly from best_init_ll
        if k is None:
            num_params = current_k * (
                best_init_gmm.D + best_init_gmm.D * (best_init_gmm.D + 1) / 2
            ) + (current_k - 1)
            bic = num_params * math.log(X_reduced.shape[0]) - 2.0 * best_init_ll
            bic_history.append((current_k, bic))
            gmm_history.append(best_init_gmm)
            logger.info(f"  GMM-Fit: K={current_k} (Best of {n_init}) | BIC: {bic:.2f}")
        else:
            # We just wanted one specific K, return its best initialisation immediately
            logger.info(f"  GMM-Fit: Fixed K={current_k} (Best of {n_init} attempts)")
            return best_init_gmm

    # If we get here, k was None and we did a full sweep. Find the elbow.
    bics = [b for (k_val, b) in bic_history]

    # We use start_idx=0 since max_k is usually small, so we want to search the entire curve
    optimal_k_idx = find_robust_elbow(bics, start_idx=0) - 1
    logger.info(
        f"Best GMM with K={bic_history[optimal_k_idx][0]} "
        f"and BIC={bic_history[optimal_k_idx][1]:.2f}"
    )

    # Retrieve the best GMM at the elbow point
    return gmm_history[optimal_k_idx]


def extract_species_labels(configs: list[ase.Atoms]) -> list[str]:
    """Read ``atoms.info['species']`` from each configuration and return sorted unique labels.

    Parameters
    ----------
    configs : list of ase.Atoms
        List of ASE ``Atoms`` objects carrying ``atoms.info['species']``.

    Returns
    -------
    list of str
        Sorted list of unique species label strings.

    Raises
    ------
    ValueError
        If any configuration is missing the ``"species"`` info key.
    """
    labels = []
    for at in configs:
        sp = at.info.get("species")
        if sp is None:
            raise ValueError(
                f"Config is missing 'species' in atoms.info. "
                f"Formula: {at.get_chemical_formula()}"
            )
        labels.append(sp)
    unique = sorted(set(labels))
    logger.info(f"Found {len(unique)} species labels: {unique}")
    return unique


def compute_descriptors(
    configs: list[ase.Atoms],
    calc: mace.calculators.MACECalculator,
    device: str,
    dtype: torch.dtype,
    atom_indices: slice | list[int] | np.ndarray | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-atom MACE descriptors in padded and flattened tensor forms.

    Parameters
    ----------
    configs : list of ase.Atoms
        Configurations to evaluate.
    calc : mace.calculators.MACECalculator
        Initialised MACE calculator exposing ``get_descriptors``.
    device : str
        PyTorch device string.
    dtype : torch.dtype
        Target floating-point tensor dtype.
    atom_indices : slice, list of int, np.ndarray, or None, optional
        Optional subset of atom indices (e.g. ``slice(48, None)``).

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        Pair ``(X_padded, X_flat)`` of shapes ``(N_configs, A_max, D)`` and
        ``(N_total_atoms, D)``.
    """
    if not isinstance(configs, list):
        configs = list(configs)

    logger.info(f"Computing descriptors for {len(configs)} configurations...")
    # Default to a slice that includes everything if nothing is provided
    if atom_indices is None:
        atom_indices = slice(None)

    # Slice the numpy array BEFORE tensor conversion and device transfer
    raw = [
        torch.from_numpy(calc.get_descriptors(at)[atom_indices]).to(
            device=device, dtype=dtype
        )
        for at in configs
    ]

    A_max = max(t.shape[0] for t in raw)
    D = raw[0].shape[1]

    # 1. Build flat tensor directly
    X_flat = torch.cat(raw, dim=0)

    # 2. Build padded tensor
    logger.info(f"Building padded tensor with shape ({len(configs)}, {A_max}, {D})...")
    X_padded = torch.zeros(len(configs), A_max, D, device=device, dtype=dtype)
    for i, t in enumerate(raw):
        X_padded[i, : t.shape[0], :] = t

    return X_padded, X_flat


def project_with_pca(
    X_padded: torch.Tensor, pca_V: torch.Tensor, pca_mean: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project a padded descriptor tensor into a pre-fitted PCA space.

    Parameters
    ----------
    X_padded : torch.Tensor
        Padded descriptor tensor of shape ``(N, A_max, D)``.
    pca_V : torch.Tensor
        PCA projection matrix.
    pca_mean : torch.Tensor
        Per-feature mean vector.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        Tuple ``(X_proj_padded, mask)``.
    """
    logger.info("Projecting descriptors into PCA space...")

    mask = torch.any(X_padded != 0, dim=-1)
    valid = X_padded[mask]
    centred = valid - pca_mean
    projected = torch.mm(centred, pca_V)

    n_comp = pca_V.shape[1]
    X_proj = torch.zeros(
        X_padded.shape[0],
        X_padded.shape[1],
        n_comp,
        device=X_padded.device,
        dtype=X_padded.dtype,
    )
    X_proj[mask] = projected
    return X_proj, mask


def evaluate_structure_metric(
    gmm: TorchGMM,
    X_padded: torch.Tensor,
    pca_V: torch.Tensor,
    pca_mean: torch.Tensor,
    metric: str = "log_likelihood",
) -> torch.Tensor:
    """Evaluate structure-level GMM metrics using min-pooling over atoms.

    Parameters
    ----------
    gmm : TorchGMM
        Trained GMM instance.
    X_padded : torch.Tensor
        Padded atom descriptors of shape ``(N_structures, N_atoms_max, N_channels)``.
    pca_V : torch.Tensor
        PCA projection matrix from the training set.
    pca_mean : torch.Tensor
        Feature mean vector from the training set.
    metric : {"log_likelihood", "posterior"}, default="log_likelihood"
        Metric to evaluate per atom before min-pooling.

    Returns
    -------
    torch.Tensor
        1-D tensor of shape ``(N_structures,)`` containing structure-level scores.
    """
    logger.info(f"Evaluating structure-level GMM metrics using {metric}...")
    device = X_padded.device
    dtype = X_padded.dtype

    # Project into PCA space
    X_proj, mask = project_with_pca(X_padded, pca_V, pca_mean)
    n_structures, n_atoms_max = mask.shape
    valid_proj = X_proj[mask]

    # Get atomic scores from the GMM
    with torch.no_grad():
        if metric == "log_likelihood":
            atomic_scores_flat = gmm.score(valid_proj)
        elif metric == "posterior":
            log_post = gmm.posterior_log_probs(valid_proj)
            max_log_post, _ = torch.max(log_post, dim=1)
            atomic_scores_flat = torch.exp(max_log_post)
        else:
            raise ValueError(f"Unknown metric: {metric}")

    # Scatter valid scores back to their original rectangular positions.
    # We initialise with +inf so padded slots are ignored by the downstream min-pool.
    atomic_scores_2d = torch.full(
        (n_structures, n_atoms_max), float("inf"), device=device, dtype=dtype
    )
    atomic_scores_2d[mask] = atomic_scores_flat

    # Min-pool across atoms for each structure
    structure_score, _ = torch.min(atomic_scores_2d, dim=1)

    return structure_score


def evaluate_pool_uncertainty(best_gmm, pca_V, pca_mean, new_X_padded):
    """Evaluate structure uncertainty as the negative log-likelihood of the weakest atom.

    Parameters
    ----------
    best_gmm : TorchGMM
        GMM trained on the training-set PCA features.
    pca_V : torch.Tensor
        PCA projection matrix from the training set.
    pca_mean : torch.Tensor
        Feature mean vector from the training set.
    new_X_padded : torch.Tensor
        Padded descriptors of candidate structures.

    Returns
    -------
    torch.Tensor
        1-D tensor of uncertainty scores (higher means more uncertain).
    """
    # Negative log-likelihood: high output = high uncertainty
    return -evaluate_structure_metric(
        best_gmm, new_X_padded, pca_V, pca_mean, metric="log_likelihood"
    )


def evaluate_structure_cluster_probability(gmm, X_padded, pca_V, pca_mean):
    """Compute structure-level GMM certainty using log-sum-exp-stable posteriors.

    Parameters
    ----------
    gmm : TorchGMM
        Fitted ``TorchGMM`` instance.
    X_padded : torch.Tensor
        Padded descriptor tensor.
    pca_V : torch.Tensor
        PCA projection matrix.
    pca_mean : torch.Tensor
        PCA feature mean vector.

    Returns
    -------
    torch.Tensor
        1-D tensor of structure certainty scores in ``[0, 1]``.
    """
    return evaluate_structure_metric(gmm, X_padded, pca_V, pca_mean, metric="posterior")


def get_certainty_threshold(train_uncertainty_scores, certainty_percentile=0.80):
    """Calculate the uncertainty threshold at a given training quantile.

    Parameters
    ----------
    train_uncertainty_scores : torch.Tensor
        1-D tensor of uncertainty scores for the training set.
    certainty_percentile : float, default=0.80
        Target quantile level (e.g. ``0.80`` for the 80th percentile).

    Returns
    -------
    float
        Threshold score above which structures fall outside the certainty quantile.
    """
    # Sort training scores in ascending order (most certain to least certain)
    sorted_train_scores, _ = torch.sort(train_uncertainty_scores)

    # Find the index that corresponds to the percentile
    threshold_idx = int(certainty_percentile * len(sorted_train_scores))

    # Ensure index is within bounds
    threshold_idx = min(threshold_idx, len(sorted_train_scores) - 1)

    threshold_value = sorted_train_scores[threshold_idx].item()
    logger.info(
        f"Certainty threshold for {certainty_percentile * 100}% quantile: {threshold_value}"
    )

    return threshold_value


def select_uncertain_structures(pool_uncertainty_scores, threshold):
    """Return indices of pool structures exceeding ``threshold``.

    Parameters
    ----------
    pool_uncertainty_scores : torch.Tensor
        1-D tensor of uncertainty scores for the candidate pool.
    threshold : float
        Threshold computed by ``get_certainty_threshold``.

    Returns
    -------
    torch.Tensor
        1-D tensor containing indices of selected structures.
    """
    # Find all indices where the pool score is strictly greater than the threshold
    # (Greater score = higher uncertainty = lower certainty)
    return torch.where(pool_uncertainty_scores > threshold)[0]


def torch_pca_dynamic(X, threshold=0.95):
    """Run SVD-based PCA retaining enough components to reach ``threshold`` variance.

    Parameters
    ----------
    X : torch.Tensor
        Input feature matrix of shape ``(N_samples, D)``.
    threshold : float, default=0.95
        Target cumulative explained variance ratio.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]
        Tuple ``(X_reduced, V, mean, n_components)``.
    """
    logger.info(f"Running PCA with threshold={threshold}...")
    # 1. Center the data
    mean = torch.mean(X, dim=0)
    X_centered = X - mean

    # 2. SVD
    _U, S, Vh = torch.linalg.svd(X_centered, full_matrices=False)

    # 3. Variance Calculation
    explained_variance = (S**2) / (X.shape[0] - 1)
    total_var = torch.sum(explained_variance)

    # Handle edge case: Data has no variance
    if total_var < 1e-10:
        logger.warning("Data has near-zero variance. Using 1 component.")
        return X_centered[:, :1], Vh[:1].T, mean, 1

    explained_variance_ratio = explained_variance / total_var
    cumulative_variance = torch.cumsum(explained_variance_ratio, dim=0)

    # 4. Find n_components with a fallback
    # Look for the first index where threshold is met
    mask = cumulative_variance >= threshold
    indices = torch.where(mask)[0]

    if len(indices) > 0:
        n_components = indices[0].item() + 1
    else:
        # Fallback: take all components if threshold is never reached
        n_components = X.shape[1]
        logger.warning(
            f"Threshold {threshold} not met. Using all {n_components} components."
        )

    actual_variance = cumulative_variance[n_components - 1].item()
    logger.info(
        f"Captured {actual_variance * 100:.2f}% variance with {n_components} components."
    )

    # 5. Project data
    V = Vh[:n_components].T
    X_reduced = torch.mm(X_centered, V)

    return X_reduced, V, mean, n_components
