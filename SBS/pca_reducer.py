# SBS/pca_reducer.py
"""
Principal Component Analysis (PCA) dimensionality-reduction wrapper for the
Kaluza-Klein graviton-signature cluster analysis.

Why PCA?
--------
After standardisation the feature matrix has shape (N, 4):
    col 0  bounce_count
    col 1  decay_rate_s
    col 2  spatial_dispersion_deg
    col 3  mtbi_s

These four features are not independent.  For example, MTBI is derived
directly from decay_rate_s and bounce_count (MTBI = decay_rate / n_bounces),
so the matrix contains collinear structure.  PCA rotates the data into the
directions of maximum variance — the *principal axes* — and retains only
the top-n components.

Reducing 4 dimensions to 3 serves three purposes:

1.  Noise suppression — the fourth component captures variance that is
    mostly numerical noise or fine-grained correlations irrelevant to
    planet identification.  Discarding it yields a cleaner feature cloud
    for K-Means.

2.  Decorrelation — K-Means uses Euclidean distance, which works best on
    uncorrelated features.  PCA produces orthogonal components by
    construction.

3.  Interpretability — the explained_variance_ratio_ tells us what fraction
    of the total signal each component accounts for.  A high cumulative
    ratio (≥ 90 %) confirms that the 4 original features carry most of
    their information in 3 directions.

Mathematical summary
--------------------
Let X ∈ ℝ^{N×4} be the zero-mean standardised feature matrix.  PCA
computes the singular value decomposition of X and returns the top-3
right singular vectors (the principal axes V ∈ ℝ^{4×3}).

The projected matrix is:
    X_pca = X · V   ∈ ℝ^{N×3}

Each column of X_pca is a principal component (PC), ordered by
decreasing explained variance.

PCAReducer wraps sklearn.decomposition.PCA and adds:
  • NaN-safe fit: missing-data rows are excluded from learning the axes.
  • NaN-safe transform: missing-data rows remain NaN in the output.
  • Human-readable summary with per-component and cumulative EVR.
  • Explicit component loading table (which original features drive PC_i).
"""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA


class PCAReducer:
    """
    NaN-aware PCA dimensionality reducer for the KK-gravity feature matrix.

    The reducer learns the principal axes from non-NaN rows during fit(),
    then projects the entire matrix (including NaN rows handled gracefully)
    in transform().

    Parameters
    ----------
    n_components : int
        Number of principal components to retain.  Default 3 reduces the
        (N × 4) standardised feature matrix to (N × 3).
    random_state : int
        RNG seed passed to sklearn PCA for reproducibility (used internally
        for the randomised SVD solver on large matrices).  Default 42.

    Attributes (after fit)
    ----------------------
    explained_variance_ratio_    : np.ndarray, shape (n_components,)
        Fraction of total variance captured by each PC, ordered largest first.
    cumulative_explained_variance_ : float
        Sum of explained_variance_ratio_ — total signal captured.
    components_                  : np.ndarray, shape (n_components, n_features)
        Principal axes in original feature space (loading matrix).
        Row k is the direction of the k-th principal component.
    """

    def __init__(self, n_components: int = 3, random_state: int = 42):
        # Number of principal components to retain.
        self.n_components = n_components

        # Underlying sklearn PCA instance.  All heavy lifting is delegated here.
        self._pca = PCA(n_components=n_components, random_state=random_state)

        # Guard flag: block transform before fit is called.
        self._fitted = False

    # ── Core API ──────────────────────────────────────────────────────────

    def fit(self, X: np.ndarray) -> PCAReducer:
        """
        Learn the principal axes from the (standardised) feature matrix.

        NaN rows are automatically excluded from the SVD computation so
        that missing-data particles do not corrupt the axes.

        Parameters
        ----------
        X : np.ndarray, shape (n_samples, n_features)
            Standardised (zero-mean, unit-variance) feature matrix.  May
            contain NaN rows (they are skipped).

        Returns
        -------
        self — enables chaining: reducer.fit(X).transform(X)
        """
        # Identify rows where every feature is finite.
        valid_mask = ~np.any(np.isnan(X), axis=1)
        X_valid    = X[valid_mask]

        if X_valid.shape[0] < self.n_components:
            raise ValueError(
                f"Only {X_valid.shape[0]} valid rows but n_components="
                f"{self.n_components}.  Need at least {self.n_components} "
                f"non-NaN rows to fit PCA."
            )

        # Fit the sklearn PCA on clean data.
        self._pca.fit(X_valid)
        self._fitted = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Project X onto the learned principal axes.

        Parameters
        ----------
        X : np.ndarray, shape (n_samples, n_features)
            Standardised feature matrix (same dimensionality as fit data).

        Returns
        -------
        np.ndarray, shape (n_samples, n_components)
            PCA-projected matrix.  Rows that were NaN in X are preserved
            as NaN rows in the output — downstream modules (KMeans, scaler)
            are already designed to handle NaN rows gracefully.
        """
        self._check_fitted()

        # Pre-allocate output with NaN fill so missing rows pass through.
        X_pca      = np.full((X.shape[0], self.n_components), np.nan, dtype=np.float64)
        valid_mask = ~np.any(np.isnan(X), axis=1)

        if valid_mask.any():
            # Project valid rows onto the top n_components principal axes.
            X_pca[valid_mask] = self._pca.transform(X[valid_mask])

        return X_pca

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """
        Convenience: fit principal axes on X, then project X.

        Equivalent to reducer.fit(X).transform(X).

        Parameters
        ----------
        X : np.ndarray, shape (n_samples, n_features)

        Returns
        -------
        np.ndarray, shape (n_samples, n_components)
        """
        return self.fit(X).transform(X)

    # ── Introspection properties ──────────────────────────────────────────

    @property
    def explained_variance_ratio_(self) -> np.ndarray:
        """
        Fraction of total variance explained by each principal component.

        Shape (n_components,), ordered largest first.  Each element is in
        [0, 1]; they sum to cumulative_explained_variance_.

        Interpretation
        --------------
        PC1 EVR = 0.72 means the first principal direction captures 72 % of
        the total variability in the standardised feature cloud.  This is the
        most important direction for separating the three planetary clusters.
        """
        self._check_fitted()
        return self._pca.explained_variance_ratio_.copy()

    @property
    def cumulative_explained_variance_(self) -> float:
        """
        Total fraction of variance captured by ALL retained components.

        Equals sum(explained_variance_ratio_).  A value ≥ 0.90 means the
        3-component reduction loses at most 10 % of the original signal,
        which is acceptable for K-Means planet identification.
        """
        return float(np.sum(self.explained_variance_ratio_))

    @property
    def components_(self) -> np.ndarray:
        """
        Principal axes expressed in the original feature space.

        Shape (n_components, n_features).  Row k gives the coefficients
        (loadings) of the k-th principal component: a unit vector in
        feature space aligned with the direction of the k-th largest
        variance.

        Large absolute loadings indicate which original features (bounce
        count, decay rate, dispersion, MTBI) are most influential for
        separating the clusters along each principal axis.
        """
        self._check_fitted()
        return self._pca.components_.copy()

    # ── Human-readable diagnostics ────────────────────────────────────────

    def summary(self, feature_names: list | None = None) -> str:
        """
        Return a formatted string describing the PCA fit result.

        Includes per-component explained variance ratios, the cumulative
        total, and the loading matrix showing which original features drive
        each principal component.

        Parameters
        ----------
        feature_names : list of str, optional
            Names of the original features (for the loading table header).
            Defaults to ['f0', 'f1', ...].

        Returns
        -------
        str — multi-line report, ready to print.
        """
        self._check_fitted()

        n_features = self._pca.components_.shape[1]
        if feature_names is None:
            feature_names = [f"f{i}" for i in range(n_features)]

        evr   = self.explained_variance_ratio_
        cum   = self.cumulative_explained_variance_
        comps = self.components_

        lines = [
            "",
            "  PCAReducer — Principal Component Analysis",
            f"  {'─'*60}",
            f"  Input dimensions  : {n_features} features",
            f"  Output dimensions : {self.n_components} principal components",
            f"  {'─'*60}",
            f"  {'Component':<14s}  {'EVR':>8s}  {'Cumulative':>12s}",
            f"  {'─'*40}",
        ]

        cumulative = 0.0
        for k in range(self.n_components):
            cumulative += evr[k]
            bar_width = 20
            filled    = int(bar_width * evr[k])
            bar       = "█" * filled + "░" * (bar_width - filled)
            lines.append(
                f"  PC{k+1:<11d}  {evr[k]:>7.2%}  {cumulative:>11.2%}  [{bar}]"
            )

        lines += [
            f"  {'─'*40}",
            f"  Total captured    : {cum:.4%}  "
            f"({'excellent' if cum >= 0.90 else 'good' if cum >= 0.75 else 'moderate'})",
            "",
            "  Loading matrix  (rows = PCs, cols = original features)",
            f"  {'─'*(14 + 12 * n_features)}",
        ]

        # Header row for the loading matrix.
        header = "  " + f"{'':14s}" + "".join(f"  {n:>10s}" for n in feature_names)
        lines.append(header)
        lines.append(f"  {'─'*(14 + 12 * n_features)}")

        for k in range(self.n_components):
            row = f"  PC{k+1:<12d}" + "".join(f"  {comps[k, j]:>10.4f}" for j in range(n_features))
            lines.append(row)

        lines += [f"  {'─'*(14 + 12 * n_features)}", ""]

        return "\n".join(lines)

    # ── Private helpers ───────────────────────────────────────────────────

    def _check_fitted(self) -> None:
        """Raise a clear error if transform or properties are accessed before fit."""
        if not self._fitted:
            raise RuntimeError(
                "PCAReducer has not been fitted yet.  "
                "Call fit() or fit_transform() before accessing results."
            )
