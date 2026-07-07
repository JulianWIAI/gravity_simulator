# SBS/clusterer.py
"""
K-Means clustering wrapper for the KK-gravity signature analysis.

Physical motivation
-------------------
The three features — bounce_count, decay_rate_s, spatial_dispersion_deg —
encode the gravitational environment experienced by each test particle.
Heavier or larger planets produce stronger gravitational pulls, higher
impact velocities, and different energy-dissipation timescales.  If the
Kaluza-Klein correction leaves a detectable imprint, the 300-row feature
cloud should separate into three distinct clusters corresponding to
Earth, Mars, and Jupiter — without the algorithm ever being told which
planet produced which row.

K-Means algorithm (Lloyd's algorithm)
--------------------------------------
1.  Initialise k=3 centroids using k-means++ (spread-out seeding that
    dramatically reduces the chance of poor local minima compared to
    random initialisation).
2.  Assignment step: assign each point to its nearest centroid in
    Euclidean distance (hence the importance of pre-standardisation).
3.  Update step: recompute each centroid as the mean of its assigned points.
4.  Repeat 2–3 until convergence (centroid displacement < tol) or
    max_iter is reached.

Multiple restarts (n_init) are run from different k-means++ seeds and the
best result (lowest inertia = sum of squared distances to assigned centroid)
is kept.

KMeansClusterer wraps sklearn.cluster.KMeans and adds:
  • explicit separation of fit() and predict() for pipeline clarity,
  • centres in both scaled and original physical units,
  • a concise printed summary of the fit result.
"""

from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans

from SBS.scaler import FeatureScaler


class KMeansClusterer:
    """
    K-Means clustering configured for the 3-planet graviton-signature problem.

    Parameters
    ----------
    n_clusters  : int   — number of clusters (default 3, one per planet)
    n_init      : int   — number of random restarts (default 20 for robustness)
    max_iter    : int   — maximum iterations per restart (default 500)
    tol         : float — convergence tolerance on centroid shift (default 1e-5)
    random_state: int   — RNG seed for reproducibility
    """

    def __init__(
        self,
        n_clusters:   int   = 3,
        n_init:       int   = 20,
        max_iter:     int   = 500,
        tol:          float = 1e-5,
        random_state: int   = 42,
    ):
        self.n_clusters = n_clusters

        # sklearn KMeans instance.  All heavy lifting is delegated here.
        self._kmeans = KMeans(
            n_clusters   = n_clusters,
            init         = "k-means++",  # smart centroid seeding
            n_init       = n_init,       # repeat from n_init different seeds
            max_iter     = max_iter,
            tol          = tol,
            random_state = random_state,
        )

        self._fitted         = False
        self._scaler: FeatureScaler | None = None   # saved to invert centres

    # ── Core API ──────────────────────────────────────────────────────────

    def fit(
        self,
        X_scaled:      np.ndarray,
        scaler:        FeatureScaler | None = None,
    ) -> KMeansClusterer:
        """
        Fit K-Means on the standardised feature matrix.

        Parameters
        ----------
        X_scaled : np.ndarray, shape (n_samples, n_features)
            Standardised (zero-mean, unit-variance) feature matrix.
            NaN rows are automatically excluded from the fit.
        scaler   : FeatureScaler, optional
            If provided, cluster centres can be reported in physical units
            via centres_physical.  Pass None to skip that feature.

        Returns
        -------
        self — enables chaining: clusterer.fit(X).labels_
        """
        # Exclude NaN rows from clustering.
        valid_mask = ~np.any(np.isnan(X_scaled), axis=1)
        X_fit      = X_scaled[valid_mask]

        if X_fit.shape[0] < self.n_clusters:
            raise ValueError(
                f"Only {X_fit.shape[0]} valid rows but n_clusters={self.n_clusters}."
            )

        self._kmeans.fit(X_fit)
        self._fitted  = True
        self._scaler  = scaler
        self._valid_mask = valid_mask   # saved for predict on full matrix

        return self

    def predict(self, X_scaled: np.ndarray) -> np.ndarray:
        """
        Assign cluster labels to every row of X_scaled.

        NaN rows receive label -1 (sentinel for "unassigned").

        Parameters
        ----------
        X_scaled : np.ndarray, shape (n_samples, n_features)

        Returns
        -------
        np.ndarray, shape (n_samples,), dtype int
            Cluster labels in {0, 1, …, k−1} for valid rows, -1 for NaN rows.
        """
        self._check_fitted()

        labels     = np.full(X_scaled.shape[0], fill_value=-1, dtype=int)
        valid_mask = ~np.any(np.isnan(X_scaled), axis=1)

        if valid_mask.any():
            labels[valid_mask] = self._kmeans.predict(X_scaled[valid_mask])

        return labels

    def fit_predict(
        self,
        X_scaled: np.ndarray,
        scaler:   FeatureScaler | None = None,
    ) -> np.ndarray:
        """
        Convenience: fit K-Means on X_scaled, then return labels for all rows.

        Parameters
        ----------
        X_scaled : np.ndarray, shape (n_samples, n_features)
        scaler   : FeatureScaler, optional — for physical centroid reporting.

        Returns
        -------
        np.ndarray, shape (n_samples,), dtype int — cluster labels.
        """
        return self.fit(X_scaled, scaler=scaler).predict(X_scaled)

    # ── Result introspection ──────────────────────────────────────────────

    @property
    def labels_(self) -> np.ndarray:
        """
        Cluster assignment for each row of the most recent fit() call.
        Shape (n_valid_samples,) — excludes NaN rows.
        """
        self._check_fitted()
        return self._kmeans.labels_

    @property
    def centres_scaled(self) -> np.ndarray:
        """
        Cluster centroids in standardised space.
        Shape (n_clusters, n_features).
        """
        self._check_fitted()
        return self._kmeans.cluster_centers_

    @property
    def centres_physical(self) -> np.ndarray | None:
        """
        Cluster centroids mapped back to original physical units via the
        saved FeatureScaler.  Returns None if no scaler was provided.
        Shape (n_clusters, n_features).
        """
        self._check_fitted()
        if self._scaler is None:
            return None
        return self._scaler.inverse_transform(self.centres_scaled)

    @property
    def inertia_(self) -> float:
        """
        Within-cluster sum of squared distances (inertia).
        Lower is better; used for elbow-method validation.
        """
        self._check_fitted()
        return float(self._kmeans.inertia_)

    @property
    def n_iter_(self) -> int:
        """Number of iterations the best restart ran until convergence."""
        self._check_fitted()
        return int(self._kmeans.n_iter_)

    def summary(
        self,
        feature_names: list | None = None,
    ) -> str:
        """
        Return a multi-line string describing the fit result.

        Includes inertia, iteration count, cluster sizes, and centroids in
        both scaled and physical units (if a scaler was provided).

        Parameters
        ----------
        feature_names : list of str, optional

        Returns
        -------
        str — ready to print.
        """
        self._check_fitted()

        n_features = self.centres_scaled.shape[1]
        if feature_names is None:
            feature_names = [f"f{i}" for i in range(n_features)]

        # Cluster population counts.
        unique, counts = np.unique(self.labels_, return_counts=True)
        pop_map        = dict(zip(unique.tolist(), counts.tolist()))

        lines = [
            "  KMeansClusterer fit summary",
            f"  n_clusters  : {self.n_clusters}",
            f"  inertia     : {self.inertia_:.4f}  (within-cluster SSQ, scaled space)",
            f"  n_iter      : {self.n_iter_}",
            f"  cluster sizes: { {k: pop_map.get(k, 0) for k in range(self.n_clusters)} }",
            "",
            "  Cluster centroids (standardised space):",
            f"  {'Cluster':<10s}"
            + "".join(f"  {n:>20s}" for n in feature_names),
            f"  {'─'*68}",
        ]
        for k in range(self.n_clusters):
            row  = self.centres_scaled[k]
            line = f"  {k:<10d}" + "".join(f"  {v:>20.4f}" for v in row)
            lines.append(line)

        # Physical centroids if available.
        phys = self.centres_physical
        if phys is not None:
            lines += [
                "",
                "  Cluster centroids (physical units):",
                f"  {'Cluster':<10s}"
                + "".join(f"  {n:>20s}" for n in feature_names),
                f"  {'─'*68}",
            ]
            for k in range(self.n_clusters):
                row  = phys[k]
                line = f"  {k:<10d}" + "".join(f"  {v:>20.4f}" for v in row)
                lines.append(line)

        return "\n".join(lines)

    # ── Private ───────────────────────────────────────────────────────────

    def _check_fitted(self) -> None:
        """Raise if predict/introspection is called before fit."""
        if not self._fitted:
            raise RuntimeError(
                "KMeansClusterer has not been fitted yet.  "
                "Call fit() or fit_predict() first."
            )
