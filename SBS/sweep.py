# SBS/sweep.py
"""
Hyperparameter sensitivity sweep over the Kaluza-Klein coupling parameter α.

Scientific motivation
---------------------
The KK coupling α controls how strongly the extra-dimensional graviton
correction modifies the Newtonian potential:

    F(r) = −(GMm/r²) [1 + α exp(−r/λ)(1 + r/λ)] r̂

At α = 0.0 the force is pure Newtonian; at α = 0.5 the short-range
correction is 50 % of the Newtonian term at r → 0.  How does the strength
of this speculative physics signal affect the ability of K-Means to recover
the three planetary environments from the bounce statistics alone?

The sensitivity sweep answers this question quantitatively by:
  1. Running a full 300-particle batch at each α value.
  2. Standardising the feature matrix with StandardScaler.
  3. Clustering with KMeans(k=3, k-means++, 20 restarts).
  4. Evaluating the clustering quality with:
       • Silhouette Score — geometry-only; no ground truth required.
       • Adjusted Rand Index (ARI) — compares against known planet labels.
       • Overall Accuracy — fraction correct after Hungarian label alignment.
  5. Recording the results in a CSV file for offline plotting.

Expected pattern
----------------
At α = 0 (Newtonian) the three planets produce overlapping feature
distributions (gravity differs only by mass/radius, which is already
captured by the Newtonian bounce mechanics).  As α increases, the KK
correction preferentially strengthens gravity at short range (r ≲ λ).
Because the three planets have different radii, the fraction of each bounce
that occurs within one λ of the surface differs, creating a KK-fingerprint
that K-Means can partially decode.  The sweep reveals the α threshold at
which the signal becomes statistically recoverable.

Output format
-------------
The CSV has the following columns:

    alpha               — KK coupling value tested
    silhouette_score    — mean silhouette coefficient [-1, +1]
    ari                 — Adjusted Rand Index [-0.5, +1]
    accuracy            — fraction correct after Hungarian alignment [0, 1]
    n_valid             — number of non-NaN rows used for clustering
    n_per_planet        — particles per planet used in this run
    seed                — RNG seed

Module-level convenience function
----------------------------------
run_sensitivity_sweep() is a thin wrapper around SensitivitySweep.run()
exposed at module level so callers can do:

    from SBS.sweep import run_sensitivity_sweep
    rows = run_sensitivity_sweep(output_path="sweep_results.csv")

instead of constructing the class themselves.
"""

from __future__ import annotations

import csv
import time
from pathlib import Path
from typing  import List, Optional

import numpy as np

from SBS.constants         import LAMBDA, CR, ZENO_CUTOFF, T_MAX, MAX_BOUNCES
from SBS.planets           import ALL_PLANETS, Planet
from SBS.scaler            import FeatureScaler
from SBS.pca_reducer       import PCAReducer
from SBS.clusterer         import KMeansClusterer
from SBS.cluster_evaluator import ClusterEvaluator


# ── Column specification for the output CSV ───────────────────────────────────

# The fieldnames list controls both the CSV header row and the key-order of
# every dict appended to the results list.  Add new columns here to extend
# the output without touching the writer logic.
_CSV_FIELDS = [
    "alpha",
    "silhouette_score",
    "ari",
    "accuracy",
    "n_valid",
    "n_per_planet",
    "seed",
]


# ── SensitivitySweep class ────────────────────────────────────────────────────

class SensitivitySweep:
    """
    Systematically vary the KK coupling α and record cluster-quality metrics.

    The sweep iterates over a grid of α values, runs a full batch simulation
    at each point, and computes Silhouette Score, ARI, and accuracy.  Results
    are written to a CSV file and also returned as a list of dicts.

    Parameters
    ----------
    n_per_planet : int
        Number of particles per planet per α step.  Reduce for quick tests.
    seed         : int
        Master RNG seed passed to the batch runner.  Fix it for reproducible
        sweeps; changing it adds run-to-run stochasticity.
    use_parallel : bool
        True (default) → use ParallelBatchRunner (multi-core).
        False          → use BatchRunner (sequential, easier to debug).
    n_workers    : int | None
        Number of worker processes for parallel mode.
        None (default) → os.cpu_count().
    """

    def __init__(
        self,
        n_per_planet: int  = 100,
        seed:         int  = 2025,
        use_parallel: bool = True,
        n_workers:    Optional[int] = None,
    ):
        self.n_per_planet = n_per_planet
        self.seed         = seed
        self.use_parallel = use_parallel
        self.n_workers    = n_workers

    # ── Internal helpers ──────────────────────────────────────────────────

    def _make_runner(self, alpha: float):
        """
        Build a batch runner (parallel or sequential) for a given α.

        Parameters
        ----------
        alpha : float — KK coupling value for this run.

        Returns
        -------
        ParallelBatchRunner or BatchRunner instance.
        """
        # Common keyword arguments for both runner types.
        kwargs = dict(
            n_per_planet = self.n_per_planet,
            seed         = self.seed,
            alpha        = alpha,
            lam          = LAMBDA,
            cr           = CR,
            zeno_cutoff  = ZENO_CUTOFF,
            t_max        = T_MAX,
            max_bounces  = MAX_BOUNCES,
        )

        if self.use_parallel:
            # Import here (not at module level) so that the sequential-only
            # path never requires the multiprocessing import machinery.
            from SBS.parallel_runner import ParallelBatchRunner
            return ParallelBatchRunner(**kwargs, n_workers=self.n_workers)
        else:
            from SBS.batch_runner import BatchRunner
            return BatchRunner(**kwargs)

    @staticmethod
    def _build_ground_truth(n_per_planet: int, planets: List[Planet]) -> np.ndarray:
        """
        Construct the ground-truth label array from the known row ordering.

        BatchRunner and ParallelBatchRunner both output rows in planet order:
            rows [0,            n_per_planet)   → planets[0]
            rows [n_per_planet, 2*n_per_planet) → planets[1]
            ...

        Parameters
        ----------
        n_per_planet : int
        planets      : list of Planet

        Returns
        -------
        np.ndarray, shape (n_per_planet * len(planets),), dtype int
            Integer class labels 0, 1, 2, … for each planet.
        """
        return np.repeat(
            np.arange(len(planets), dtype=int),
            n_per_planet,
        )

    @staticmethod
    def _cluster_and_score(
        feature_matrix: np.ndarray,
        true_labels:    np.ndarray,
        planets:        List[Planet],
    ) -> dict:
        """
        Standardise → PCA → cluster → evaluate one batch result.

        Pipeline
        --------
        1. FeatureScaler (StandardScaler): zero mean, unit variance per column.
        2. PCAReducer: reduce (N, 4) → (N, 3) principal components.
        3. KMeansClusterer (k=3, 20 restarts, k-means++): cluster in PCA space.
        4. ClusterEvaluator: silhouette, ARI, accuracy after Hungarian alignment.

        Parameters
        ----------
        feature_matrix : np.ndarray, shape (N, 4)
        true_labels    : np.ndarray, shape (N,) — ground-truth planet IDs
        planets        : list of Planet          — for ClusterEvaluator names

        Returns
        -------
        dict with keys: silhouette_score, ari, accuracy, n_valid,
                        pca_explained_variance_ratio,
                        pca_cumulative_explained_variance
        """
        # ── Standardise ───────────────────────────────────────────────────
        scaler   = FeatureScaler()
        X_scaled = scaler.fit_transform(feature_matrix)

        # ── PCA: reduce 4D → 3D ───────────────────────────────────────────
        # Decorrelates the features and removes the collinearity between
        # MTBI and the (decay_rate, bounce_count) pair.
        pca   = PCAReducer(n_components=3, random_state=42)
        X_pca = pca.fit_transform(X_scaled)

        # ── Cluster on PCA-reduced data ───────────────────────────────────
        clusterer   = KMeansClusterer(n_clusters=3, n_init=20, random_state=42)
        pred_labels = clusterer.fit_predict(X_pca)

        # ── Evaluate in PCA space ─────────────────────────────────────────
        evaluator = ClusterEvaluator(class_names=[p.name for p in planets])

        # Silhouette in PCA space — matches the space K-Means optimised in.
        sil = evaluator.silhouette(X_pca, pred_labels)
        ari = evaluator.adjusted_rand(true_labels, pred_labels)

        # Accuracy requires aligning cluster IDs to true labels first.
        aligned_pred = evaluator.get_aligned_labels(true_labels, pred_labels)

        # Count correctly classified rows (excluding NaN sentinels).
        valid_mask = aligned_pred != -1
        n_valid    = int(valid_mask.sum())
        n_correct  = int(np.sum(aligned_pred[valid_mask] == true_labels[valid_mask]))
        accuracy   = n_correct / n_valid if n_valid > 0 else 0.0

        return {
            "silhouette_score":              sil,
            "ari":                           ari,
            "accuracy":                      accuracy,
            "n_valid":                       n_valid,
            "pca_explained_variance_ratio":  pca.explained_variance_ratio_,
            "pca_cumulative_explained_variance": pca.cumulative_explained_variance_,
        }

    # ── Public API ────────────────────────────────────────────────────────

    def run(
        self,
        alpha_start:  float = 0.00,
        alpha_stop:   float = 0.50,
        alpha_step:   float = 0.05,
        planets:      Optional[List[Planet]] = None,
        output_path:  str | Path = "sweep_results.csv",
    ) -> List[dict]:
        """
        Execute the hyperparameter sensitivity sweep.

        For each α value in [alpha_start, alpha_stop] (inclusive, step
        alpha_step) the method:
          1. Runs a full batch simulation.
          2. Standardises the feature matrix.
          3. Clusters with KMeans(k=3).
          4. Computes Silhouette Score, ARI, and accuracy.
          5. Appends a row to the output CSV.

        Parameters
        ----------
        alpha_start : float — lower bound of the sweep (default 0.00)
        alpha_stop  : float — upper bound of the sweep (default 0.50, inclusive)
        alpha_step  : float — step size (default 0.05)
        planets     : list of Planet, optional — defaults to ALL_PLANETS
        output_path : str or Path — CSV output file (overwritten if exists)

        Returns
        -------
        list of dict
            One dict per α value with keys matching _CSV_FIELDS.
            Also saves sweep_results.csv at output_path.
        """
        if planets is None:
            planets = ALL_PLANETS

        # ── Build α grid ──────────────────────────────────────────────────
        # Use linspace to avoid floating-point accumulation error with arange.
        n_steps      = round((alpha_stop - alpha_start) / alpha_step) + 1
        alpha_values = np.round(
            np.linspace(alpha_start, alpha_stop, n_steps),
            decimals=6,     # guard against tiny floating-point residuals
        )

        n_total_sims = len(alpha_values) * self.n_per_planet * len(planets)
        true_labels  = self._build_ground_truth(self.n_per_planet, planets)

        output_path = Path(output_path)

        # ── Print sweep header ────────────────────────────────────────────
        print(f"\n{'═'*72}")
        print(f"  KK Sensitivity Sweep — Silhouette & ARI vs α")
        print(f"{'═'*72}")
        print(f"  α range      : {alpha_start:.2f} → {alpha_stop:.2f}  "
              f"(step {alpha_step:.2f},  {n_steps} points)")
        print(f"  N per planet : {self.n_per_planet}   "
              f"Planets: {[p.name for p in planets]}")
        print(f"  Total sims   : {n_total_sims}")
        print(f"  Mode         : {'parallel' if self.use_parallel else 'sequential'}")
        print(f"  Output file  : {output_path}")
        print(f"{'═'*72}\n")

        # ── Open the CSV writer up-front so every α step flushes a row ────
        # Writing incrementally means partial results are saved even if the
        # sweep is interrupted (e.g. keyboard interrupt at a late α value).
        rows: List[dict] = []

        with open(output_path, "w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=_CSV_FIELDS)
            writer.writeheader()

            sweep_start = time.perf_counter()

            for step_idx, alpha in enumerate(alpha_values):

                step_label = f"Step {step_idx+1}/{n_steps}  α = {alpha:.4f}"
                print(f"\n{'─'*72}")
                print(f"  {step_label}")
                print(f"{'─'*72}")

                step_t0 = time.perf_counter()

                # ── Run batch simulation ───────────────────────────────────
                runner         = self._make_runner(alpha)
                feature_matrix = runner.run(planets=planets)

                # ── Cluster and score ──────────────────────────────────────
                scores = self._cluster_and_score(
                    feature_matrix, true_labels, planets
                )

                step_wall = time.perf_counter() - step_t0

                # Assemble the full row dict.
                row = {
                    "alpha":            round(float(alpha), 6),
                    "silhouette_score": round(scores["silhouette_score"], 6),
                    "ari":              round(scores["ari"], 6),
                    "accuracy":         round(scores["accuracy"], 6),
                    "n_valid":          scores["n_valid"],
                    "n_per_planet":     self.n_per_planet,
                    "seed":             self.seed,
                }
                rows.append(row)

                # Flush to disk immediately in case of interruption.
                writer.writerow(row)
                csv_file.flush()

                # ── Per-step summary ───────────────────────────────────────
                print(
                    f"\n  {step_label}  →  "
                    f"Silhouette = {row['silhouette_score']:+.4f}  "
                    f"ARI = {row['ari']:+.4f}  "
                    f"Acc = {row['accuracy']:.3f}  "
                    f"({step_wall:.1f}s)"
                )

            total_wall = time.perf_counter() - sweep_start

        # ── Print final results table ─────────────────────────────────────
        print(f"\n\n{'═'*72}")
        print(f"  Sweep complete  ({total_wall:.1f}s total)")
        print(f"{'═'*72}")
        print(f"\n  {'α':>6s}  {'Silhouette':>12s}  {'ARI':>10s}  "
              f"{'Accuracy':>10s}  {'N valid':>8s}")
        print(f"  {'─'*54}")
        for row in rows:
            print(
                f"  {row['alpha']:>6.3f}  "
                f"{row['silhouette_score']:>12.4f}  "
                f"{row['ari']:>10.4f}  "
                f"{row['accuracy']:>10.4f}  "
                f"{row['n_valid']:>8d}"
            )
        print(f"  {'─'*54}")

        # Identify the α that maximised each metric.
        best_sil  = max(rows, key=lambda r: r["silhouette_score"])
        best_ari  = max(rows, key=lambda r: r["ari"])
        best_acc  = max(rows, key=lambda r: r["accuracy"])
        print(f"\n  Best Silhouette: α = {best_sil['alpha']:.3f}  "
              f"({best_sil['silhouette_score']:+.4f})")
        print(f"  Best ARI       : α = {best_ari['alpha']:.3f}  "
              f"({best_ari['ari']:+.4f})")
        print(f"  Best Accuracy  : α = {best_acc['alpha']:.3f}  "
              f"({best_acc['accuracy']:.4f})")
        print(f"\n  Saved to: {output_path.resolve()}")
        print(f"{'═'*72}\n")

        return rows


# ── Module-level convenience function ────────────────────────────────────────

def run_sensitivity_sweep(
    alpha_start:  float = 0.00,
    alpha_stop:   float = 0.50,
    alpha_step:   float = 0.05,
    n_per_planet: int   = 100,
    seed:         int   = 2025,
    output_path:  str   = "sweep_results.csv",
    use_parallel: bool  = True,
    n_workers:    Optional[int] = None,
    planets:      Optional[List[Planet]] = None,
) -> List[dict]:
    """
    Run the KK coupling hyperparameter sensitivity sweep end-to-end.

    This is the primary entry point for the sweep — a thin wrapper around
    SensitivitySweep.run() that exposes all options as keyword arguments so
    callers do not need to construct the class themselves.

    The function sweeps α from alpha_start to alpha_stop in steps of
    alpha_step, running a full 300-particle batch simulation at each step
    and computing the K-Means Silhouette Score and Adjusted Rand Index.
    Results are saved to sweep_results.csv and returned as a list of dicts.

    Parameters
    ----------
    alpha_start  : float — lower bound of the sweep (default 0.00)
    alpha_stop   : float — upper bound inclusive (default 0.50)
    alpha_step   : float — step size (default 0.05)
    n_per_planet : int   — particles per planet per step (default 100)
    seed         : int   — master RNG seed (default 2025)
    output_path  : str   — CSV file to write (default "sweep_results.csv")
    use_parallel : bool  — True = ParallelBatchRunner; False = BatchRunner
    n_workers    : int | None — worker count; None = os.cpu_count()
    planets      : list of Planet, optional — defaults to ALL_PLANETS

    Returns
    -------
    list of dict
        One dict per α value.  Keys: alpha, silhouette_score, ari, accuracy,
        n_valid, n_per_planet, seed.

    Example
    -------
        from SBS.sweep import run_sensitivity_sweep

        # Quick sweep (30 particles/planet, sequential, for debugging)
        rows = run_sensitivity_sweep(
            n_per_planet=30, use_parallel=False, output_path="quick_sweep.csv"
        )

        # Full production sweep (100 particles/planet, parallel)
        rows = run_sensitivity_sweep(output_path="sweep_results.csv")
    """
    sweep = SensitivitySweep(
        n_per_planet = n_per_planet,
        seed         = seed,
        use_parallel = use_parallel,
        n_workers    = n_workers,
    )
    return sweep.run(
        alpha_start = alpha_start,
        alpha_stop  = alpha_stop,
        alpha_step  = alpha_step,
        planets     = planets,
        output_path = output_path,
    )
