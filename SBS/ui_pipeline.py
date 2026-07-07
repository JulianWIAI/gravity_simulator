# SBS/ui_pipeline.py
"""
Pipeline orchestration layer for the Streamlit Kaluza-Klein Graviton
Signature Simulator.

Responsibility
--------------
This module sits between the raw SBS computation modules and the Streamlit
UI (app.py).  Its job is to wire the four computation stages into a single
callable interface that app.py can invoke with a single method call, while
keeping each stage individually accessible so the UI can report per-step
progress inside an st.status widget.

Pipeline stages
---------------
1. Batch simulation  : ParallelBatchRunner → (N_total × 3) feature matrix
2. Clustering        : FeatureScaler + KMeansClusterer + ClusterEvaluator
                       → labelled matrix, silhouette, ARI, accuracy
3. Trajectories      : TrajectoryBatchRunner → TrajectoryDataset (with cache)
4. Visualisation     : TrajectoryVisualizer → interactive Plotly figure

Design principles
-----------------
Silence
    All console output from the heavy computation modules — progress bars,
    per-bounce ASCII tables — is suppressed via contextlib.redirect_stdout
    so the Streamlit server log stays clean.

Caching
    Particle trajectories are mass-independent (equivalence principle).
    Two runs that differ only in particle_mass produce identical orbits.
    The on-disk trajectory cache therefore excludes particle_mass and is
    keyed only by (alpha, cr, n_per_planet, seed).  This prevents
    unnecessary re-simulation when the user changes only the mass slider.

Separation
    PipelineResult is a plain dataclass — app.py never needs to import
    computation modules directly.  The UI only sees PipelineResult fields.

Modularisation
    Each distinct physics / ML responsibility lives in its own SBS/ file.
    SimulationPipeline only orchestrates; it contains no physics or ML logic.
"""

from __future__ import annotations

import contextlib
import io
import time
from dataclasses import dataclass, field
from pathlib     import Path
from typing      import List, Optional

import numpy as np

# ── SBS computation modules ───────────────────────────────────────────────────
from SBS.cluster_evaluator       import ClusterEvaluator
from SBS.clusterer               import KMeansClusterer
from SBS.constants               import LAMBDA
from SBS.parallel_runner         import ParallelBatchRunner
from SBS.pca_reducer             import PCAReducer
from SBS.planets                 import Planet, ALL_PLANETS
from SBS.scaler                  import FeatureScaler
from SBS.trajectory_batch_runner import TrajectoryBatchRunner
from SBS.trajectory_animator     import TrajectoryAnimator


# ── Result container ──────────────────────────────────────────────────────────

@dataclass
class PipelineResult:
    """
    Complete output of one end-to-end simulation + clustering + visualisation run.

    All fields are populated by SimulationPipeline.run() (or by the
    individual step methods when called sequentially from app.py).

    Attributes
    ----------
    silhouette_score : float
        Silhouette Score in [−1, +1].  Measures geometric cluster cohesion
        and separation in the PCA-reduced space; does not require ground-truth
        labels.  +1 = perfect separation · 0 = overlapping · −1 = misassigned.
    accuracy : float
        Fraction of particles correctly assigned to their planet after
        optimal Hungarian label alignment.  Random baseline ≈ 33%.
    ari : float
        Adjusted Rand Index in [−0.5, +1].  Measures agreement between
        K-Means partition and ground-truth planet labels, corrected for chance.
        ~0 = random · 1 = perfect.
    n_valid : int
        Number of particles with non-NaN feature rows (successfully captured).
    feature_matrix : np.ndarray, shape (N_total, 4)
        Raw unlabelled features: [bounce_count, decay_rate_s, dispersion_deg,
        mtbi_s].
    labelled_matrix : np.ndarray, shape (N_total, 6)
        feature_matrix with two extra columns: raw cluster ID, aligned ID.
    fig : plotly.graph_objs.Figure
        3-D interactive trajectory + bounce-impact figure ready for
        st.plotly_chart().
    wall_time_s : float
        Total pipeline wall-clock time across all four stages  [s].
    pca_explained_variance_ratio : np.ndarray, shape (3,)
        Fraction of total variance captured by each of the 3 principal
        components, ordered largest first.  Sums to
        pca_cumulative_explained_variance.
    pca_cumulative_explained_variance : float
        Total fraction of variance retained after PCA reduction (sum of
        pca_explained_variance_ratio).  A value ≥ 0.90 indicates the
        3-component reduction preserves ≥ 90% of the signal.
    confusion_matrix : np.ndarray, shape (3, 3)
        Confusion matrix after Hungarian label alignment.
        Row i = true planet i, column j = aligned predicted class j.
        Computed via sklearn.metrics.confusion_matrix.
    alpha : float
        KK coupling used in this run.
    cr : float
        Coefficient of restitution used in this run.
    particle_mass : float
        Incoming object mass  [kg]  used in this run.
    n_per_planet : int
        Particles simulated per planet.
    seed : int
        Master RNG seed used for reproducibility.
    full_report : str
        Full evaluation report text (confusion matrix + classification report).
    """
    silhouette_score : float      = 0.0
    accuracy         : float      = 0.0
    ari              : float      = 0.0
    n_valid          : int        = 0

    feature_matrix   : np.ndarray = field(default_factory=lambda: np.empty((0, 4)))
    labelled_matrix  : np.ndarray = field(default_factory=lambda: np.empty((0, 6)))

    # fig is typed as object to avoid importing plotly at the top level of
    # every module that imports PipelineResult.
    fig              : object     = None

    wall_time_s      : float      = 0.0

    # PCA diagnostics — populated by run_clustering().
    pca_explained_variance_ratio       : np.ndarray = field(
        default_factory=lambda: np.zeros(3)
    )
    pca_cumulative_explained_variance  : float      = 0.0

    # Confusion matrix (3×3) after Hungarian alignment — populated by run_clustering().
    confusion_matrix : np.ndarray = field(
        default_factory=lambda: np.zeros((3, 3), dtype=int)
    )

    # Run parameters — copied verbatim from the caller so the UI can display
    # "Last run: α=0.10, C_R=0.70, m=500 kg, N=300" without needing access
    # to the simulator objects.
    alpha            : float      = 0.10
    cr               : float      = 0.70
    particle_mass    : float      = 1.0
    n_per_planet     : int        = 100
    seed             : int        = 2025
    full_report      : str        = ""

    # Trajectory dataset and planet list — stored so app.py can rebuild the
    # figure at any slider fraction without re-running the simulation.
    dataset          : object     = None
    planets          : object     = None


# ── Pipeline orchestrator ─────────────────────────────────────────────────────

class SimulationPipeline:
    """
    Four-stage pipeline: physics → clustering → trajectories → visualisation.

    Each stage is exposed as a separate public method so that app.py can
    wrap each one inside its own st.status() block, providing per-step
    progress reporting to the user.  The convenience method run() chains
    all four stages when granular progress is not needed.

    Parameters
    ----------
    n_workers : int | None
        Number of worker processes for ParallelBatchRunner.
        None (default) → os.cpu_count() (all available cores).
        Set to 1 to disable parallelism (useful for debugging).
    lam : float
        Kaluza-Klein compactification length scale  [m].  Not exposed as a
        UI slider but kept as a constructor parameter so caller code can
        override it independently of the global constant.
        Default: LAMBDA from SBS/constants.py.
    """

    def __init__(
        self,
        n_workers : Optional[int] = None,
        lam       : float         = LAMBDA,
    ):
        # Number of parallel worker processes (None → all cores).
        self._n_workers = n_workers

        # Kaluza-Klein length scale — fixed for this pipeline instance.
        self._lam = lam

    # ── Internal helpers ──────────────────────────────────────────────────

    @staticmethod
    @contextlib.contextmanager
    def _quiet():
        """
        Context manager: redirect stdout to /dev/null for the with-block.

        ParallelBatchRunner and TrajectoryBatchRunner write ASCII progress
        bars and per-bounce tables to stdout.  These are useful in a terminal
        but produce noise in the Streamlit server log.  Redirecting stdout
        to an in-memory StringIO buffer discards them silently without
        affecting the return values of any function inside the block.
        """
        with contextlib.redirect_stdout(io.StringIO()):
            yield

    @staticmethod
    def _traj_cache_path(
        alpha        : float,
        cr           : float,
        n_per_planet : int,
        seed         : int,
    ) -> Path:
        """
        Return a deterministic .npz path for the trajectory cache.

        The cache key deliberately excludes particle_mass.  Under the
        equivalence principle, all particles follow the same orbit regardless
        of mass — only force magnitude and kinetic energy scale with mass.
        Therefore, two runs that differ only in particle_mass can share the
        same cached trajectories, avoiding unnecessary re-simulation when
        the user moves only the mass slider.

        Parameters
        ----------
        alpha        : KK coupling used in this run
        cr           : coefficient of restitution
        n_per_planet : particles per planet
        seed         : master RNG seed

        Returns
        -------
        Path — e.g. '.traj_cache_a0.100_cr0.70_n100_s2025.npz'
        """
        tag = f"a{alpha:.3f}_cr{cr:.2f}_n{n_per_planet}_s{seed}"
        return Path(f".traj_cache_{tag}.npz")

    # ── Stage 1: Batch physics simulation ────────────────────────────────

    def run_batch(
        self,
        alpha         : float,
        cr            : float,
        particle_mass : float,
        n_per_planet  : int,
        seed          : int,
        planets       : Optional[List[Planet]] = None,
    ) -> np.ndarray:
        """
        Stage 1 — Parallel batch physics simulation.

        Simulates n_per_planet test particles per planet using
        ParallelBatchRunner and returns the (N_total × 3) unlabelled
        feature matrix.

        Parameters
        ----------
        alpha         : float — KK coupling [dimensionless]
        cr            : float — coefficient of restitution
        particle_mass : float — mass of each simulated object  [kg]
                                Does NOT affect the trajectory (equivalence
                                principle) but is stored in SimulationResult
                                for kinetic-energy diagnostics.
        n_per_planet  : int   — particles per planet
        seed          : int   — master RNG seed
        planets       : list of Planet (defaults to ALL_PLANETS)

        Returns
        -------
        np.ndarray, shape (N_total, 3)
            Unlabelled feature matrix: [bounce_count, decay_rate_s,
            spatial_dispersion_deg].  NaN rows for particles that did not
            capture within T_MAX (no retry in parallel mode; rate < 0.5 %).
        """
        if planets is None:
            planets = ALL_PLANETS

        runner = ParallelBatchRunner(
            n_per_planet  = n_per_planet,
            seed          = seed,
            n_workers     = self._n_workers,
            alpha         = alpha,
            lam           = self._lam,
            cr            = cr,
            particle_mass = particle_mass,
        )

        # Suppress the progress bar and header printed by ParallelBatchRunner.
        with self._quiet():
            feature_matrix = runner.run(planets=planets)

        return feature_matrix

    # ── Stage 2: Feature standardisation + K-Means + evaluation ──────────

    def run_clustering(
        self,
        feature_matrix : np.ndarray,
        n_per_planet   : int,
        planets        : Optional[List[Planet]] = None,
    ) -> dict:
        """
        Stage 2 — Feature standardisation, K-Means clustering, and evaluation.

        Pipeline:
          FeatureScaler.fit_transform(X)          → X_scaled (zero-mean, unit-var)
          KMeansClusterer.fit_predict(X_scaled)   → raw cluster IDs
          ClusterEvaluator.get_aligned_labels(…)  → Hungarian-aligned IDs
          ClusterEvaluator.silhouette(…)          → Silhouette Score
          ClusterEvaluator.adjusted_rand(…)       → ARI

        Parameters
        ----------
        feature_matrix : np.ndarray, shape (N_total, 3)
            Raw unlabelled feature matrix from run_batch().
        n_per_planet   : int — used to construct ground-truth labels
        planets        : list of Planet (defaults to ALL_PLANETS)

        Returns
        -------
        dict with keys:
            X_scaled                         np.ndarray (N_total, 4)  — standardised
            X_pca                            np.ndarray (N_total, 3)  — PCA-reduced
            pred_labels                      np.ndarray (N_total,)    — raw K-Means IDs
            aligned                          np.ndarray (N_total,)    — Hungarian-aligned IDs
            true_labels                      np.ndarray (N_total,)    — ground-truth planet IDs
            silhouette                       float  in [−1, +1]       — computed on X_pca
            ari                              float  in [−0.5, +1]
            accuracy                         float  in [0, 1]
            full_report                      str    — full evaluation report text
            clusterer                        KMeansClusterer (fitted on X_pca)
            scaler                           FeatureScaler   (fitted on feature_matrix)
            pca                              PCAReducer      (fitted on X_scaled)
            pca_explained_variance_ratio     np.ndarray, shape (3,)
            pca_cumulative_explained_variance float
            cm                               np.ndarray, shape (3, 3) — confusion matrix
            labelled_matrix                  np.ndarray (N_total, 6)  — features + label cols
            n_valid                          int  — non-NaN rows
            planet_names                     list[str]
        """
        if planets is None:
            planets = ALL_PLANETS

        planet_names = [p.name for p in planets]

        # ── Step 2a: Standardise features (zero mean, unit variance) ──────
        # Large absolute values in decay_rate_s would dominate Euclidean
        # distances; standardisation puts all four features on equal footing.
        scaler   = FeatureScaler()
        X_scaled = scaler.fit_transform(feature_matrix)

        # ── Step 2b: PCA dimensionality reduction (4D → 3D) ───────────────
        # After standardisation the four features contain collinear structure
        # (MTBI = decay_rate / bounce_count).  PCA rotates the data into the
        # directions of maximum variance and retains the top 3 components.
        # This decorrelates the inputs, reduces noise, and gives K-Means a
        # cleaner Euclidean geometry to work with.
        pca   = PCAReducer(n_components=3, random_state=42)
        X_pca = pca.fit_transform(X_scaled)

        # ── Step 2c: K-Means on PCA-reduced data (k=3, 20 restarts) ──────
        # Fitting in 3-D PCA space rather than 4-D feature space avoids the
        # distance distortion caused by the partially collinear feature set.
        # k-means++ seeding dramatically reduces the chance of degenerate
        # centroids; 20 restarts ensures the global minimum is found.
        clusterer   = KMeansClusterer(n_clusters=3, n_init=20, random_state=42)
        pred_labels = clusterer.fit_predict(X_pca)

        # ── Step 2d: Ground-truth labels ──────────────────────────────────
        # BatchRunner / ParallelBatchRunner write rows in planet order:
        #   rows 0     … N−1     → planet[0] (Earth)
        #   rows N     … 2N−1    → planet[1] (Mars)
        #   rows 2N    … 3N−1    → planet[2] (Jupiter)
        true_labels = np.repeat(np.arange(len(planets), dtype=int), n_per_planet)

        # ── Step 2e: Evaluate clustering quality ──────────────────────────
        evaluator  = ClusterEvaluator(class_names=planet_names)

        # Silhouette is computed in the same space KMeans was trained on
        # (X_pca), so the distance metric matches the clustering objective.
        silhouette = evaluator.silhouette(X_pca, pred_labels)
        ari        = evaluator.adjusted_rand(true_labels, pred_labels)

        # Hungarian algorithm: find the permutation of K-Means IDs that best
        # matches the true planet labels.
        aligned = evaluator.get_aligned_labels(true_labels, pred_labels)

        # Overall accuracy after optimal alignment (NaN rows excluded).
        valid_mask = aligned != -1
        accuracy   = float(np.mean(aligned[valid_mask] == true_labels[valid_mask]))

        # ── Step 2f: Confusion matrix (post-alignment, via sklearn) ───────
        # get_confusion_matrix delegates to sklearn.metrics.confusion_matrix
        # using the already-aligned labels so the rows/columns correspond to
        # Earth / Mars / Jupiter in the standard planet order.
        cm = evaluator.get_confusion_matrix(true_labels, aligned)

        # Full evaluation report text (silhouette + ARI + confusion matrix +
        # per-class precision/recall/F1).
        full_report = evaluator.full_report(X_pca, true_labels, pred_labels)

        # Count successfully simulated (non-NaN) rows.
        n_valid = int(np.sum(~np.any(np.isnan(feature_matrix), axis=1)))

        # ── Step 2g: Build labelled matrix (6 columns) ────────────────────
        # TrajectoryBatchRunner needs the cluster labels to colour each
        # trajectory in the 3-D figure.
        # Layout: cols 0–3 = features, col 4 = raw K-Means ID, col 5 = aligned.
        labelled_matrix = np.column_stack([
            feature_matrix,
            pred_labels.astype(np.float64),   # col 4: raw cluster ID
            aligned.astype(np.float64),        # col 5: Hungarian-aligned ID
        ])

        return dict(
            X_scaled                         = X_scaled,
            X_pca                            = X_pca,
            pred_labels                      = pred_labels,
            aligned                          = aligned,
            true_labels                      = true_labels,
            silhouette                       = silhouette,
            ari                              = ari,
            accuracy                         = accuracy,
            full_report                      = full_report,
            clusterer                        = clusterer,
            scaler                           = scaler,
            pca                              = pca,
            pca_explained_variance_ratio     = pca.explained_variance_ratio_,
            pca_cumulative_explained_variance = pca.cumulative_explained_variance_,
            cm                               = cm,
            labelled_matrix                  = labelled_matrix,
            n_valid                          = n_valid,
            planet_names                     = planet_names,
        )

    # ── Stage 3: Trajectory collection ───────────────────────────────────

    def run_trajectories(
        self,
        labelled_matrix : np.ndarray,
        n_per_planet    : int,
        alpha           : float,
        cr              : float,
        seed            : int,
        planets         : Optional[List[Planet]] = None,
    ):
        """
        Stage 3 — Re-simulate with full trajectory storage for visualisation.

        TrajectoryBatchRunner reproduces the same initial conditions as the
        original batch run (same seed + RNG protocol) but sets
        store_trajectories=True so the full orbit history is available.

        Cache
        -----
        The result is serialised to a .npz file on disk.  The cache key
        excludes particle_mass (trajectories are mass-independent), so a
        change in particle_mass alone will not trigger a re-simulation.

        Parameters
        ----------
        labelled_matrix : np.ndarray, shape (N_total, 5)
            Feature + cluster label matrix from run_clustering().
            Read by TrajectoryBatchRunner to attach cluster IDs to trajectories.
        n_per_planet    : int
        alpha           : float — KK coupling
        cr              : float — coefficient of restitution
        seed            : int   — master RNG seed
        planets         : list of Planet (defaults to ALL_PLANETS)

        Returns
        -------
        TrajectoryDataset — iterable of ParticleTrajectory objects carrying
            position arrays, bounce-impact events, and cluster labels.
        """
        if planets is None:
            planets = ALL_PLANETS

        # Build the cache path (mass-independent).
        cache_path = self._traj_cache_path(alpha, cr, n_per_planet, seed)

        traj_runner = TrajectoryBatchRunner(
            n_per_planet = n_per_planet,
            seed         = seed,
            alpha        = alpha,
            lam          = self._lam,
            cr           = cr,
        )

        with self._quiet():
            dataset = traj_runner.run(
                labelled_matrix = labelled_matrix,
                planets         = planets,
                cache_path      = cache_path,
            )

        return dataset

    # ── Stage 4: Build Plotly figure ──────────────────────────────────────

    def run_visualization(
        self,
        dataset,
        planets : Optional[List[Planet]] = None,
    ):
        """
        Stage 4 — Render the interactive 3-D trajectory figure.

        Wraps TrajectoryVisualizer.build() with fixed display settings
        appropriate for the Streamlit UI (350 points per trajectory,
        narrow lines, small bounce markers).

        Parameters
        ----------
        dataset : TrajectoryDataset
            Output of run_trajectories().
        planets : list of Planet (defaults to ALL_PLANETS)

        Returns
        -------
        plotly.graph_objs.Figure
            Ready to embed with st.plotly_chart(fig, use_container_width=True).
        """
        if planets is None:
            planets = ALL_PLANETS

        # TrajectoryAnimator wraps TrajectoryVisualizer and adds a Plotly
        # timeline slider + Play/Pause buttons so the user can scrub through
        # the simulation from first launch (0%) to full capture (100%).
        # max_pts=200 keeps each of the 50 animation frames lightweight while
        # still producing visually smooth trajectories.
        anim = TrajectoryAnimator(
            n_frames               = 25,   # 50 was too heavy for WebGL real-time
            max_pts_per_trajectory = 80,   # 200 caused frame-rate drops; 80 keeps
                                           # trajectories visually smooth at 5× less data
            trajectory_line_width  = 1.2,
            bounce_marker_size     = 2.5,
        )
        return anim.build(dataset=dataset, planets=planets, use_raw_cluster=True)

    # ── Convenience: full pipeline in one call ────────────────────────────

    def run(
        self,
        alpha         : float,
        cr            : float,
        particle_mass : float,
        n_per_planet  : int,
        seed          : int                    = 2025,
        planets       : Optional[List[Planet]] = None,
    ) -> PipelineResult:
        """
        Execute all four stages and return a single PipelineResult.

        This is the all-in-one entry point when granular per-step progress
        reporting is not needed.  For Streamlit's st.status widget — which
        requires each step to be started and completed independently — call
        run_batch(), run_clustering(), run_trajectories(), and
        run_visualization() separately.

        Parameters
        ----------
        alpha         : float — KK coupling  [0.0, 0.5]
        cr            : float — coefficient of restitution  [0.1, 0.9]
        particle_mass : float — incoming object mass  [kg]
        n_per_planet  : int   — particles per planet
        seed          : int   — master RNG seed  (default 2025)
        planets       : list of Planet (defaults to ALL_PLANETS)

        Returns
        -------
        PipelineResult — fully populated dataclass.
        """
        if planets is None:
            planets = ALL_PLANETS

        t0 = time.perf_counter()

        # Stage 1: physics
        feature_matrix = self.run_batch(
            alpha         = alpha,
            cr            = cr,
            particle_mass = particle_mass,
            n_per_planet  = n_per_planet,
            seed          = seed,
            planets       = planets,
        )

        # Stage 2: clustering + evaluation
        cluster_data = self.run_clustering(
            feature_matrix = feature_matrix,
            n_per_planet   = n_per_planet,
            planets        = planets,
        )

        # Stage 3: full trajectory collection (with cache)
        dataset = self.run_trajectories(
            labelled_matrix = cluster_data["labelled_matrix"],
            n_per_planet    = n_per_planet,
            alpha           = alpha,
            cr              = cr,
            seed            = seed,
            planets         = planets,
        )

        # Stage 4: interactive Plotly figure
        fig = self.run_visualization(dataset=dataset, planets=planets)

        wall_time = time.perf_counter() - t0

        return PipelineResult(
            silhouette_score                  = cluster_data["silhouette"],
            accuracy                          = cluster_data["accuracy"],
            ari                               = cluster_data["ari"],
            n_valid                           = cluster_data["n_valid"],
            feature_matrix                    = feature_matrix,
            labelled_matrix                   = cluster_data["labelled_matrix"],
            fig                               = fig,
            wall_time_s                       = wall_time,
            pca_explained_variance_ratio      = cluster_data["pca_explained_variance_ratio"],
            pca_cumulative_explained_variance = cluster_data["pca_cumulative_explained_variance"],
            confusion_matrix                  = cluster_data["cm"],
            alpha                             = alpha,
            cr                               = cr,
            particle_mass                     = particle_mass,
            n_per_planet                      = n_per_planet,
            seed                              = seed,
            full_report                       = cluster_data["full_report"],
            dataset                           = dataset,
            planets                           = planets,
        )
