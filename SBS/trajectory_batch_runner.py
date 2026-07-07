# SBS/trajectory_batch_runner.py
"""
Re-runs the 300-particle batch simulation with trajectory storage enabled
and collects the data needed for the 3-D visualisation.

Relationship to BatchRunner
---------------------------
BatchRunner (batch_runner.py) is optimised for producing the feature matrix:
it sets store_trajectories=False to minimise memory usage and suppresses all
console output.

TrajectoryBatchRunner uses the same RNG seed (2025 by default), the same
ParticleInitializer parameters, and the same KK/bounce physics parameters as
the original batch run.  Because the entire RNG stream is deterministic, it
produces exactly the same 300 particle initial conditions.  The difference
is that it passes store_trajectories=True to GravitationalSimulator and
collects the resulting trajectory segments into ParticleTrajectory objects.

Reproducibility guarantee
--------------------------
The RNG seeding follows the *identical* protocol used in BatchRunner:

    master_rng = np.random.default_rng(seed)          # top-level seed
    for each planet:
        planet_rng = np.random.default_rng(
            master_rng.integers(0, 2**32)              # child seed
        )
        for each particle:
            init_state = initializer.generate(planet, planet_rng)

Provided the same seed, n_per_planet, and planet list are used, the nth row
of the labelled_matrix matches the nth entry in the returned TrajectoryDataset.

Cluster label injection
------------------------
The labelled_matrix (shape 300×6) produced by the cluster analysis pass is
read here to attach cluster_raw and cluster_aligned labels to every
ParticleTrajectory.  The matrix now has 4 feature columns (bounce_count,
decay_rate_s, spatial_dispersion_deg, mtbi_s) followed by 2 label columns.  This is what allows the visualiser to colour trajectories
by K-Means assignment without re-running the ML step.

Caching
-------
Trajectory data is expensive to regenerate (~2 min wall time).  After the
first run the dataset is serialised to 'trajectories.npz'.  Subsequent
visualise-mode invocations load the cached file and skip the re-run entirely.
The cache is invalidated only if explicitly deleted.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing  import List, Optional

import numpy as np

from SBS.constants           import (
    ALPHA, LAMBDA, CR, ZENO_CUTOFF, T_MAX, MAX_BOUNCES,
)
from SBS.planets             import Planet, ALL_PLANETS
from SBS.initializer         import ParticleInitializer
from SBS.feature_extractor   import FeatureExtractor
from SBS.simulator           import GravitationalSimulator
from SBS.trajectory_store    import ParticleTrajectory, TrajectoryDataset


# ── Default cache path ────────────────────────────────────────────────────────
DEFAULT_CACHE_PATH = Path("trajectories.npz")

# ── Retry ceiling (must match BatchRunner.MAX_RETRIES = 5) ───────────────────
_MAX_RETRIES = 5


class TrajectoryBatchRunner:
    """
    Batch simulation runner that stores full 3-D trajectory data.

    Parameters
    ----------
    n_per_planet        : int   — particles per planet (must match original batch)
    seed                : int   — master RNG seed (must match original batch)
    alpha               : float — KK coupling (must match original batch)
    lam                 : float — KK length scale  [m]
    cr                  : float — coefficient of restitution
    zeno_cutoff         : float — Zeno-trap threshold  [m/s]
    t_max               : float — max integration time per segment  [s]
    max_bounces         : int   — bounce iteration safety ceiling
    rtol                : float — solver relative tolerance
    atol                : float — solver absolute tolerance
    alt_min_km          : float — minimum spawn altitude  [km]
    alt_max_km          : float — maximum spawn altitude  [km]
    speed_fraction_min  : float — minimum launch speed fraction of v_circ
    speed_fraction_max  : float — maximum launch speed fraction of v_circ
    """

    def __init__(
        self,
        n_per_planet:       int   = 100,
        seed:               int   = 2025,   # must match BatchRunner default
        alpha:              float = ALPHA,
        lam:                float = LAMBDA,
        cr:                 float = CR,
        zeno_cutoff:        float = ZENO_CUTOFF,
        t_max:              float = T_MAX,
        max_bounces:        int   = MAX_BOUNCES,
        rtol:               float = 1e-9,
        atol:               float = 1e-9,
        alt_min_km:         float = 500.0,
        alt_max_km:         float = 1_000.0,
        speed_fraction_min: float = 0.10,
        speed_fraction_max: float = 0.90,
    ):
        self.n_per_planet = n_per_planet
        self.seed         = seed

        # Physics parameters — these must exactly match the original batch run.
        self._alpha       = alpha
        self._lam         = lam
        self._cr          = cr
        self._zeno_cutoff = zeno_cutoff
        self._t_max       = t_max
        self._max_bounces = max_bounces
        self._rtol        = rtol
        self._atol        = atol

        # ParticleInitializer with identical altitude and speed ranges.
        self._initializer = ParticleInitializer(
            alt_min_km         = alt_min_km,
            alt_max_km         = alt_max_km,
            speed_fraction_min = speed_fraction_min,
            speed_fraction_max = speed_fraction_max,
        )

        # Feature extractor — used to decide whether a particle needs a retry
        # (must match the retry logic in BatchRunner exactly).
        self._extractor = FeatureExtractor()

    # ── Internal helpers ──────────────────────────────────────────────────

    def _build_simulator(self, planet: Planet) -> GravitationalSimulator:
        """
        Build a silent GravitationalSimulator with store_trajectories=True.

        store_trajectories=True is the key difference from BatchRunner's
        _build_simulator, which passes False to save memory.
        """
        return GravitationalSimulator(
            G                  = 6.674_30e-11,
            M                  = planet.mass,
            R                  = planet.radius,
            alpha              = self._alpha,
            lam                = self._lam,
            cr                 = self._cr,
            zeno_cutoff        = self._zeno_cutoff,
            t_max              = self._t_max,
            max_bounces        = self._max_bounces,
            rtol               = self._rtol,
            atol               = self._atol,
            verbose            = False,
            store_trajectories = True,   # ← the reason this class exists
        )

    # ── Public API ────────────────────────────────────────────────────────

    def run(
        self,
        labelled_matrix: np.ndarray,
        planets:         Optional[List[Planet]] = None,
        cache_path:      Path | str             = DEFAULT_CACHE_PATH,
    ) -> TrajectoryDataset:
        """
        Re-run the batch and collect trajectories, or load from cache.

        If cache_path exists the saved dataset is loaded immediately (fast path,
        ~0.1 s) and the simulation is skipped.  Delete the .npz file to force
        a full re-run.

        Parameters
        ----------
        labelled_matrix : np.ndarray, shape (N_total, 6)
            Output of the clustering pass.
            Columns 0–3 are the four kinematic features; col 4 is the raw
            K-Means cluster ID; col 5 is the Hungarian-aligned cluster ID.
        planets         : list of Planet, optional — defaults to ALL_PLANETS.
        cache_path      : path to the .npz trajectory cache file.

        Returns
        -------
        TrajectoryDataset  — one ParticleTrajectory per row of labelled_matrix.
        """
        cache_path = Path(cache_path)

        # ── Fast path: load from cache ────────────────────────────────────
        if cache_path.exists():
            print(f"\n  [Cache hit]  Loading trajectories from '{cache_path}' …")
            t0 = time.perf_counter()
            dataset = TrajectoryDataset.load(cache_path)
            print(f"  Loaded {len(dataset)} trajectories in "
                  f"{time.perf_counter() - t0:.2f} s\n")
            return dataset

        # ── Slow path: re-run simulation ──────────────────────────────────
        if planets is None:
            planets = ALL_PLANETS

        n_total = self.n_per_planet * len(planets)
        print(f"\n{'═'*68}")
        print(f"  Trajectory Collection Run  (seed={self.seed})")
        print(f"  Reproducing {n_total} particle trajectories for visualisation …")
        print(f"  (results will be cached to '{cache_path}' afterwards)")
        print(f"{'═'*68}\n")

        all_trajectories: List[ParticleTrajectory] = []

        # Replicate the EXACT RNG seeding from BatchRunner.run() so that
        # particle i in this run matches row i of labelled_matrix.
        master_rng = np.random.default_rng(self.seed)

        global_start = time.perf_counter()

        for planet_idx, planet in enumerate(planets):
            # Child RNG — same draw as in BatchRunner.
            planet_rng = np.random.default_rng(
                master_rng.integers(0, 2**32)
            )
            sim = self._build_simulator(planet)

            row_start = planet_idx * self.n_per_planet
            print(f"  ── {planet.name}  (rows {row_start}–{row_start+self.n_per_planet-1}) ──")

            planet_t0 = time.perf_counter()

            for particle_local_idx in range(self.n_per_planet):
                global_row = row_start + particle_local_idx

                # Extract cluster IDs for this particle from the labelled matrix.
                # The labelled matrix now has 6 columns (4 features + 2 labels):
                #   cols 0–3  feature values
                #   col  4    kmeans_cluster_raw     (arbitrary K-Means ID)
                #   col  5    kmeans_cluster_aligned (Hungarian-remapped ID)
                cluster_raw     = int(labelled_matrix[global_row, 4])
                cluster_aligned = int(labelled_matrix[global_row, 5])

                # ── Retry loop (mirrors BatchRunner exactly) ──────────────
                # We MUST consume the RNG in the same order as the original
                # run, including failed attempts, to keep particle identities
                # in sync.
                for attempt in range(_MAX_RETRIES + 1):
                    init_state = self._initializer.generate(planet, planet_rng)
                    result     = sim.run(init_state)
                    features   = self._extractor.extract(result)

                    if not np.any(np.isnan(features)):
                        # Successful particle — collect its trajectory.
                        traj = ParticleTrajectory(
                            particle_idx    = global_row,
                            planet_idx      = planet_idx,
                            planet_name     = planet.name,
                            planet_radius   = planet.radius,
                            cluster_raw     = cluster_raw,
                            cluster_aligned = cluster_aligned,
                        )

                        # Add each solve_ivp segment's position data.
                        for t_arr, y_mat in result.trajectories:
                            traj.add_segment(y_mat)

                        # Record all surface-impact positions.
                        traj.set_bounce_positions(result.bounce_states)

                        all_trajectories.append(traj)
                        break
                else:
                    # All retries failed: add a placeholder with empty arrays.
                    # This should not occur with valid physics parameters.
                    traj = ParticleTrajectory(
                        particle_idx    = global_row,
                        planet_idx      = planet_idx,
                        planet_name     = planet.name,
                        planet_radius   = planet.radius,
                        cluster_raw     = cluster_raw,
                        cluster_aligned = cluster_aligned,
                    )
                    all_trajectories.append(traj)

                # In-line progress (every 10 particles).
                if (particle_local_idx + 1) % 10 == 0 or particle_local_idx == self.n_per_planet - 1:
                    done    = particle_local_idx + 1
                    elapsed = time.perf_counter() - planet_t0
                    eta     = elapsed / done * (self.n_per_planet - done)
                    print(f"\r    {done:3d}/{self.n_per_planet}  "
                          f"elapsed={elapsed:.1f}s  ETA={eta:.1f}s  ",
                          end="", flush=True)

            print(f"\n    Done  ({time.perf_counter() - planet_t0:.1f}s)\n")

        total_wall = time.perf_counter() - global_start
        print(f"  All {n_total} trajectories collected in {total_wall:.1f}s")

        # ── Assemble and cache the dataset ────────────────────────────────
        dataset = TrajectoryDataset(all_trajectories)
        dataset.save(cache_path)
        print(f"  Cached to '{cache_path}'  "
              f"({cache_path.with_suffix('.npz').stat().st_size / 1024:.1f} KB)\n")

        return dataset
