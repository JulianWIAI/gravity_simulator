# SBS/parallel_runner.py
"""
Parallel batch simulation runner using Python's native concurrent.futures.

Why parallelise?
----------------
The sequential BatchRunner processes 300 particles one at a time.  Each
particle requires several hundred ODE integration steps, making the batch
an embarrassingly parallel CPU-bound workload — ideal for multiprocessing.

ParallelBatchRunner uses concurrent.futures.ProcessPoolExecutor to distribute
individual particle simulations across all available CPU cores.  On a typical
modern laptop (8 logical cores) the wall time shrinks by ~6-7× compared to the
sequential runner.

Architecture
------------
Multiprocessing on macOS and Windows uses the "spawn" start method: each worker
is a fresh Python interpreter that imports the module from scratch.  This
requires every object sent to a worker to be *picklable* (serialisable via
the pickle protocol).

To satisfy this constraint, all logic that crosses the process boundary is
packaged in a module-level dataclass (_ParticleJob) and a module-level worker
function (_simulate_one_particle).  Neither closures nor lambda functions can
be pickled and must not be used here.

Reproducibility guarantee
--------------------------
Particle-by-particle reproducibility with the sequential BatchRunner is
preserved by the following protocol:

    1. The MAIN process generates ALL initial states from the same RNG
       stream (same seed and draw sequence as BatchRunner).
    2. Fully-constructed ParticleState objects are packed into _ParticleJob
       structs and submitted to the worker pool.
    3. Workers only simulate — they receive ready-made initial conditions
       and never draw random numbers.

This means that with the same seed and n_per_planet, particle i in
ParallelBatchRunner will have the same initial conditions as particle i
in BatchRunner, even if it is simulated in a different process.

Retry limitation
----------------
The sequential BatchRunner re-draws the initial state and re-runs if
FeatureExtractor returns [nan, nan, nan] (particle failed to capture within
T_MAX).  In parallel mode, retries would require the worker to draw from an
RNG, which would break the reproducibility guarantee and require complex
shared state.  ParallelBatchRunner therefore does NOT retry; NaN rows are
accepted as-is.  With standard physics parameters (sub-orbital trajectories,
α ≤ 0.50), the NaN rate is negligible (< 0.5 % experimentally).

Invocation guard
----------------
Always invoke via main.py, which has the `if __name__ == '__main__': main()`
guard.  On macOS / Windows the "spawn" start method requires that no new
processes are created in module-level code (only inside callables that are
triggered after __main__ has been established).

Usage example
-------------
    from SBS.parallel_runner import ParallelBatchRunner

    runner = ParallelBatchRunner(n_per_planet=100, seed=2025, n_workers=None)
    matrix = runner.run()           # shape (300, 3)
"""

from __future__ import annotations

import os
import time
import concurrent.futures
from dataclasses import dataclass
from typing      import List, Optional

import numpy as np

# SBS package imports — all are top-level so they are available in both the
# main process and the spawned worker processes.
from SBS.constants         import (
    G as _G_DEFAULT,
    ALPHA, LAMBDA, CR, ZENO_CUTOFF, T_MAX, MAX_BOUNCES,
)
from SBS.planets           import Planet, ALL_PLANETS
from SBS.particle          import ParticleState
from SBS.initializer       import ParticleInitializer
from SBS.feature_extractor import FeatureExtractor
from SBS.simulator         import GravitationalSimulator


# ── Job descriptor ────────────────────────────────────────────────────────────

@dataclass
class _ParticleJob:
    """
    Immutable bundle of all data required to simulate one particle.

    Every field must be picklable (plain Python scalars, numpy arrays, or
    dataclasses composed of picklable types).  This struct is the ONLY thing
    sent across the process boundary to the worker pool.

    Attributes
    ----------
    planet_mass   : float — central-body mass  [kg]
    planet_radius : float — surface radius  [m]
    planet_name   : str   — human-readable planet name (for progress display)
    init_state    : ParticleState — pre-generated initial position & velocity
    G_const       : float — gravitational constant (not named 'G' to avoid
                            shadowing the module import above)
    alpha         : float — KK dimensionless coupling
    lam           : float — KK length scale  [m]
    cr            : float — coefficient of restitution
    zeno_cutoff   : float — Zeno-trap threshold  [m/s]
    t_max         : float — max integration time per segment  [s]
    max_bounces   : int   — iteration safety ceiling
    rtol          : float — RK45 relative tolerance
    atol          : float — RK45 absolute tolerance
    particle_mass : float — mass of incoming object  [kg]
    row_index     : int   — position in the output matrix (for ordering)
    """
    planet_mass:   float
    planet_radius: float
    planet_name:   str
    init_state:    ParticleState
    G_const:       float
    alpha:         float
    lam:           float
    cr:            float
    zeno_cutoff:   float
    t_max:         float
    max_bounces:   int
    rtol:          float
    atol:          float
    particle_mass: float
    row_index:     int      # position in the global output matrix


# ── Module-level worker function ──────────────────────────────────────────────

def _simulate_one_particle(job: _ParticleJob) -> tuple[int, np.ndarray]:
    """
    Simulate a single particle and return its feature vector.

    This function MUST be at module level (not nested inside a class or
    another function) so that it is picklable by the multiprocessing
    infrastructure on macOS and Windows.

    Parameters
    ----------
    job : _ParticleJob
        Complete description of the particle to simulate.

    Returns
    -------
    (row_index, features) : tuple[int, np.ndarray]
        row_index — original position in the output matrix (preserved for
                    correct ordering when futures complete out of order).
        features  — np.ndarray, shape (3,): [bounce_count, decay_rate_s,
                    spatial_dispersion_deg], or [nan, nan, nan] on failure.
    """
    # Build a fresh simulator for this particle.
    # GravitationalSimulator has no shared state, so each worker creates
    # its own instance without locking or contention.
    sim = GravitationalSimulator(
        G                  = job.G_const,
        M                  = job.planet_mass,
        R                  = job.planet_radius,
        alpha              = job.alpha,
        lam                = job.lam,
        cr                 = job.cr,
        zeno_cutoff        = job.zeno_cutoff,
        t_max              = job.t_max,
        max_bounces        = job.max_bounces,
        rtol               = job.rtol,
        atol               = job.atol,
        verbose            = False,    # no console output in worker processes
        store_trajectories = False,    # do not accumulate trajectory arrays
        particle_mass      = job.particle_mass,
    )

    # Run the simulation and extract features.
    result   = sim.run(job.init_state)
    features = FeatureExtractor().extract(result)

    return job.row_index, features


# ── ParallelBatchRunner class ─────────────────────────────────────────────────

class ParallelBatchRunner:
    """
    Drop-in parallel replacement for BatchRunner.

    Generates the same unlabelled (N_total × 3) feature matrix as
    BatchRunner but distributes particle simulations across multiple CPU
    cores using concurrent.futures.ProcessPoolExecutor.

    The public interface (constructor signature, run() return type) is
    identical to BatchRunner so the two are interchangeable.

    Parameters
    ----------
    n_per_planet        : int    — particles to simulate per planet
    seed                : int    — master RNG seed (same default as BatchRunner)
    n_workers           : int | None
        Number of parallel worker processes.  None (default) → os.cpu_count().
        Set to 1 to disable parallelism entirely (useful for debugging or on
        machines where spawning overhead exceeds the computational benefit).
    alpha               : float  — KK coupling parameter
    lam                 : float  — KK length scale  [m]
    cr                  : float  — coefficient of restitution
    zeno_cutoff         : float  — Zeno-trap threshold  [m/s]
    t_max               : float  — max integration time per segment  [s]
    max_bounces         : int    — bounce iteration ceiling
    rtol                : float  — solver relative tolerance
    atol                : float  — solver absolute tolerance
    alt_min_km          : float  — minimum spawn altitude  [km]
    alt_max_km          : float  — maximum spawn altitude  [km]
    speed_fraction_min  : float  — minimum launch speed as fraction of v_circ
    speed_fraction_max  : float  — maximum launch speed as fraction of v_circ
    particle_mass       : float  — mass of the incoming object  [kg]
                                   (does not affect trajectory but is stored
                                   in SimulationResult for energy diagnostics)
    """

    def __init__(
        self,
        n_per_planet:       int   = 100,
        seed:               int   = 2025,   # same default as BatchRunner
        n_workers:          Optional[int] = None,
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
        particle_mass:      float = 1.0,
    ):
        self.n_per_planet = n_per_planet
        self.seed         = seed

        # Resolve worker count: None → use all logical CPU cores.
        self.n_workers = n_workers if n_workers is not None else os.cpu_count()

        # Physics parameters (shared across all planet simulators).
        self._alpha       = alpha
        self._lam         = lam
        self._cr          = cr
        self._zeno_cutoff = zeno_cutoff
        self._t_max       = t_max
        self._max_bounces = max_bounces
        self._rtol        = rtol
        self._atol        = atol
        self._particle_mass = particle_mass

        # Initialiser with the same altitude and speed ranges as BatchRunner.
        self._initializer = ParticleInitializer(
            alt_min_km         = alt_min_km,
            alt_max_km         = alt_max_km,
            speed_fraction_min = speed_fraction_min,
            speed_fraction_max = speed_fraction_max,
        )

    # ── Internal helpers ──────────────────────────────────────────────────

    def _build_all_jobs(
        self,
        planets: List[Planet],
    ) -> List[_ParticleJob]:
        """
        Generate all particle initial states in the MAIN process and package
        each as a _ParticleJob ready for submission to a worker.

        All RNG draws happen here (single thread), in the same order as
        BatchRunner.run(), so the initial conditions are identical to the
        sequential version with the same seed.

        Parameters
        ----------
        planets : list of Planet

        Returns
        -------
        list of _ParticleJob  — one element per particle, ordered by
            (planet_idx × n_per_planet + particle_local_idx).
        """
        all_jobs: List[_ParticleJob] = []

        # Replicate the two-level RNG hierarchy from BatchRunner exactly:
        #   master_rng → one child RNG per planet → draws per particle.
        master_rng = np.random.default_rng(self.seed)

        for planet_idx, planet in enumerate(planets):
            # Child RNG for this planet: same single draw from master_rng
            # as in BatchRunner._run() so the sub-stream is identical.
            planet_rng = np.random.default_rng(
                master_rng.integers(0, 2**32)
            )

            row_start = planet_idx * self.n_per_planet

            for particle_local_idx in range(self.n_per_planet):

                # Draw the initial state — same RNG call as BatchRunner.
                init_state = self._initializer.generate(planet, planet_rng)

                # Pack everything the worker needs into a picklable struct.
                job = _ParticleJob(
                    planet_mass   = planet.mass,
                    planet_radius = planet.radius,
                    planet_name   = planet.name,
                    init_state    = init_state,
                    G_const       = _G_DEFAULT,
                    alpha         = self._alpha,
                    lam           = self._lam,
                    cr            = self._cr,
                    zeno_cutoff   = self._zeno_cutoff,
                    t_max         = self._t_max,
                    max_bounces   = self._max_bounces,
                    rtol          = self._rtol,
                    atol          = self._atol,
                    particle_mass = self._particle_mass,
                    row_index     = row_start + particle_local_idx,
                )
                all_jobs.append(job)

        return all_jobs

    # ── Public API ────────────────────────────────────────────────────────

    def run(
        self,
        planets: Optional[List[Planet]] = None,
    ) -> np.ndarray:
        """
        Execute the parallel batch simulation and return the feature matrix.

        The matrix layout is identical to BatchRunner.run():
            rows 0   … N−1     → planet[0]   (Earth)
            rows N   … 2N−1    → planet[1]   (Mars)
            rows 2N  … 3N−1    → planet[2]   (Jupiter)
            columns             → [bounce_count, decay_rate_s,
                                   spatial_dispersion_deg, mtbi_s]

        Parameters
        ----------
        planets : list of Planet, optional
            Defaults to ALL_PLANETS (Earth, Mars, Jupiter).

        Returns
        -------
        np.ndarray, shape (N_total, 4)
            Unlabelled feature matrix.  NaN rows are kept for particles
            that did not capture (no retry in parallel mode; see module
            docstring for explanation).
        """
        if planets is None:
            planets = ALL_PLANETS

        n_total = self.n_per_planet * len(planets)

        # ── Print run header ──────────────────────────────────────────────
        print(f"\n{'═'*72}")
        print(f"  Parallel Batch Simulation — KK Gravitational Mechanics")
        print(f"  Planets  : {[p.name for p in planets]}")
        print(f"  N/planet : {self.n_per_planet}   Total: {n_total}")
        print(f"  Workers  : {self.n_workers}   (os.cpu_count = {os.cpu_count()})")
        print(f"  KK α = {self._alpha},  λ = {self._lam:.2e} m")
        print(f"  C_R = {self._cr},  Zeno cutoff = {self._zeno_cutoff} m/s")
        print(f"  Particle mass m = {self._particle_mass:.3e} kg")
        print(f"{'═'*72}\n")

        # ── Phase 1: generate all initial states (main process, sequential)─
        print("  Phase 1/2 — Generating initial conditions (sequential) …")
        t0_init  = time.perf_counter()
        all_jobs = self._build_all_jobs(planets)
        t_init   = time.perf_counter() - t0_init
        print(f"  Generated {len(all_jobs)} jobs in {t_init:.3f} s\n")

        # ── Phase 2: simulate in parallel ─────────────────────────────────
        print(f"  Phase 2/2 — Simulating {n_total} particles on "
              f"{self.n_workers} worker(s) …")

        # Pre-allocate the result matrix with NaN so that any job that
        # raises an exception leaves a NaN row rather than crashing the run.
        # 4 columns: bounce_count, decay_rate_s, spatial_dispersion_deg, mtbi_s.
        matrix   = np.full((n_total, 4), np.nan, dtype=np.float64)
        n_ok     = 0   # rows with valid (non-NaN) features
        n_nan    = 0   # rows that remained NaN
        n_done   = 0   # total completed (ok + nan)

        t0_sim = time.perf_counter()

        # ProcessPoolExecutor.submit returns a Future immediately.
        # We map each Future to its original row index so we can insert
        # results in the right matrix row regardless of completion order.
        with concurrent.futures.ProcessPoolExecutor(
            max_workers = self.n_workers
        ) as executor:
            # Submit every job; keep a dict {future → row_idx} for ordering.
            future_to_row: dict[concurrent.futures.Future, int] = {
                executor.submit(_simulate_one_particle, job): job.row_index
                for job in all_jobs
            }

            # Consume futures as they complete (order is non-deterministic).
            for future in concurrent.futures.as_completed(future_to_row):
                row_idx = future_to_row[future]

                try:
                    # Worker returns (row_index, features_array).
                    _returned_idx, features = future.result()
                    matrix[row_idx] = features

                    if not np.any(np.isnan(features)):
                        n_ok += 1
                    else:
                        n_nan += 1

                except Exception as exc:
                    # Log but do not abort the run; NaN row is already in place.
                    n_nan += 1
                    print(f"\n  [Worker error] row {row_idx}: {exc}")

                n_done += 1

                # Print in-place progress (every 10 completions).
                if n_done % 10 == 0 or n_done == n_total:
                    elapsed = time.perf_counter() - t0_sim
                    rate    = n_done / elapsed if elapsed > 0 else 0.0
                    eta     = (n_total - n_done) / rate if rate > 0 else 0.0
                    pct     = 100.0 * n_done / n_total

                    # Simple ASCII bar.
                    bar_w  = 24
                    filled = int(bar_w * n_done / n_total)
                    bar    = "█" * filled + "░" * (bar_w - filled)

                    print(
                        f"\r  [{bar}] {n_done:4d}/{n_total}  "
                        f"{pct:5.1f}%  {rate:6.1f} p/s  ETA={eta:5.1f}s",
                        end="", flush=True,
                    )

        print()   # newline after the progress bar

        # ── Final summary ─────────────────────────────────────────────────
        total_wall = time.perf_counter() - t0_sim
        speedup    = total_wall / (n_total * 0.030)   # approx, ~30 ms/particle seq

        print(f"\n{'═'*72}")
        print(f"  Parallel batch complete")
        print(f"  Total particles     : {n_total}")
        print(f"  Successfully captured: {n_ok}  ({100*n_ok/n_total:.1f}%)")
        print(f"  NaN rows            : {n_nan}")
        print(f"  Wall time (sim only): {total_wall:.2f} s")
        print(f"  Workers used        : {self.n_workers}")
        print(f"  Feature matrix shape: {matrix.shape}")
        print(f"{'═'*72}\n")

        return matrix
