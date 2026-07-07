# SBS/batch_runner.py
"""
Batch simulation engine: runs N particles per planet across multiple planets
and assembles the results into a single unlabelled feature matrix.

Architecture
------------
BatchRunner owns a ParticleInitializer, a FeatureExtractor, and constructs
a fresh GravitationalSimulator for each planet (so M and R are correctly set
per planet while all KK/bounce parameters remain global).

Output contract
---------------
The public method `run()` returns a NumPy ndarray of shape (N_total, 4)
where N_total = n_particles_per_planet × len(planets).  Row ordering is:

    rows 0   … N−1     → planet[0]   (e.g. Earth)
    rows N   … 2N−1    → planet[1]   (e.g. Mars)
    rows 2N  … 3N−1    → planet[2]   (e.g. Jupiter)

    columns → [bounce_count, decay_rate_s, spatial_dispersion_deg, mtbi_s]

The matrix is intentionally unlabelled (no planet ID column) to mimic the
setting of recovering a steganographic signal from a degraded transmission:
the batch consumer must infer structure purely from the numeric features.

Retry logic
-----------
For a negligible fraction of particles the trajectory may not reach capture
within T_MAX (e.g. an unusually circular orbit at high speed).  When
FeatureExtractor returns [nan, nan, nan, nan] the row is re-run with a fresh
random state drawn from the same RNG stream.  Up to MAX_RETRIES retries are
allowed per particle before the nan row is accepted to prevent infinite loops.

Progress reporting
------------------
A compact per-planet progress bar is printed to stdout showing elapsed count,
capture rate, and estimated remaining particles.  This is the only console
output during a batch run (the underlying simulator is silenced with
verbose=False).
"""

from __future__ import annotations

import time
from typing import List, Optional

import numpy as np

from SBS.constants        import ALPHA, LAMBDA, CR, ZENO_CUTOFF, T_MAX, MAX_BOUNCES
from SBS.planets          import Planet, ALL_PLANETS
from SBS.initializer      import ParticleInitializer
from SBS.feature_extractor import FeatureExtractor
from SBS.simulator        import GravitationalSimulator


# ─── Constants for batch behaviour ───────────────────────────────────────────

# Maximum number of re-runs for a single particle that does not reach capture.
MAX_RETRIES = 5


class BatchRunner:
    """
    Coordinates a multi-planet, multi-particle simulation campaign.

    Parameters
    ----------
    n_per_planet        : int    — particles to simulate per planet
    seed                : int    — master RNG seed (reproducibility)
    alpha               : float  — KK coupling parameter (shared across planets)
    lam                 : float  — KK length scale  [m]  (shared across planets)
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
    """

    def __init__(
        self,
        n_per_planet:       int   = 100,
        seed:               int   = 0,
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

        # Physics parameters shared across all planet simulators.
        self._alpha       = alpha
        self._lam         = lam
        self._cr          = cr
        self._zeno_cutoff = zeno_cutoff
        self._t_max       = t_max
        self._max_bounces = max_bounces
        self._rtol        = rtol
        self._atol        = atol

        # Particle initialiser (altitude & speed ranges).
        self._initializer = ParticleInitializer(
            alt_min_km         = alt_min_km,
            alt_max_km         = alt_max_km,
            speed_fraction_min = speed_fraction_min,
            speed_fraction_max = speed_fraction_max,
        )

        # Feature extractor (stateless, shared across all runs).
        self._extractor = FeatureExtractor()

    # ── Internal helpers ──────────────────────────────────────────────────

    def _build_simulator(self, planet: Planet) -> GravitationalSimulator:
        """
        Construct a planet-specific simulator, inheriting all shared parameters.

        Parameters
        ----------
        planet : Planet — sets M and R for this simulator instance.

        Returns
        -------
        GravitationalSimulator  — silenced (verbose=False), no trajectory store.
        """
        return GravitationalSimulator(
            G                  = 6.674_30e-11,   # [N m² kg⁻²]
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
            verbose            = False,   # suppress per-bounce console output
            store_trajectories = False,   # don't accumulate trajectory arrays
        )

    @staticmethod
    def _progress_line(
        planet_name: str,
        done:        int,
        total:       int,
        n_captured:  int,
        n_nan:       int,
        elapsed_s:   float,
    ) -> str:
        """
        Format a single-line progress report for one planet's batch.

        Parameters
        ----------
        planet_name : str   — planet label
        done        : int   — particles completed so far
        total       : int   — target count
        n_captured  : int   — particles successfully captured
        n_nan       : int   — particles that ended with nan features
        elapsed_s   : float — wall-clock seconds spent so far

        Returns
        -------
        str — formatted progress string (ends with \\r for in-place update)
        """
        pct          = 100.0 * done / total if total > 0 else 0.0
        capture_rate = 100.0 * n_captured / done if done > 0 else 0.0

        # Estimate time remaining from average per-particle wall time.
        avg_s    = elapsed_s / done if done > 0 else 0.0
        eta_s    = avg_s * (total - done)
        eta_str  = f"{eta_s:6.1f}s" if done > 0 else "   ?.?s"

        # Build a simple ASCII progress bar of fixed width.
        bar_width = 20
        filled    = int(bar_width * done / total) if total > 0 else 0
        bar       = "█" * filled + "░" * (bar_width - filled)

        return (
            f"  {planet_name:<8s}  [{bar}] "
            f"{done:4d}/{total}  {pct:5.1f}%  "
            f"captured={capture_rate:5.1f}%  nan={n_nan:3d}  ETA={eta_str}"
        )

    # ── Public API ────────────────────────────────────────────────────────

    def run(
        self,
        planets: Optional[List[Planet]] = None,
    ) -> np.ndarray:
        """
        Execute the full batch simulation and return the feature matrix.

        Parameters
        ----------
        planets : list of Planet, optional
            Planets to iterate over.  Defaults to ALL_PLANETS (Earth, Mars,
            Jupiter).  The order determines row ordering in the output matrix.

        Returns
        -------
        np.ndarray, shape (N_total, 4)
            Unlabelled feature matrix.  Rows are ordered planet-by-planet
            (n_per_planet consecutive rows per planet).
            Columns: [bounce_count, decay_rate_s, spatial_dispersion_deg, mtbi_s]
            Rows with unsuccessful simulation are filled with np.nan.
        """
        if planets is None:
            planets = ALL_PLANETS

        n_total  = self.n_per_planet * len(planets)
        # Pre-allocate the result matrix with 4 feature columns.
        # NaN fill ensures any particle that fails all retries leaves a
        # recognisable sentinel row rather than a zero-filled one.
        matrix   = np.full((n_total, 4), np.nan, dtype=np.float64)

        # Master RNG: seeded once, sub-streams created per planet so that
        # adding/removing planets does not disturb unrelated sub-streams.
        master_rng = np.random.default_rng(self.seed)

        print(f"\n{'═'*72}")
        print(f"  Batch Simulation — KK Gravitational Mechanics")
        print(f"  Planets : {[p.name for p in planets]}")
        print(f"  N/planet: {self.n_per_planet}   Total: {n_total}")
        print(f"  KK α = {self._alpha},  λ = {self._lam:.2e} m")
        print(f"  C_R = {self._cr},  Zeno cutoff = {self._zeno_cutoff} m/s")
        print(f"{'═'*72}\n")

        global_start = time.perf_counter()

        # ── Outer loop: iterate over planets ─────────────────────────────
        for planet_idx, planet in enumerate(planets):

            # Each planet gets an independent child RNG so that changing
            # n_per_planet for one planet doesn't affect others.
            planet_rng = np.random.default_rng(
                master_rng.integers(0, 2**32)
            )

            # Build the simulator once per planet (M and R change per body).
            sim = self._build_simulator(planet)

            # Row slice in the output matrix for this planet.
            row_start = planet_idx * self.n_per_planet
            row_end   = row_start  + self.n_per_planet

            print(f"  ── {planet.name}  "
                  f"(M = {planet.mass:.3e} kg,  R = {planet.radius:.3e} m) ──")

            planet_start = time.perf_counter()
            n_captured   = 0
            n_nan        = 0

            # ── Inner loop: iterate over particles for this planet ────────
            for particle_idx in range(self.n_per_planet):

                row_idx = row_start + particle_idx

                # Retry loop: re-draw if the particle fails to capture.
                for attempt in range(MAX_RETRIES + 1):

                    # Draw a fresh random initial state.
                    init_state = self._initializer.generate(planet, planet_rng)

                    # Run the single-particle simulation.
                    result = sim.run(init_state)

                    # Extract the three features.
                    features = self._extractor.extract(result)

                    # Accept if no nan; otherwise retry with a new draw.
                    if not np.any(np.isnan(features)):
                        matrix[row_idx] = features
                        n_captured += 1
                        break
                    # Loop ends: if all retries exhausted, nan row is kept.

                else:
                    # All MAX_RETRIES attempts yielded nan — accept the nan row.
                    n_nan += 1

                # ── Print in-place progress line ──────────────────────────
                elapsed = time.perf_counter() - planet_start
                done    = particle_idx + 1
                line    = self._progress_line(
                    planet.name, done, self.n_per_planet,
                    n_captured, n_nan, elapsed
                )
                # '\r' moves cursor to line start; end='' prevents newline.
                print(f"\r{line}", end="", flush=True)

            # Newline after the progress bar to not overwrite it.
            print()

            # Per-planet summary line.
            planet_wall = time.perf_counter() - planet_start
            print(
                f"    Done: {n_captured}/{self.n_per_planet} captured  "
                f"({n_nan} nan rows)  "
                f"wall time = {planet_wall:.1f}s\n"
            )

        # ── Final summary ─────────────────────────────────────────────────
        total_wall   = time.perf_counter() - global_start
        total_nan    = int(np.sum(np.any(np.isnan(matrix), axis=1)))
        total_ok     = n_total - total_nan

        print(f"{'═'*72}")
        print(f"  Batch complete")
        print(f"  Total particles     : {n_total}")
        print(f"  Successfully captured: {total_ok}  ({100*total_ok/n_total:.1f}%)")
        print(f"  NaN rows            : {total_nan}")
        print(f"  Total wall time     : {total_wall:.2f} s")
        print(f"  Feature matrix shape: {matrix.shape}")
        print(f"{'═'*72}\n")

        return matrix
