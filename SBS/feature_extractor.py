# SBS/feature_extractor.py
"""
Extracts the four hidden-signature features from a completed SimulationResult.

Physical motivation
-------------------
We are searching for the steganographic imprint of the massive graviton—
a subtle deviation from Newtonian gravity encoded in the collective statistics
of many inelastic-bounce events.  The four extracted features probe different
aspects of the particle's energy dissipation history:

Feature 1 — Total Bounce Count (n_bounces)
    The integer number of surface impacts before Zeno-trap capture.
    In pure Newtonian gravity the bounce-count distribution depends only on
    C_R, the initial kinetic energy, and the planet's escape speed.  The KK
    correction slightly alters the impact speed at each bounce, changing the
    total count in a mass- and length-scale-dependent way.

Feature 2 — Decay Rate  [s]
    Δt = t_capture − t_first_impact
    The elapsed physical time from the first impact to the final capture.
    This measures how rapidly the particle loses its bounce energy after
    first contact.  A stronger KK force (larger α, smaller λ) accelerates
    the final descent, compressing Δt.

Feature 3 — Spatial Dispersion  [degrees]
    θ = arccos( r̂_first · r̂_final )
    The great-circle angular distance between the first-impact coordinate
    on the planet surface and the final resting coordinate.
    Captures whether the tangential momentum carried through each bounce
    transports the particle across the surface.  KK corrections modify the
    tangential-to-normal velocity ratio at each impact, biasing this walk.

Feature 4 — Mean Time Between Impacts  (MTBI)  [s]
    MTBI = decay_rate_s / bounce_count
    The average time elapsed between consecutive surface impacts, computed
    as the total decay window divided by the number of impacts.  This
    kinematic telemetry encodes the orbital period structure: lighter
    gravity (Mars) produces longer arcs between bounces, while stronger
    or KK-enhanced gravity (Jupiter) shortens the free-flight segments.
    MTBI is undefined (nan) for uncaptured particles, mirroring the same
    missing-data convention as decay_rate_s.

Missing-data convention
-----------------------
If a particle was not captured (time-limit exit, solver failure, or zero
bounces), all four features are set to np.nan so that downstream analysis
can filter or impute them separately from genuine captures.
"""

from __future__ import annotations

import numpy as np

from SBS.simulator import SimulationResult


class FeatureExtractor:
    """
    Stateless transformer: SimulationResult → 1-D feature vector of length 4.

    Usage
    -----
    extractor = FeatureExtractor()
    features  = extractor.extract(result)  # shape (4,)
    """

    # Indices into the returned feature vector (document the layout clearly).
    IDX_BOUNCE_COUNT       = 0
    IDX_DECAY_RATE         = 1
    IDX_SPATIAL_DISPERSION = 2
    IDX_MTBI               = 3   # Mean Time Between Impacts  [s]

    # ── Public API ────────────────────────────────────────────────────────

    def extract(self, result: SimulationResult) -> np.ndarray:
        """
        Extract the four graviton-signature features from a simulation result.

        Parameters
        ----------
        result : SimulationResult
            Output from GravitationalSimulator.run().  Must have been run to
            completion (captured=True is ideal; uncaptured rows get np.nan).

        Returns
        -------
        np.ndarray, shape (4,)
            [bounce_count, decay_rate_s, spatial_dispersion_deg, mtbi_s]

            bounce_count           — float (cast from int for matrix uniformity)
            decay_rate_s           — seconds elapsed first-impact → capture
            spatial_dispersion_deg — great-circle degrees first → final position
            mtbi_s                 — mean seconds between consecutive impacts
                                     = decay_rate_s / bounce_count
        """

        # ── Degenerate case: no bounces at all ────────────────────────────
        # Happens only if T_MAX elapsed before the first surface impact (very
        # unlikely with sub-orbital trajectories, but must be handled).
        if result.n_bounces == 0 or result.final_state is None:
            return np.array([np.nan, np.nan, np.nan, np.nan])

        # ── Feature 1: Total Bounce Count ────────────────────────────────
        # Cast to float so the feature matrix is a homogeneous float64 array.
        bounce_count = float(result.n_bounces)

        # ── Feature 2: Decay Rate ─────────────────────────────────────────
        # Physical time elapsed from the very first impact until the Zeno-trap
        # fires.  Only meaningful for captured particles; set to nan otherwise.
        t_first_impact = result.bounce_states[0].time   # [s]
        t_final        = result.final_state.time        # [s]

        if result.captured:
            # Normal case: particle was captured by Zeno trap.
            decay_rate = t_final - t_first_impact        # [s] ≥ 0
        else:
            # Particle was not captured (time-out or error).
            # Decay rate is not defined; flag as missing.
            decay_rate = np.nan

        # ── Feature 3: Spatial Dispersion ────────────────────────────────
        # Great-circle angle between the first-impact location and the final
        # resting coordinate, both projected onto the unit sphere (r̂).
        #
        # arccos is numerically unstable near 0 and π; np.clip guards against
        # out-of-range dot products due to floating-point rounding.
        p_first = result.bounce_states[0].position    # [m] — first impact
        p_final = result.final_state.position         # [m] — final resting spot

        r_first = np.linalg.norm(p_first)
        r_final = np.linalg.norm(p_final)

        if r_first > 0.0 and r_final > 0.0:
            # Unit radial vectors at first impact and final position.
            hat_first = p_first / r_first
            hat_final = p_final / r_final

            # Cosine of the great-circle angle via dot product of unit vectors.
            cos_theta = float(np.dot(hat_first, hat_final))
            cos_theta = np.clip(cos_theta, -1.0, 1.0)   # guard fp rounding

            # Angular separation in degrees (intuitive units for surface arcs).
            spatial_dispersion = float(np.degrees(np.arccos(cos_theta)))
        else:
            # Degenerate geometry (particle somehow at origin).
            spatial_dispersion = np.nan

        # ── Feature 4: Mean Time Between Impacts (MTBI) ──────────────────
        # MTBI = decay_rate_s / bounce_count
        #
        # This ratio captures the average orbital arc duration between
        # consecutive surface strikes.  A higher-gravity environment
        # (or KK-enhanced short-range force) pulls the particle back to
        # the surface faster, shrinking MTBI.  Planets with lower surface
        # gravity (Mars) produce systematically larger MTBI values.
        #
        # MTBI is set to nan whenever decay_rate is nan (i.e. uncaptured
        # particle), following the same missing-data convention as Feature 2.
        # bounce_count is guaranteed > 0 at this point (guarded above), so
        # the division is safe.
        if np.isnan(decay_rate):
            # Uncaptured particle: MTBI is undefined.
            mtbi = np.nan
        else:
            # Normal case: average inter-impact interval in seconds.
            mtbi = decay_rate / bounce_count

        # ── Pack and return ───────────────────────────────────────────────
        return np.array([bounce_count, decay_rate, spatial_dispersion, mtbi],
                        dtype=np.float64)

    # ── Convenience ───────────────────────────────────────────────────────

    @staticmethod
    def feature_names() -> list:
        """
        Return human-readable names for the four feature columns.
        Useful for labelled diagnostics even though the output matrix is
        deliberately unlabelled.
        """
        return [
            "bounce_count",           # col 0 — integer, cast to float
            "decay_rate_s",           # col 1 — seconds
            "spatial_dispersion_deg", # col 2 — degrees
            "mtbi_s",                 # col 3 — mean time between impacts [s]
        ]
