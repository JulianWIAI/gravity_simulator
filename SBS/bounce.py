# SBS/bounce.py
"""
Inelastic surface-scattering (bounce) physics.

At the moment of impact the pre-impact velocity v is decomposed into:

    v_n  =  (v · r̂) r̂          — normal component (along the surface normal,
                                    points inward at impact, so v · r̂ < 0)
    v_t  =  v − v_n              — tangential component (lies in the surface plane)

The post-impact velocity is:

    v′  =  v_t − C_R v_n
        =  v_t + C_R |v · r̂| r̂   — normal component reversed & attenuated,
                                     tangential component preserved.

Checking the sign convention:
    • v · r̂ < 0 at impact  →  v_n points toward centre (inward).
    • −C_R v_n  =  C_R |v · r̂| r̂  points outward  →  particle bounces away.

Zeno-trap cutoff
----------------
After many bounces the particle's normal kinetic energy diminishes.  If the
post-bounce normal speed C_R |v_n_pre| < ZENO_CUTOFF the particle is
considered "captured" — its velocity is zeroed and the simulation loop
is terminated.  Without this check the simulator would iterate indefinitely
over infinitesimally small bounces (Zeno's paradox in discrete event form).
"""

from __future__ import annotations

import numpy as np

from SBS.constants import CR, ZENO_CUTOFF


def compute_bounce(
    position:    np.ndarray,
    velocity:    np.ndarray,
    cr:          float = CR,
    zeno_cutoff: float = ZENO_CUTOFF,
) -> tuple[np.ndarray, bool]:
    """
    Apply inelastic scattering physics at the planetary surface.

    Parameters
    ----------
    position    : np.ndarray, shape (3,)
        Particle position at the moment of impact  [m].
        Used only to derive the outward surface normal r̂.
    velocity    : np.ndarray, shape (3,)
        Pre-impact velocity vector  [m/s].
        Expected to satisfy v · r̂ < 0 (particle moving inward).
    cr          : float
        Coefficient of restitution  [0, 1].
        0 → perfectly inelastic (all normal KE lost),
        1 → perfectly elastic   (normal KE conserved).
    zeno_cutoff : float
        Minimum post-bounce normal speed to continue bouncing  [m/s].

    Returns
    -------
    v_post   : np.ndarray, shape (3,)
        Post-impact velocity vector  [m/s].
        Zeroed if the Zeno trap fires.
    captured : bool
        True  → Zeno trap triggered; particle should be considered at rest.
        False → bounce is energetically significant; restart integration.
    """

    # ── Outward surface-normal unit vector ────────────────────────────────
    # At the impact point the outward normal is simply r̂ = position / |position|.
    r      = np.linalg.norm(position)
    r_hat  = position / r             # unit vector pointing away from centre

    # ── Normal velocity component ──────────────────────────────────────────
    # Scalar projection of v onto the outward normal.
    # At impact this should be negative (particle moving inward / downward).
    v_n_scalar = np.dot(velocity, r_hat)           # < 0 at impact
    v_n        = v_n_scalar * r_hat                # vector, points inward

    # ── Tangential velocity component ─────────────────────────────────────
    # What remains after removing the radial part; lies in the surface plane.
    v_t = velocity - v_n

    # ── Apply coefficient of restitution ──────────────────────────────────
    # The normal component is reversed (−v_n points outward) and attenuated.
    # The tangential component is kept unchanged (frictionless surface).
    #
    #   v′ = v_t − C_R · v_n
    #
    # Because v_n points inward (negative scalar), −C_R · v_n points outward.
    v_post = v_t - cr * v_n

    # ── Zeno-trap check ───────────────────────────────────────────────────
    # Post-bounce normal speed = C_R × |v_n_scalar|.
    # (The magnitude of the outward bounce component.)
    v_n_post_magnitude = abs(cr * v_n_scalar)

    if v_n_post_magnitude < zeno_cutoff:
        # The particle no longer has enough energy to sustain further bouncing.
        # Return a zero velocity and signal capture to the simulation loop.
        return np.zeros(3), True

    return v_post, False
