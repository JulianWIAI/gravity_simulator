# SBS/events.py
"""
Event functions for scipy.integrate.solve_ivp.

solve_ivp supports *event detection*: the integrator will locate the exact
time at which a user-supplied function crosses zero (a root-finding step is
inserted using a dense interpolant).

Relevant attributes that must be set on an event function:
    terminal  : bool  — if True, stop integration when the event fires
    direction : int   — sign of the crossing to monitor
                         +1  → function must be increasing  (zero-crossing upward)
                         -1  → function must be decreasing  (zero-crossing downward)
                          0  → detect both directions

This module provides:
    surface_impact_event  — fires when the particle reaches the planet radius R
"""

from __future__ import annotations

import numpy as np

from SBS.constants import R as PLANET_RADIUS


def surface_impact_event(t: float, y: np.ndarray, R: float = PLANET_RADIUS) -> float:
    """
    Event function that evaluates to zero when the particle touches the surface.

    The function returns:
        g(t, y) = |r(t)| - R

    which is positive in free-flight (r > R) and zero at the moment of contact.
    Because the particle is falling inward, the function is *decreasing* toward
    zero, so we set direction = -1 to avoid spurious triggers on the way up
    after a bounce (during which g is increasing from near-zero back to
    positive values).

    Parameters
    ----------
    t : float
        Current integration time  [s]  (unused; required by solve_ivp API).
    y : np.ndarray, shape (6,)
        State vector [x, y, z, vx, vy, vz].
    R : float
        Planetary surface radius  [m].  Defaults to the constant in constants.py.

    Returns
    -------
    float
        Signed altitude above the surface:  r - R  [m].
        Positive → particle is airborne.
        Zero     → particle is at the surface.
        Negative → particle has passed through (integrator prevents this).
    """
    # Extract the position sub-vector and compute the radial distance.
    r_vec = y[:3]
    r     = np.linalg.norm(r_vec)

    # Return the signed distance above the surface.
    return r - R


# ── solve_ivp event attributes ────────────────────────────────────────────────
# terminal=True:  halt integration as soon as the event is detected.
# direction=-1:   only trigger on downward zero-crossings (particle falling in).
surface_impact_event.terminal  = True
surface_impact_event.direction = -1
