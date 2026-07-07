# SBS/force.py
"""
Modified gravitational acceleration implementing Kaluza-Klein
extra-dimensional corrections via a Yukawa-type massive-graviton exchange.

Physical model
--------------
Standard Newtonian gravity is recovered for r >> λ.  For r ≲ λ an
additional Yukawa potential arises from the exchange of a tower of
Kaluza-Klein graviton modes with exponentially increasing masses.
The leading-order correction to the force is:

    F(r) = -(G M m / r²) [ 1 + α exp(-r/λ) (1 + r/λ) ]  r̂

where
    α  — dimensionless coupling (ratio of KK-correction to Newtonian strength)
    λ  — Yukawa length scale  [m]  (KK compactification radius)

Dividing by the test-particle mass m (which cancels):

    a(r) = -(G M / r²) [ 1 + α exp(-r/λ) (1 + r/λ) ]  r̂
         = -(G M / r³) [ 1 + α exp(-r/λ) (1 + r/λ) ]  r⃗

The second form (dividing by r once more and multiplying the vector r⃗)
is numerically convenient because we avoid computing r̂ separately.

References
----------
Arkani-Hamed, Dimopoulos & Dvali (1998); Antoniadis et al. (1998).

Object mass integration
-----------------------
The equations of motion use the *acceleration*  a = F / m, so the test-
particle mass m cancels in pure gravitational dynamics (equivalence principle).
For diagnostics — force-magnitude reporting, kinetic-energy budgets, and
proper SI-unit bookkeeping — the *full force vector*  F(r) = m × a(r)  is
sometimes needed.  full_gravitational_force() provides this without
duplicating the KK correction logic.
"""

from __future__ import annotations

import numpy as np

# Import module-level defaults so call sites can omit keyword args.
from SBS.constants import G, M, ALPHA, LAMBDA


# ── Correction factor ─────────────────────────────────────────────────────────

def kk_correction_factor(r: float, alpha: float, lam: float) -> float:
    """
    Dimensionless multiplicative Kaluza-Klein correction to Newton's law:

        f_KK(r) = 1 + α exp(-r/λ) (1 + r/λ)

    For α > 0 this factor is always ≥ 1, meaning the KK exchange
    *strengthens* gravity at short range.

    Parameters
    ----------
    r     : float  — radial distance from the planet centre  [m]
    alpha : float  — dimensionless KK coupling strength
    lam   : float  — KK characteristic length scale  [m]

    Returns
    -------
    float  — correction factor (dimensionless, ≥ 1 for α ≥ 0)
    """
    # Dimensionless radial coordinate in units of the KK scale λ.
    xi = r / lam

    # Yukawa-type suppression: decays exponentially beyond r ~ λ.
    # The (1 + xi) prefactor comes from the gradient of the Yukawa potential
    # and ensures the force correction, not the potential, has this shape.
    return 1.0 + alpha * np.exp(-xi) * (1.0 + xi)


# ── Acceleration vector ───────────────────────────────────────────────────────

def gravitational_acceleration(
    r_vec: np.ndarray,
    G:     float = G,
    M:     float = M,
    alpha: float = ALPHA,
    lam:   float = LAMBDA,
) -> np.ndarray:
    """
    Compute the 3-D gravitational acceleration at position r_vec including
    the Kaluza-Klein massive-graviton correction.

    Parameters
    ----------
    r_vec : np.ndarray, shape (3,)
        Position vector relative to the planet centre  [m].
    G     : float  — gravitational constant  [N m² kg⁻²]
    M     : float  — central-body mass  [kg]
    alpha : float  — KK dimensionless coupling
    lam   : float  — KK length scale  [m]

    Returns
    -------
    np.ndarray, shape (3,)  — acceleration vector  [m/s²]
                               (directed toward the planet centre)
    """
    # Scalar radial distance.
    r = np.linalg.norm(r_vec)

    # Guard: return zero acceleration at the singular origin.
    # This edge-case should never arise during normal flight, but protects
    # the integrator from a NaN cascade if it ever lands exactly at r = 0.
    if r == 0.0:
        return np.zeros(3)

    # ── Kaluza-Klein corrected acceleration magnitude ──────────────────────
    # Newtonian part: a_N = G M / r²
    a_newton = G * M / (r * r)

    # Dimensionless KK correction factor evaluated at the current radius.
    correction = kk_correction_factor(r, alpha, lam)

    # Combined magnitude (still positive; direction applied below).
    a_magnitude = a_newton * correction

    # ── Direction ─────────────────────────────────────────────────────────
    # The acceleration points from the particle back toward the planet
    # centre, i.e. opposite to the outward radial unit vector r̂ = r_vec/r.
    r_hat = r_vec / r

    # Return the signed acceleration vector.
    return -a_magnitude * r_hat


# ── Full force vector (mass-inclusive) ───────────────────────────────────────

def full_gravitational_force(
    r_vec: np.ndarray,
    m:     float,
    G:     float = G,
    M:     float = M,
    alpha: float = ALPHA,
    lam:   float = LAMBDA,
) -> np.ndarray:
    """
    Compute the full 3-D gravitational force vector  F(r) = m × a(r)  [N].

    This is the *force on the test particle* (not the acceleration); it
    restores the particle mass m that is divided out in
    gravitational_acceleration() to give Newton's second law directly.

    Use cases
    ---------
    • Reporting the physical force magnitude for diagnostics.
    • Tracking the kinetic-energy budget  K = ½ m |v|²  when m ≠ 1 kg.
    • Dimensional-analysis checks: a force in Newtons is more physically
      meaningful than a specific acceleration in m s⁻² when comparing
      bodies with different masses.

    Parameters
    ----------
    r_vec : np.ndarray, shape (3,)
        Position vector relative to the planet centre  [m].
    m     : float
        Test-particle mass  [kg].  If m = 1.0 kg the result equals
        gravitational_acceleration(r_vec, …) numerically.
    G     : float  — gravitational constant  [N m² kg⁻²].
    M     : float  — central-body mass  [kg].
    alpha : float  — KK dimensionless coupling.
    lam   : float  — KK length scale  [m].

    Returns
    -------
    np.ndarray, shape (3,)
        Force vector  F = m × a  [N].  Directed toward the planet centre.

    Notes
    -----
    The KK correction is purely geometric (depends only on r and the KK
    scale λ), so multiplying by m does not affect the correction factor.
    The trajectory is identical for all m > 0 (equivalence principle).
    """
    # Delegate all KK-correction logic to gravitational_acceleration;
    # multiply the resulting acceleration by the particle mass to get force.
    acceleration = gravitational_acceleration(r_vec, G=G, M=M, alpha=alpha, lam=lam)
    return m * acceleration
