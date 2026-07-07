# SBS/initializer.py
"""
Randomised test-particle initialiser for batch simulations.

Physical design constraints
---------------------------
For every particle we need a trajectory that *guarantees surface impact*
within a finite simulation window.  The condition is that the orbital
periapsis r_peri must lie inside the planet (r_peri < R).

For a two-body Keplerian orbit starting at r₀ with purely tangential speed v:
    r_peri = r₀ · f² / (2 − f²),    where f = v / v_circ(r₀)

Setting r_peri = R and solving gives f_max ≈ sqrt(2R / (R + r₀)) for a
tangential orbit (worst case for impact).  For r₀ = R + 1000 km the maximum
sub-impact tangential fraction is ~0.996.

In practice the velocity direction is random (isotropic), so there is always
a non-zero radial component; the actual f_max needed is even higher.  We
conservatively cap the speed at SPEED_FRACTION_MAX * v_circ = 0.90 * v_circ
so that the periapsis of the worst-case (fully tangential) orbit is at most
~0.94 R — safely underground — for all three preset planets.

Initialisation recipe
---------------------
1. Draw a random altitude h ∈ [ALT_MIN, ALT_MAX] uniformly.
2. Place the particle at radius r₀ = R + h in a uniformly random direction
   on the unit sphere (Marsaglia method: draw cos θ uniformly on [−1,1]).
3. Compute the circular orbital speed at r₀.
4. Draw a speed fraction f ∈ [SPEED_FRACTION_MIN, SPEED_FRACTION_MAX] uniformly.
5. Draw an *independent* isotropic velocity direction.
6. Set velocity = f · v_circ · v_hat.

The velocity direction is drawn independently from the position direction so
there is no systematic alignment (e.g. no forced tangential launch).
"""

from __future__ import annotations

import numpy as np

from SBS.constants import G
from SBS.particle  import ParticleState
from SBS.planets   import Planet


# ─── Default initialisation ranges ───────────────────────────────────────────

# Altitude band above the surface in which particles are spawned.
ALT_MIN_KM = 500.0    # lower bound on initial altitude  [km]
ALT_MAX_KM = 1_000.0  # upper bound on initial altitude  [km]

# Speed as a fraction of the local circular orbital speed.
# Capped at 0.90 to guarantee sub-orbital (surface-crossing) trajectories
# even for the worst-case (fully tangential) velocity direction.
SPEED_FRACTION_MIN = 0.10   # minimum speed fraction  (dimensionless)
SPEED_FRACTION_MAX = 0.90   # maximum speed fraction  (dimensionless)


# ─── Helper: isotropic unit vector ───────────────────────────────────────────

def _random_unit_vector(rng: np.random.Generator) -> np.ndarray:
    """
    Draw a uniformly distributed point on the unit 2-sphere.

    Uses the Marsaglia (1972) method:
        cos θ ~ Uniform(−1, 1)  →  uniform measure on S²
        φ     ~ Uniform(0, 2π)

    Parameters
    ----------
    rng : np.random.Generator

    Returns
    -------
    np.ndarray, shape (3,) — unit vector (||v|| = 1 exactly after normalisation)
    """
    phi   = rng.uniform(0.0, 2.0 * np.pi)    # azimuthal angle
    cos_t = rng.uniform(-1.0, 1.0)            # cosine of polar angle
    sin_t = np.sqrt(max(0.0, 1.0 - cos_t**2))  # guard against fp rounding

    return np.array([
        sin_t * np.cos(phi),   # x
        sin_t * np.sin(phi),   # y
        cos_t,                 # z
    ])


# ─── Initialiser class ────────────────────────────────────────────────────────

class ParticleInitializer:
    """
    Generates randomised initial ParticleState objects for a given planet.

    Parameters
    ----------
    alt_min_km         : float — minimum spawn altitude above the surface  [km]
    alt_max_km         : float — maximum spawn altitude above the surface  [km]
    speed_fraction_min : float — minimum speed as a fraction of v_circ at r₀
    speed_fraction_max : float — maximum speed as a fraction of v_circ at r₀
    """

    def __init__(
        self,
        alt_min_km:         float = ALT_MIN_KM,
        alt_max_km:         float = ALT_MAX_KM,
        speed_fraction_min: float = SPEED_FRACTION_MIN,
        speed_fraction_max: float = SPEED_FRACTION_MAX,
    ):
        # Convert altitude limits to metres for internal use.
        self._alt_min_m = alt_min_km * 1_000.0   # [m]
        self._alt_max_m = alt_max_km * 1_000.0   # [m]

        # Speed-fraction bounds (validated at construction time).
        if not (0.0 < speed_fraction_min < speed_fraction_max <= 1.0):
            raise ValueError(
                f"Speed fractions must satisfy "
                f"0 < {speed_fraction_min} < {speed_fraction_max} ≤ 1"
            )
        self._sf_min = speed_fraction_min
        self._sf_max = speed_fraction_max

    def generate(self, planet: Planet, rng: np.random.Generator) -> ParticleState:
        """
        Build one random initial state for a particle around the given planet.

        Parameters
        ----------
        planet : Planet          — target planet (provides M and R)
        rng    : np.random.Generator — caller-owned RNG (for reproducibility)

        Returns
        -------
        ParticleState  — position at r₀, isotropic velocity at f·v_circ(r₀),
                         clock set to t = 0.
        """

        # ── Step 1: Random altitude ───────────────────────────────────────
        altitude = rng.uniform(self._alt_min_m, self._alt_max_m)  # [m]
        r0 = planet.radius + altitude                              # [m]

        # ── Step 2: Random position direction (isotropic on sphere) ──────
        pos_hat  = _random_unit_vector(rng)
        position = r0 * pos_hat    # 3-D position vector  [m]

        # ── Step 3: Circular orbital speed at r₀ ─────────────────────────
        # v_circ = sqrt(G M / r₀).  This sets the natural velocity scale at
        # the spawn radius for this particular planet.
        v_circ = np.sqrt(G * planet.mass / r0)   # [m/s]

        # ── Step 4: Random speed fraction ────────────────────────────────
        speed_fraction = rng.uniform(self._sf_min, self._sf_max)
        speed          = speed_fraction * v_circ  # [m/s]

        # ── Step 5: Random velocity direction (independent isotropic) ────
        vel_hat  = _random_unit_vector(rng)
        velocity = speed * vel_hat   # 3-D velocity vector  [m/s]

        return ParticleState(position=position, velocity=velocity, time=0.0)
