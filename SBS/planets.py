# SBS/planets.py
"""
Planetary body definitions for the batch gravitational mechanics simulator.

Each Planet is an immutable dataclass carrying the two parameters that fully
characterise the central body's gravitational field: its total mass M and its
mean surface radius R.  All other physics (G, KK parameters, bounce model) are
independent of the planet and live in constants.py / the simulator classes.

Preset bodies
-------------
EARTH   — terrestrial reference planet
MARS    — lower-gravity rocky body (~38% of g_Earth at the surface)
JUPITER — gas-giant high-gravity extreme (~2.53 × g_Earth at the surface)

These span roughly three orders of magnitude in surface gravity, giving the
batch run a wide dynamic range so that the hidden KK signature can be probed
across very different gravitational regimes.

All values taken from the IAU 2015 nominal planetary radii and the NASA
planetary fact-sheet masses (SI units throughout).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)   # frozen → instances are hashable and immutable
class Planet:
    """
    Immutable descriptor for a spherically symmetric central body.

    Attributes
    ----------
    name   : str   — human-readable identifier used in progress output
    mass   : float — total mass  [kg]
    radius : float — mean surface radius  [m]
    """
    name:   str    # display label
    mass:   float  # M  [kg]
    radius: float  # R  [m]

    def __str__(self) -> str:
        return (
            f"Planet({self.name}: "
            f"M = {self.mass:.4e} kg, "
            f"R = {self.radius:.4e} m)"
        )


# ─── Preset planetary bodies ─────────────────────────────────────────────────

# Earth — IAU 2015 nominal values
EARTH = Planet(
    name   = "Earth",
    mass   = 5.9722e24,   # [kg]
    radius = 6.3710e6,    # [m]  volumetric mean radius
)

# Mars — NASA planetary fact sheet
MARS = Planet(
    name   = "Mars",
    mass   = 6.4171e23,   # [kg]
    radius = 3.3895e6,    # [m]  volumetric mean radius
)

# Jupiter — IAU 2015 nominal values (volumetric mean, not equatorial)
JUPITER = Planet(
    name   = "Jupiter",
    mass   = 1.8982e27,   # [kg]
    radius = 6.9911e7,    # [m]  volumetric mean radius
)

# Ordered list used by the batch runner: 100 particles per entry.
ALL_PLANETS: List[Planet] = [EARTH, MARS, JUPITER]
