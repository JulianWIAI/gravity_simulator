# SBS/constants.py
"""
Physical and phenomenological constants for the Kaluza-Klein
gravitational mechanics simulator.  All values are in SI units.

Tunable phenomenological parameters (alpha, LAMBDA, CR) are intentionally
kept as plain module-level names so they can be overridden at the call site
without subclassing.
"""

# ─── Universal Physical Constant ────────────────────────────────────────────
G = 6.674_30e-11        # Gravitational constant   [N m² kg⁻²]  (NIST 2018)

# ─── Central Body Parameters  (Earth-like defaults) ─────────────────────────
M = 5.972_2e24          # Mass of central body     [kg]
R = 6.371_0e6           # Mean radius of planet    [m]

# ─── Test-particle Mass ──────────────────────────────────────────────────────
# In the equations of motion F/m cancels the particle mass completely,
# so this value does not affect the trajectory; it is kept here for
# completeness and for any future energy / momentum diagnostics.
m = 1.0                 # Test-particle mass       [kg]

# ─── Kaluza-Klein / Massive-Graviton Correction Parameters ──────────────────
# The modified force reads:
#   F(r) = -(G M m / r²) [1 + α exp(-r/λ)(1 + r/λ)] r̂
#
# α  –  dimensionless coupling: fractional strength of the KK correction
#        relative to the Newtonian term at r → 0.
# λ  –  Yukawa length scale: sets the distance at which the extra-dimensional
#        correction falls off exponentially (interpreted as the
#        compactification radius of the KK tower in string units).
ALPHA  = 0.1            # Dimensionless KK coupling          (phenomenological)
LAMBDA = 1.0e6          # KK correction length scale  [m]  (~1000 km)

# ─── Inelastic-Bounce / Scattering Parameters ───────────────────────────────
# CR = 0  →  perfectly inelastic (particle sticks to surface)
# CR = 1  →  perfectly elastic   (no energy loss on normal component)
CR = 0.7                # Coefficient of restitution         (dimensionless)

# ─── Zeno-Trap Cutoff ────────────────────────────────────────────────────────
# If the post-bounce normal-velocity magnitude |C_R v_n| falls below this
# threshold the particle is considered "captured" and the loop is terminated.
# Prevents the simulator spending forever on energetically negligible bounces.
ZENO_CUTOFF = 1.5       # Minimum post-bounce normal speed   [m/s]

# ─── Numerical Integration Parameters ───────────────────────────────────────
T_MAX       = 2.0e5     # Maximum integration time per segment [s]  (~55 hours)
MAX_BOUNCES = 1_000     # Absolute ceiling on bounce iterations (safety valve)
