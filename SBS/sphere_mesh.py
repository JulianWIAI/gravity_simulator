# SBS/sphere_mesh.py
"""
Generates Plotly 3-D trace objects for rendering a planetary body.

Two complementary trace types are provided:

  surface_trace()   — A smooth go.Surface representing the planet as a solid
                      translucent sphere.  The z-coordinate is used as the
                      colorscale input, which simulates a simple directional
                      shading effect (bright "north pole", darker equator/south).

  wireframe_trace() — A single go.Scatter3d that draws n_lat latitude circles
                      plus n_lon meridian lines as thin lines, all packed into
                      one trace via None separators (no edge connections).
                      One trace instead of n_lat+n_lon separate traces keeps
                      the Plotly legend and the browser render tree clean.

Coordinate convention
---------------------
All inputs use the *normalised* coordinate system adopted by the visualiser:
each planet's physical coordinates are divided by its own radius R before
being passed here, so the sphere always has radius = 1 regardless of the
actual planet size.  An (x₀, y₀, z₀) offset places the unit sphere at the
chosen location in the shared 3-D scene.
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go


class SphereMesh:
    """
    Factory for Plotly 3-D traces that represent a spherical planetary body.

    All methods are static — SphereMesh is a namespace, not a stateful object.
    Instantiation is not needed; call the methods directly on the class.
    """

    # ── Surface trace ─────────────────────────────────────────────────────

    @staticmethod
    def surface_trace(
        center:     tuple = (0.0, 0.0, 0.0),
        radius:     float = 1.0,
        n:          int   = 60,
        colorscale: list  | str = "Blues",
        opacity:    float = 0.75,
        name:       str   = "Planet",
        showlegend: bool  = True,
    ) -> go.Surface:
        """
        Build a smooth go.Surface trace for the spherical planet.

        The sphere is parameterised by:
            θ ∈ [0, π]   (polar / colatitude angle)
            φ ∈ [0, 2π]  (azimuthal angle)

            x = cx + r · sin θ · cos φ
            y = cy + r · sin θ · sin φ
            z = cz + r · cos θ

        The go.Surface colorscale is driven by the z-coordinate normalised to
        [−1, +1], creating a subtle pole-to-pole gradient that simulates
        diffuse light from above.

        Parameters
        ----------
        center     : (cx, cy, cz) — centre in normalised scene coordinates
        radius     : float        — sphere radius in normalised coordinates (usually 1.0)
        n          : int          — resolution of the θ×φ mesh grid
        colorscale : str or list  — Plotly colorscale name or custom [[frac, '#hex'], …]
        opacity    : float        — surface opacity [0, 1]
        name       : str          — trace label shown in the legend
        showlegend : bool         — whether to show this trace in the legend

        Returns
        -------
        go.Surface
        """
        # Build the θ–φ parameter grid.
        theta = np.linspace(0.0, np.pi,       n)   # polar angle
        phi   = np.linspace(0.0, 2.0 * np.pi, n)   # azimuthal angle
        theta_grid, phi_grid = np.meshgrid(theta, phi)

        cx, cy, cz = center

        # Cartesian coordinates of each mesh vertex.
        x = cx + radius * np.sin(theta_grid) * np.cos(phi_grid)
        y = cy + radius * np.sin(theta_grid) * np.sin(phi_grid)
        z = cz + radius * np.cos(theta_grid)

        # Use z (normalised to [−1, +1]) as the colouring scalar so the
        # "north pole" is bright and the "south pole" is dark — a minimal
        # but effective lighting approximation.
        surface_color = (z - z.min()) / (z.max() - z.min() + 1e-12)

        return go.Surface(
            x           = x,
            y           = y,
            z           = z,
            surfacecolor= surface_color,
            colorscale  = colorscale,
            opacity     = opacity,
            showscale   = False,          # hide the separate colorbar
            name        = name,
            showlegend  = showlegend,
            hoverinfo   = "name",         # only show the planet name on hover
        )

    # ── Wireframe trace ───────────────────────────────────────────────────

    @staticmethod
    def wireframe_trace(
        center:     tuple = (0.0, 0.0, 0.0),
        radius:     float = 1.0,
        n_lat:      int   = 14,
        n_lon:      int   = 18,
        n_pts:      int   = 80,
        color:      str   = "rgba(255,255,255,0.20)",
        line_width: float = 0.8,
        name:       str   = "",
    ) -> go.Scatter3d:
        """
        Build a single go.Scatter3d trace that draws a sphere wireframe.

        All n_lat latitude circles and n_lon meridian arcs are concatenated
        into one trace using None coordinate breaks (Plotly's standard
        technique for discontinuous lines in a single trace).  This keeps
        the total trace count in the figure low.

        Parameters
        ----------
        center     : (cx, cy, cz) — centre in normalised scene coordinates
        radius     : float        — sphere radius
        n_lat      : int          — number of latitude parallels
        n_lon      : int          — number of meridian arcs
        n_pts      : int          — number of points per circle / arc
        color      : str          — Plotly colour string (rgba or hex)
        line_width : float        — line width in pixels
        name       : str          — trace label (empty → legend entry suppressed)

        Returns
        -------
        go.Scatter3d
        """
        cx, cy, cz = center
        x_all: list = []
        y_all: list = []
        z_all: list = []

        phi_dense   = np.linspace(0.0, 2.0 * np.pi, n_pts)   # for latitude circles
        theta_dense = np.linspace(0.0, np.pi,        n_pts)   # for meridian arcs

        # ── Latitude circles (parallels) ──────────────────────────────────
        # Skip the poles (i=0 and i=n_lat) which would just be points.
        for i in range(1, n_lat):
            theta = np.pi * i / n_lat                          # polar angle

            x_all.extend((cx + radius * np.sin(theta) * np.cos(phi_dense)).tolist())
            y_all.extend((cy + radius * np.sin(theta) * np.sin(phi_dense)).tolist())
            z_all.extend((cz + radius * np.cos(theta) * np.ones(n_pts)).tolist())
            # None break: Plotly skips drawing a line to the next segment.
            x_all.append(None); y_all.append(None); z_all.append(None)

        # ── Meridian arcs (longitudes) ────────────────────────────────────
        for j in range(n_lon):
            phi = 2.0 * np.pi * j / n_lon                     # azimuthal angle

            x_all.extend((cx + radius * np.sin(theta_dense) * np.cos(phi)).tolist())
            y_all.extend((cy + radius * np.sin(theta_dense) * np.sin(phi)).tolist())
            z_all.extend((cz + radius * np.cos(theta_dense)).tolist())
            x_all.append(None); y_all.append(None); z_all.append(None)

        return go.Scatter3d(
            x          = x_all,
            y          = y_all,
            z          = z_all,
            mode       = "lines",
            line       = dict(color=color, width=line_width),
            showlegend = bool(name),  # suppress legend entry if name is empty
            name       = name,
            hoverinfo  = "skip",
        )
