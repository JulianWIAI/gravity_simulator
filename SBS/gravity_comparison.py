# SBS/gravity_comparison.py
"""
Side-by-side HTML/JS animation comparing the two theoretical descriptions
of gravity: General Relativity (left panel) and Quantum Field Theory (right).

Public API
----------
    gravity_comparison_html() -> str
        Returns a self-contained HTML string ready for st.components.v1.html().

Pedagogical rationale
---------------------
Gravity is the only fundamental force without a confirmed quantum description.
Two frameworks exist side by side:

  General Relativity (1916, Einstein) — confirmed
  -----------------------------------------------
  Mass-energy curves the geometry of spacetime.  Objects do NOT experience
  a "force" at all — they follow geodesics, the straightest possible paths
  through curved spacetime.  The "rails" metaphor is exact here:
  geodesics really are the rails that every object must follow, regardless
  of its mass, charge, or composition (equivalence principle).

  Quantum Field Theory (proposed, unconfirmed)
  --------------------------------------------
  Gravity is mediated by a spin-2 virtual exchange particle called the
  graviton, analogous to the photon for electromagnetism.  Two masses
  continuously exchange virtual gravitons; the momentum carried by these
  particles produces the attractive force.  Virtual means the graviton
  is never directly observed — it lives only inside the Feynman diagram.
  The KK correction in this simulator IS a QFT prediction: the extra
  dimension generates a tower of massive KK graviton modes whose
  exchange produces the Yukawa correction term α·exp(−r/λ).

  Why both matter for this project
  ---------------------------------
  The Kaluza-Klein framework is an attempt to UNIFY these two pictures.
  Showing them side by side makes the open problem visible: we know GR
  works, we hypothesize gravitons exist, and KK theory tries to marry
  the two via a compactified extra spatial dimension.

Animation layout (750 × 500 canvas)
-------------------------------------
  LEFT  (0–375 px)  — General Relativity
    • Distorted cyan grid: spacetime curvature around Earth
    • Grid lines bend toward Earth (geodesics converge)
    • Objects drift radially toward Earth following the curved grid
    • Label: "← Geodesics (Rails)"
    • Badge: "✓ Confirmed 1916"

  RIGHT (375–750 px) — Quantum Field Theory
    • Dark background, no grid (spacetime is flat in QFT)
    • Bright orange gravitons travel FROM objects TOWARD Earth  (attraction)
    • Dim orange gravitons travel FROM Earth TOWARD objects    (fluctuation)
    • Particles randomly flicker on/off (virtual = probabilistic)
    • Label: "● toward Earth  (attractive)"
    • Badge: "? Not yet observed"

  CENTRE divider — "SAME FORCE · TWO DESCRIPTIONS"
"""

from __future__ import annotations


def gravity_comparison_html() -> str:
    """
    Return a self-contained HTML/JS string for the GR vs QFT comparison.

    Usage::

        import streamlit.components.v1 as components
        components.html(gravity_comparison_html(), height=640, scrolling=False)

    Returns
    -------
    str — full HTML document with inline CSS + requestAnimationFrame loop.
    """
    return r"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<style>
  *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: #0d1117;
    display: flex;
    flex-direction: column;
    align-items: center;
    padding: 14px 10px 18px;
    font-family: 'Courier New', Courier, monospace;
  }
  canvas {
    border-radius: 10px;
    border: 1px solid #21262d;
    display: block;
  }
  .caption {
    color: #8b949e;
    font-size: 11px;
    max-width: 730px;
    text-align: center;
    margin-top: 14px;
    line-height: 1.70;
  }
  .caption .gr  { color: #58a6ff; font-weight: bold; }
  .caption .qft { color: #ffa657; font-weight: bold; }
  .caption .kk  { color: #3fb950; font-weight: bold; }
  .caption .note { color: #6e7681; font-style: italic; }
</style>
</head>
<body>

<canvas id="c" width="750" height="500"></canvas>

<p class="caption">
  <span class="gr">Left — General Relativity:</span>
  mass warps spacetime geometry; objects follow geodesics (Rails) — no
  force exists, only curved paths.  Fully confirmed since 1916.<br>
  <span class="qft">Right — Quantum Field Theory:</span>
  mass continuously exchanges virtual gravitons; the net momentum transfer
  produces attraction.  The <span class="kk">Kaluza-Klein correction (α)</span>
  in this simulator is a direct QFT prediction — the extra compactified
  dimension generates a tower of massive graviton modes whose exchange adds
  the Yukawa term to Newton's law.<br>
  <span class="note">
    Both panels show identical objects under identical gravity.
    The difference is purely mathematical language — geometry vs particles.
    Unifying them is one of the great open problems in physics.
  </span>
</p>

<script>
// ─────────────────────────────────────────────────────────────────────────
//  Canvas setup
// ─────────────────────────────────────────────────────────────────────────
const canvas = document.getElementById('c');
const ctx    = canvas.getContext('2d');
const W = canvas.width;   // 750
const H = canvas.height;  // 500
const MID = W / 2;        // 375 — panel boundary

// ─────────────────────────────────────────────────────────────────────────
//  Scene geometry
// ─────────────────────────────────────────────────────────────────────────

// Earth in each panel — y=432 gives label at 432+36+13=481, within H=500.
const GR_E  = { x: 187, y: 432, r: 36 };
const QFT_E = { x: 563, y: 432, r: 36 };

// Three objects per panel — same emoji for direct visual comparison.
// GR item bx values are snapped to exact multiples of GRID_STEP (24 px) so
// each object sits precisely on a drawn grid line and can follow it exactly.
//   72  = 3 × 24   (left of Earth)
//  168  = 7 × 24   (just left of Earth centre at x=187)
//  312  = 13 × 24  (right of Earth)
const GRID_STEP = 24;

const GR_ITEMS = [
  { emoji: '🧍', label: 'You',   bx:  72, by: 108, phase: 0.00 },
  { emoji: '🪨', label: 'Stone', bx: 168, by:  90, phase: 1.30 },
  { emoji: '🦅', label: 'Bird',  bx: 312, by: 112, phase: 2.60 },
];
// QFT items mirror GR positions (375 + GR bx) for visual symmetry.
const QFT_ITEMS = [
  { emoji: '🧍', label: 'You',   bx: 447, by: 108, phase: 0.50 },
  { emoji: '🪨', label: 'Stone', bx: 543, by:  90, phase: 1.80 },
  { emoji: '🦅', label: 'Bird',  bx: 687, by: 112, phase: 3.10 },
];

// ─────────────────────────────────────────────────────────────────────────
//  Drift state
// ─────────────────────────────────────────────────────────────────────────
// GR objects follow their warped grid line exactly.  We track an unwarped
// y-parameter (yParam) and pass it through warp() each frame to get the
// true on-screen position — this guarantees pixel-perfect rail alignment.
const grState = GR_ITEMS.map(item => ({
  x0:     item.bx,   // grid line x (already a GRID_STEP multiple)
  yParam: item.by,   // unwarped y coordinate along the grid line
}));

const qftDrift = [0, 0, 0];
const DRIFT_SPD = 0.10;  // pixels per frame

// ─────────────────────────────────────────────────────────────────────────
//  GR spacetime grid — warp function
// ─────────────────────────────────────────────────────────────────────────
// Displaces a grid point (px, py) toward the Earth centre (ex, ey).
// Strength falls off as 1/d² with a hard cap to avoid singularity.
function warp(px, py, ex, ey, er) {
  const dx = px - ex;
  const dy = py - ey;
  const d  = Math.max(Math.sqrt(dx * dx + dy * dy), er + 5);
  const s  = Math.min(2100 / (d * d), 0.67);
  return { x: px - dx * s, y: py - dy * s };
}

// ─────────────────────────────────────────────────────────────────────────
//  QFT graviton particles
// ─────────────────────────────────────────────────────────────────────────
const N_TOWARD = 9;   // particles travelling toward Earth per rail (attraction)
const N_AWAY   = 4;   // particles travelling away from Earth per rail (fluctuation)
const G_SPD    = 0.0040;

// Initialise rail state for all three QFT items.
const qftRails = QFT_ITEMS.map(() => ({
  // "Toward" particles: bright orange, travel object → Earth surface.
  toward: Array.from({ length: N_TOWARD }, (_, k) => ({
    p:       k / N_TOWARD,                     // progress along rail [0,1]
    spd:     G_SPD * (0.78 + Math.random() * 0.44),
    alive:   true,
    flicker: Math.floor(Math.random() * 80),   // frames until next alive toggle
  })),
  // "Away" particles: dim, travel Earth surface → object (quantum fluctuation).
  away: Array.from({ length: N_AWAY }, (_, k) => ({
    p:       k / N_AWAY,
    spd:     G_SPD * (0.65 + Math.random() * 0.50),
    alive:   Math.random() > 0.30,             // start ~70% alive
    flicker: Math.floor(Math.random() * 50),
  })),
}));

// ─────────────────────────────────────────────────────────────────────────
//  Static starfield
// ─────────────────────────────────────────────────────────────────────────
const STARS = Array.from({ length: 130 }, () => ({
  x: Math.random() * W,
  y: Math.random() * (H - 90),
  r: Math.random() * 1.2 + 0.2,
  a: Math.random() * 0.50 + 0.12,
}));

let t = 0;  // global frame counter

// ─────────────────────────────────────────────────────────────────────────
//  Draw: background + starfield
// ─────────────────────────────────────────────────────────────────────────
function drawBackground() {
  // Base fill.
  ctx.fillStyle = '#0d1117';
  ctx.fillRect(0, 0, W, H);

  // Very subtle panel tints so the two frameworks feel visually distinct.
  ctx.fillStyle = 'rgba(30, 80, 140, 0.055)';
  ctx.fillRect(0, 0, MID, H);
  ctx.fillStyle = 'rgba(150, 65, 10, 0.045)';
  ctx.fillRect(MID, 0, MID, H);

  // Stars.
  STARS.forEach(s => {
    ctx.beginPath();
    ctx.arc(s.x, s.y, s.r, 0, Math.PI * 2);
    ctx.fillStyle = `rgba(200,220,255,${s.a})`;
    ctx.fill();
  });
}

// ─────────────────────────────────────────────────────────────────────────
//  Draw: panel headers, divider, badges
// ─────────────────────────────────────────────────────────────────────────
function drawHeaders() {
  // ── Centre divider ───────────────────────────────────────────────────
  const dg = ctx.createLinearGradient(MID, 0, MID, H);
  dg.addColorStop(0,   'rgba(48,54,61,0)');
  dg.addColorStop(0.2, 'rgba(48,54,61,0.85)');
  dg.addColorStop(0.8, 'rgba(48,54,61,0.85)');
  dg.addColorStop(1,   'rgba(48,54,61,0)');
  ctx.strokeStyle = dg;
  ctx.lineWidth   = 1.5;
  ctx.beginPath();
  ctx.moveTo(MID, 0);
  ctx.lineTo(MID, H);
  ctx.stroke();

  // "SAME FORCE / TWO DESCRIPTIONS" at the midpoint of the divider.
  ctx.textAlign  = 'center';
  ctx.font       = 'bold 9px Courier New';
  ctx.fillStyle  = '#6e7681';
  ctx.fillText('SAME FORCE', MID, H / 2 - 9);
  ctx.font       = '8px Courier New';
  ctx.fillText('two descriptions', MID, H / 2 + 3);

  // ── Panel titles ─────────────────────────────────────────────────────
  ctx.font      = 'bold 12px Courier New';
  ctx.fillStyle = '#58a6ff';
  ctx.fillText('GENERAL RELATIVITY', MID / 2, 22);

  ctx.fillStyle = '#ffa657';
  ctx.fillText('QUANTUM FIELD THEORY', MID + MID / 2, 22);

  // ── Subtitles ────────────────────────────────────────────────────────
  ctx.font      = '9px Courier New';
  ctx.fillStyle = '#8b949e';
  ctx.fillText('Mass warps spacetime · objects follow geodesics', MID / 2, 36);
  ctx.fillText('Mass exchanges virtual gravitons · force via momentum', MID + MID / 2, 36);

  // ── Confirmation badges ──────────────────────────────────────────────
  ctx.font       = 'bold 9px Courier New';
  ctx.textAlign  = 'right';
  ctx.fillStyle  = '#3fb950';
  ctx.fillText('✓ Confirmed 1916', MID - 10, 22);

  ctx.textAlign  = 'left';
  ctx.fillStyle  = '#f78166';
  ctx.fillText('? Not yet observed', MID + 10, 22);
}

// ─────────────────────────────────────────────────────────────────────────
//  Draw: GR spacetime grid (left panel only)
// ─────────────────────────────────────────────────────────────────────────
function drawGRGrid() {
  ctx.save();

  // Clip strictly to the left panel so warped lines never bleed into the right.
  ctx.beginPath();
  ctx.rect(0, 44, MID - 4, H);
  ctx.clip();

  const STEP = GRID_STEP; // must match the global GRID_STEP so objects snap to lines

  // ── Horizontal grid lines ────────────────────────────────────────────
  for (let y0 = STEP + 44; y0 < H; y0 += STEP) {
    const pts = [];
    for (let x = 0; x <= MID - 4; x += 4) {
      pts.push(warp(x, y0, GR_E.x, GR_E.y, GR_E.r));
    }
    // Brighten lines that pass close to Earth.
    const nearDist = pts.reduce(
      (m, p) => Math.min(m, Math.hypot(p.x - GR_E.x, p.y - GR_E.y)),
      Infinity
    );
    const frac = Math.max(0, 1 - nearDist / 185);
    ctx.strokeStyle = `rgba(56,189,248,${0.11 + 0.52 * frac})`;
    ctx.lineWidth   = 0.65 + frac * 0.65;

    ctx.beginPath();
    ctx.moveTo(pts[0].x, pts[0].y);
    for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i].x, pts[i].y);
    ctx.stroke();
  }

  // ── Vertical grid lines ──────────────────────────────────────────────
  for (let x0 = 0; x0 <= MID - 4; x0 += STEP) {
    const pts = [];
    for (let y = 44; y <= H; y += 4) {
      pts.push(warp(x0, y, GR_E.x, GR_E.y, GR_E.r));
    }
    const nearDist = pts.reduce(
      (m, p) => Math.min(m, Math.hypot(p.x - GR_E.x, p.y - GR_E.y)),
      Infinity
    );
    const frac = Math.max(0, 1 - nearDist / 185);
    ctx.strokeStyle = `rgba(56,189,248,${0.11 + 0.52 * frac})`;
    ctx.lineWidth   = 0.65 + frac * 0.65;

    ctx.beginPath();
    ctx.moveTo(pts[0].x, pts[0].y);
    for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i].x, pts[i].y);
    ctx.stroke();
  }

  // ── Geodesic label ───────────────────────────────────────────────────
  ctx.font      = 'italic 10px Courier New';
  ctx.fillStyle = '#ffa657';
  ctx.textAlign = 'left';
  ctx.fillText('← Geodesics (Rails)', 7, H / 2 + 6);

  ctx.restore();
}

// ─────────────────────────────────────────────────────────────────────────
//  Draw: Earth sphere (reused for both panels)
// ─────────────────────────────────────────────────────────────────────────
function drawEarth(e) {
  // Atmosphere glow.
  const ag = ctx.createRadialGradient(e.x, e.y, e.r * 0.8, e.x, e.y, e.r * 1.9);
  ag.addColorStop(0, 'rgba(30,100,210,0.26)');
  ag.addColorStop(1, 'rgba(0,0,0,0)');
  ctx.beginPath();
  ctx.arc(e.x, e.y, e.r * 1.9, 0, Math.PI * 2);
  ctx.fillStyle = ag;
  ctx.fill();

  // Planet body.
  const bg = ctx.createRadialGradient(e.x - 10, e.y - 10, 3, e.x, e.y, e.r);
  bg.addColorStop(0.0, '#5ec8f0');
  bg.addColorStop(0.3, '#1565c0');
  bg.addColorStop(1.0, '#011a3c');
  ctx.beginPath();
  ctx.arc(e.x, e.y, e.r, 0, Math.PI * 2);
  ctx.fillStyle = bg;
  ctx.fill();

  // Continent blobs clipped to sphere.
  ctx.save();
  ctx.beginPath();
  ctx.arc(e.x, e.y, e.r, 0, Math.PI * 2);
  ctx.clip();
  ctx.fillStyle = 'rgba(30,118,44,0.55)';
  ctx.beginPath(); ctx.ellipse(e.x - 8,  e.y - 7, 12, 8,  0.30, 0, Math.PI * 2); ctx.fill();
  ctx.beginPath(); ctx.ellipse(e.x + 11, e.y + 6,  8, 5, -0.20, 0, Math.PI * 2); ctx.fill();
  ctx.restore();

  // "EARTH" label — positioned below the sphere, safely within canvas.
  ctx.fillStyle  = '#90caf9';
  ctx.font       = 'bold 10px Courier New';
  ctx.textAlign  = 'center';
  ctx.fillText('EARTH', e.x, e.y + e.r + 13);
}

// ─────────────────────────────────────────────────────────────────────────
//  Draw: GR panel objects (follow the warped grid line exactly)
// ─────────────────────────────────────────────────────────────────────────
function drawGRItems() {
  GR_ITEMS.forEach((item, ix) => {
    const state = grState[ix];

    // Advance the unwarped y parameter — motion is defined in the flat
    // coordinate space; warp() maps it to the curved visual space.
    state.yParam += DRIFT_SPD;

    // Map the unwarped grid position to the actual on-screen position.
    // This places the object exactly on its warped grid rail.
    const pos = warp(state.x0, state.yParam, GR_E.x, GR_E.y, GR_E.r);

    // Apply a gentle vertical bob on top of the geodesic position.
    // Bob is added after warping so it is a pure visual oscillation and
    // does not feed back into the geodesic calculation.
    const cx = pos.x;
    const cy = pos.y + 4.5 * Math.sin(t * 0.023 + item.phase);

    // Reset to start position when the object reaches Earth's surface.
    if (Math.hypot(cx - GR_E.x, cy - GR_E.y) < GR_E.r + 68) {
      state.yParam = item.by;
    }

    ctx.font      = '25px serif';
    ctx.textAlign = 'center';
    ctx.fillText(item.emoji, cx, cy);

    ctx.font      = '9px Courier New';
    ctx.fillStyle = '#6e7681';
    ctx.fillText(item.label, cx, cy + 13);
  });
}

// ─────────────────────────────────────────────────────────────────────────
//  Draw: QFT panel objects + bidirectional graviton particles
// ─────────────────────────────────────────────────────────────────────────
function drawQFTItems() {
  QFT_ITEMS.forEach((item, ix) => {
    qftDrift[ix] += DRIFT_SPD;
    const bob = 4.5 * Math.sin(t * 0.023 + item.phase);
    const cy  = item.by + qftDrift[ix] + bob;

    if (Math.hypot(item.bx - QFT_E.x, cy - QFT_E.y) < QFT_E.r + 68) {
      qftDrift[ix] = 0;
    }

    // Rail geometry: object → Earth surface point.
    const ox  = item.bx;
    const oy  = cy;
    const dx  = QFT_E.x - ox;
    const dy  = QFT_E.y - oy;
    const len = Math.sqrt(dx * dx + dy * dy);
    const sx  = QFT_E.x - (dx / len) * QFT_E.r;  // Earth surface x
    const sy  = QFT_E.y - (dy / len) * QFT_E.r;  // Earth surface y

    const rail = qftRails[ix];

    // ── Toward particles (bright orange — attractive force) ────────────
    rail.toward.forEach(p => {
      // Virtual flicker: toggle alive state on timer.
      p.flicker--;
      if (p.flicker <= 0) {
        p.alive   = !p.alive;
        p.flicker = Math.floor(22 + Math.random() * 58);
      }
      if (!p.alive) return;

      p.p += p.spd;
      if (p.p > 1) p.p -= 1;

      // Interpolate along object → Earth surface.
      const px = ox + (sx - ox) * p.p;
      const py = oy + (sy - oy) * p.p;

      // Brighten as they approach Earth (momentum delivery).
      const al = 0.38 + 0.62 * p.p;

      const gl = ctx.createRadialGradient(px, py, 0, px, py, 5.5);
      gl.addColorStop(0, `rgba(255,175,55,${al * 0.88})`);
      gl.addColorStop(1, 'rgba(0,0,0,0)');
      ctx.beginPath();
      ctx.arc(px, py, 5.5, 0, Math.PI * 2);
      ctx.fillStyle = gl;
      ctx.fill();

      ctx.beginPath();
      ctx.arc(px, py, 1.6, 0, Math.PI * 2);
      ctx.fillStyle = `rgba(255,230,120,${al})`;
      ctx.fill();
    });

    // ── Away particles (dim — quantum fluctuation / virtual exchange) ──
    rail.away.forEach(p => {
      p.flicker--;
      if (p.flicker <= 0) {
        p.alive   = !p.alive;
        p.flicker = Math.floor(15 + Math.random() * 45);
      }
      if (!p.alive) return;

      p.p += p.spd;
      if (p.p > 1) p.p -= 1;

      // Away direction: Earth surface → object (reverse interpolation).
      const px = sx + (ox - sx) * p.p;
      const py = sy + (oy - sy) * p.p;

      const al = 0.12 + 0.16 * (1 - p.p);  // dim, fades out toward object

      const gl = ctx.createRadialGradient(px, py, 0, px, py, 3.5);
      gl.addColorStop(0, `rgba(255,115,25,${al * 0.65})`);
      gl.addColorStop(1, 'rgba(0,0,0,0)');
      ctx.beginPath();
      ctx.arc(px, py, 3.5, 0, Math.PI * 2);
      ctx.fillStyle = gl;
      ctx.fill();

      ctx.beginPath();
      ctx.arc(px, py, 1.1, 0, Math.PI * 2);
      ctx.fillStyle = `rgba(255,170,70,${al})`;
      ctx.fill();
    });

    // ── Item emoji + label (drawn after particles so it's on top) ──────
    ctx.font      = '25px serif';
    ctx.textAlign = 'center';
    ctx.fillText(item.emoji, ox, oy);

    ctx.font      = '9px Courier New';
    ctx.fillStyle = '#6e7681';
    ctx.fillText(item.label, ox, oy + 13);
  });
}

// ─────────────────────────────────────────────────────────────────────────
//  Draw: QFT panel legend (particle direction key)
// ─────────────────────────────────────────────────────────────────────────
function drawQFTLegend() {
  ctx.textAlign  = 'left';
  ctx.font       = '10px Courier New';
  ctx.fillStyle  = 'rgba(255,175,55,0.85)';
  ctx.fillText('● toward Earth  (net attraction)', MID + 8, H / 2 + 6);

  ctx.fillStyle  = 'rgba(255,115,25,0.45)';
  ctx.fillText('· from Earth  (quantum fluctuation)', MID + 8, H / 2 + 20);
}

// ─────────────────────────────────────────────────────────────────────────
//  Draw: bottom legend strip
// ─────────────────────────────────────────────────────────────────────────
function drawBottomLegend() {
  const y = H - 9;
  ctx.textAlign  = 'center';
  ctx.font       = '9px Courier New';
  ctx.fillStyle  = 'rgba(56,189,248,0.65)';
  ctx.fillText('── Curved geodesics = spacetime geometry', MID / 2, y);
  ctx.fillStyle  = 'rgba(255,175,55,0.65)';
  ctx.fillText('● Gravitons = force quanta (virtual, unconfirmed)', MID + MID / 2, y);
}

// ─────────────────────────────────────────────────────────────────────────
//  Main animation loop
// ─────────────────────────────────────────────────────────────────────────
function frame() {
  t++;
  drawBackground();
  drawGRGrid();          // GR grid behind everything in left panel
  drawEarth(GR_E);       // Earth left
  drawEarth(QFT_E);      // Earth right
  drawGRItems();         // Objects falling along geodesics
  drawQFTItems();        // Objects + graviton particles
  drawHeaders();         // Panel titles + divider + badges (drawn last = on top)
  drawQFTLegend();
  drawBottomLegend();
  requestAnimationFrame(frame);
}

frame();
</script>
</body>
</html>
"""
