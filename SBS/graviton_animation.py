# SBS/graviton_animation.py
"""
Standalone HTML/JS graviton-exchange animation for the Streamlit dashboard.

Public API
----------
    graviton_animation_html() -> str
        Returns a self-contained HTML string ready to be passed to
        st.components.v1.html().  No external dependencies — everything
        is vanilla Canvas 2D API.

Animation concept
-----------------
The "Rails" (rails) metaphor visualises gravity as a set of field lines
that define the direction of gravitational attraction — analogous to the
way rails define the direction a train must travel.  In General Relativity
these are geodesics: the straightest possible paths through curved spacetime.
Every massive object, regardless of size or composition, follows the same
geodesic — the Einstein equivalence principle in visual form.

In the Kaluza-Klein picture used by this simulator each graviton also carries
a signature of the compactified extra dimension, encoded as a tiny correction
to the exchange rate (the α parameter in the force law).

What the canvas shows
---------------------
*  A starfield background.
*  Earth at the bottom centre, with atmosphere glow and continent blobs.
*  Six everyday objects (person, stone, cat, tree, water drop, bird) floating
   above, all gently drifting downward as gravity acts on them.  When an
   object gets close to the surface it resets to its starting height,
   representing the continuous nature of gravitational attraction.
*  One glowing dashed rail line per object connecting it to Earth's surface.
   The rails pulse softly to suggest they are alive with virtual exchange.
*  Small cyan graviton particles travel along each rail from the object
   toward Earth, brightening as they deliver their momentum payload.
*  A label identifies the rails as "Rails" and a caption below the canvas
   explains the physics in plain language.
"""

from __future__ import annotations


def graviton_animation_html() -> str:
    """
    Return a self-contained HTML/JS string for the graviton animation.

    The returned string is suitable for direct use with::

        import streamlit.components.v1 as components
        components.html(graviton_animation_html(), height=620, scrolling=False)

    Returns
    -------
    str
        Full HTML document (<!DOCTYPE html> … </html>) containing inline
        CSS and a requestAnimationFrame canvas animation loop.
    """
    return r"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<style>
  /* ── Reset and base ──────────────────────────────────────────────────── */
  *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: #0d1117;
    display: flex;
    flex-direction: column;
    align-items: center;
    padding: 16px 12px 20px;
    font-family: 'Courier New', Courier, monospace;
  }

  /* ── Section heading ─────────────────────────────────────────────────── */
  h3 {
    color: #58a6ff;
    font-size: 14px;
    letter-spacing: 0.06em;
    margin-bottom: 10px;
    text-align: center;
  }

  /* ── Canvas ──────────────────────────────────────────────────────────── */
  canvas {
    border-radius: 10px;
    border: 1px solid #21262d;
    display: block;
  }

  /* ── Caption ─────────────────────────────────────────────────────────── */
  .caption {
    color: #8b949e;
    font-size: 11px;
    max-width: 730px;
    text-align: center;
    margin-top: 14px;
    line-height: 1.65;
  }
  .caption .hi  { color: #79c0ff; font-weight: bold; }
  .caption .kk  { color: #ffa657; }
  .caption .note { color: #6e7681; font-style: italic; }
</style>
</head>
<body>

<h3>⚛️  How Gravitons Bind the Universe — The Rails (Rails) Picture</h3>
<canvas id="c" width="730" height="420"></canvas>
<p class="caption">
  Each glowing dashed line is a
  <span class="hi">graviton Schiene (rail)</span> — a field line that defines
  the direction of gravitational attraction.  Virtual gravitons travel along
  these rails, transferring momentum that pulls every mass toward Earth's
  centre.  This happens
  <span class="hi">millions of times per second</span>
  for every kilogram of matter, regardless of size, shape, or composition —
  the
  <span class="kk">Einstein equivalence principle</span>
  in visual form.
  In Kaluza-Klein theory each graviton also carries an extra-dimensional
  frequency shift proportional to the coupling constant α.
  <br>
  <span class="note">
    Scientific note: the "Rails" metaphor is exact in General Relativity
    (objects follow geodesics — the spacetime equivalent of rails).  In the
    quantum-field picture graviton exchange is bidirectional and probabilistic,
    but the rail analogy correctly captures the directionality and
    universality of the force.
  </span>
</p>

<script>
// ─────────────────────────────────────────────────────────────────────────
//  Canvas setup
// ─────────────────────────────────────────────────────────────────────────
const canvas = document.getElementById('c');
const ctx    = canvas.getContext('2d');
const W = canvas.width;
const H = canvas.height;

// ─────────────────────────────────────────────────────────────────────────
//  Scene constants
// ─────────────────────────────────────────────────────────────────────────

// Earth sits near the bottom centre.
const EARTH = { x: W / 2, y: H - 48, r: 40 };

// Six everyday objects — emoji, human-readable label, base position, and a
// phase offset so each one bobs out of sync with the others.
const ITEMS = [
  { emoji: '🧍', label: 'You',   bx: 62,  by: 100, phase: 0.00 },
  { emoji: '🪨', label: 'Stone', bx: 168, by: 82,  phase: 1.10 },
  { emoji: '🐈', label: 'Cat',   bx: 278, by: 70,  phase: 2.30 },
  { emoji: '🌳', label: 'Tree',  bx: 420, by: 64,  phase: 0.70 },
  { emoji: '💧', label: 'Water', bx: 558, by: 80,  phase: 1.85 },
  { emoji: '🦅', label: 'Bird',  bx: 658, by: 96,  phase: 3.00 },
];

// Graviton particles per rail and their speed along the rail [progress/frame].
const N_GRAV  = 11;
const G_SPEED = 0.0038;

// ─────────────────────────────────────────────────────────────────────────
//  State
// ─────────────────────────────────────────────────────────────────────────

// Per-item graviton particle array; progress 0 = object end, 1 = Earth.
const rails = ITEMS.map(() => ({
  particles: Array.from({ length: N_GRAV }, (_, k) => ({
    progress: k / N_GRAV,
    speed:    G_SPEED * (0.80 + Math.random() * 0.40),
  })),
}));

// Per-item downward drift offset (pixels).
const drifts = ITEMS.map(() => 0);

// Global frame counter for animation timing.
let t = 0;

// Static starfield — generated once.
const STARS = Array.from({ length: 130 }, () => ({
  x: Math.random() * W,
  y: Math.random() * (H - 90),
  r: Math.random() * 1.3 + 0.2,
  a: Math.random() * 0.55 + 0.15,
}));

// ─────────────────────────────────────────────────────────────────────────
//  Draw helpers
// ─────────────────────────────────────────────────────────────────────────

/** Render the static starfield. */
function drawStars() {
  STARS.forEach(s => {
    ctx.beginPath();
    ctx.arc(s.x, s.y, s.r, 0, Math.PI * 2);
    ctx.fillStyle = `rgba(200,220,255,${s.a})`;
    ctx.fill();
  });
}

/** Render Earth with atmosphere glow and continent decorations. */
function drawEarth() {
  const ex = EARTH.x, ey = EARTH.y, er = EARTH.r;

  // — Atmosphere glow (radial gradient beyond the surface radius) —
  const atm = ctx.createRadialGradient(ex, ey, er * 0.85, ex, ey, er * 1.9);
  atm.addColorStop(0, 'rgba(30,100,210,0.28)');
  atm.addColorStop(1, 'rgba(0,0,0,0)');
  ctx.beginPath();
  ctx.arc(ex, ey, er * 1.9, 0, Math.PI * 2);
  ctx.fillStyle = atm;
  ctx.fill();

  // — Planet body (off-centre radial gradient for 3-D look) —
  const body = ctx.createRadialGradient(ex - 11, ey - 11, 4, ex, ey, er);
  body.addColorStop(0.0, '#5ec8f0');
  body.addColorStop(0.3, '#1565c0');
  body.addColorStop(0.8, '#0d47a1');
  body.addColorStop(1.0, '#011a3c');
  ctx.beginPath();
  ctx.arc(ex, ey, er, 0, Math.PI * 2);
  ctx.fillStyle = body;
  ctx.fill();

  // — Continent blobs (clipped to the sphere) —
  ctx.save();
  ctx.beginPath();
  ctx.arc(ex, ey, er, 0, Math.PI * 2);
  ctx.clip();
  ctx.fillStyle = 'rgba(32,130,52,0.58)';
  ctx.beginPath(); ctx.ellipse(ex - 9,  ey - 9,  13, 9,  0.4,  0, Math.PI * 2); ctx.fill();
  ctx.beginPath(); ctx.ellipse(ex + 12, ey + 7,   9, 6, -0.3,  0, Math.PI * 2); ctx.fill();
  ctx.beginPath(); ctx.ellipse(ex - 14, ey + 13,  7, 4,  0.7,  0, Math.PI * 2); ctx.fill();
  ctx.restore();

  // — "EARTH" label —
  ctx.fillStyle = '#90caf9';
  ctx.font = 'bold 10px Courier New';
  ctx.textAlign = 'center';
  ctx.fillText('EARTH', ex, ey + er + 13);
}

/**
 * Render the dashed glowing rail line from the object position (ox, oy)
 * to the point on Earth's surface closest to that object.
 * @param {number} ix  Item index (used only for phase offset).
 * @param {number} ox  Object x.
 * @param {number} oy  Object y.
 */
function drawRail(ix, ox, oy) {
  const dx  = EARTH.x - ox;
  const dy  = EARTH.y - oy;
  const len = Math.sqrt(dx * dx + dy * dy);

  // Point on the Earth surface facing the object.
  const sx = EARTH.x - (dx / len) * EARTH.r;
  const sy = EARTH.y - (dy / len) * EARTH.r;

  // Pulse the opacity softly so the rails feel alive.
  const pulse = 0.20 + 0.08 * Math.sin(t * 0.04 + ix * 1.1);

  const grad = ctx.createLinearGradient(ox, oy, sx, sy);
  grad.addColorStop(0,   `rgba(88,166,255,${pulse * 0.55})`);
  grad.addColorStop(0.5, `rgba(56,189,248,${pulse})`);
  grad.addColorStop(1,   `rgba(30,120,255,${pulse * 0.35})`);

  ctx.beginPath();
  ctx.moveTo(ox, oy);
  ctx.lineTo(sx, sy);
  ctx.strokeStyle = grad;
  ctx.lineWidth   = 1.3;
  ctx.setLineDash([4, 5]);
  ctx.stroke();
  ctx.setLineDash([]);
}

/**
 * Render the graviton particles travelling along a rail.
 * @param {number} ox Object x (rail origin).
 * @param {number} oy Object y (rail origin).
 * @param {Array}  particles  Array of { progress, speed }.
 */
function drawGravitons(ox, oy, particles) {
  const dx  = EARTH.x - ox;
  const dy  = EARTH.y - oy;
  const len = Math.sqrt(dx * dx + dy * dy);
  const sx  = EARTH.x - (dx / len) * EARTH.r;
  const sy  = EARTH.y - (dy / len) * EARTH.r;

  particles.forEach(p => {
    const px = ox + (sx - ox) * p.progress;
    const py = oy + (sy - oy) * p.progress;

    // Brighten as they approach Earth (delivering momentum).
    const alpha = 0.35 + 0.65 * p.progress;

    // Soft outer glow.
    const glow = ctx.createRadialGradient(px, py, 0, px, py, 5.5);
    glow.addColorStop(0, `rgba(130,220,255,${alpha * 0.85})`);
    glow.addColorStop(1, 'rgba(0,0,0,0)');
    ctx.beginPath();
    ctx.arc(px, py, 5.5, 0, Math.PI * 2);
    ctx.fillStyle = glow;
    ctx.fill();

    // Hard core dot.
    ctx.beginPath();
    ctx.arc(px, py, 1.7, 0, Math.PI * 2);
    ctx.fillStyle = `rgba(210,245,255,${alpha})`;
    ctx.fill();
  });
}

/**
 * Render one item (emoji + label) at its current position.
 * @param {Object} item   ITEMS entry.
 * @param {number} cx     Current x (same as bx — no horizontal drift).
 * @param {number} cy     Current y (includes drift and bob).
 */
function drawItem(item, cx, cy) {
  ctx.font = '26px serif';
  ctx.textAlign = 'center';
  ctx.fillText(item.emoji, cx, cy);

  ctx.font = '9px Courier New';
  ctx.fillStyle = '#6e7681';
  ctx.fillText(item.label, cx, cy + 13);
}

/** Annotate one of the rail lines with the "Rails" label. */
function drawSchienLabel() {
  // Anchor near the midpoint of the Tree rail (index 3) for good placement.
  ctx.save();
  ctx.font = '11px Courier New';
  ctx.fillStyle = '#ffa657';
  ctx.textAlign  = 'left';
  ctx.fillText('← Rails', W / 2 + 14, H / 2 + 6);
  ctx.font = '9px Courier New';
  ctx.fillStyle = '#8b6914';
  ctx.fillText('(graviton rails)', W / 2 + 14, H / 2 + 19);
  ctx.restore();
}

// ─────────────────────────────────────────────────────────────────────────
//  Animation loop
// ─────────────────────────────────────────────────────────────────────────

function frame() {
  t++;

  // Clear canvas.
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = '#0d1117';
  ctx.fillRect(0, 0, W, H);

  drawStars();
  drawEarth();

  ITEMS.forEach((item, ix) => {
    // — Compute current position —
    // Slow downward drift (gravity acting on the object).
    drifts[ix] += 0.11;

    // Gentle sinusoidal bob to show the object is free-floating.
    const bob = 4.5 * Math.sin(t * 0.024 + item.phase);

    const cy = item.by + drifts[ix] + bob;

    // Reset when the object gets within 75 px of Earth's centre.
    const dist = Math.hypot(item.bx - EARTH.x, cy - EARTH.y);
    if (dist < EARTH.r + 72) {
      drifts[ix] = 0;
    }

    // — Draw rail, gravitons, then the item (painter's order) —
    drawRail(ix, item.bx, cy);

    // Advance each particle and wrap at 1.
    rails[ix].particles.forEach(p => {
      p.progress += p.speed;
      if (p.progress > 1) p.progress -= 1;
    });

    drawGravitons(item.bx, cy, rails[ix].particles);
    drawItem(item, item.bx, cy);
  });

  drawSchienLabel();

  requestAnimationFrame(frame);
}

// Kick off the loop.
frame();
</script>
</body>
</html>
"""
