(function () {
  "use strict";

  // =========================================================
  // DOM References
  // =========================================================
  const overlay = document.getElementById("teravise-intro");
  const canvas = document.getElementById("space-canvas");
  const ctx = canvas ? canvas.getContext("2d") : null;
  if (!overlay) return;
  if (!canvas || !ctx) {
    // No 2D canvas: dismiss the overlay instead of leaving it covering the
    // workspace with no wired skip button.
    overlay.classList.add("is-ended", "is-done");
    const replay = document.getElementById("replay-intro-btn");
    if (replay) replay.classList.add("is-hidden");
    return;
  }

  const brandLockup = document.getElementById("brand-lockup");
  const orbitalEmblem = document.getElementById("orbital-emblem");
  const wordmark = document.getElementById("wordmark");
  const letters = wordmark ? Array.from(wordmark.querySelectorAll(".letter")) : [];

  const taglineStage = document.getElementById("tagline-stage");
  const taglineWrap = document.getElementById("tagline-wrap");
  const windCanvas = document.getElementById("wind-canvas");
  const ringCanvas = document.getElementById("ring-3d-canvas");

  const audioHint = document.getElementById("audio-hint");
  const soundBtn = document.getElementById("intro-sound-btn");
  const appRoot = document.querySelector(".app");
  const reducedMotionQuery = typeof window.matchMedia === "function"
    ? window.matchMedia("(prefers-reduced-motion: reduce)")
    : { matches: false, addEventListener: null, addListener: null };
  const skipBtn = document.getElementById("skip-intro-btn");
  const replayBtn = document.getElementById("replay-intro-btn");

  // Remember that the intro has been seen so returning visitors land
  // straight in the workspace; "Replay Intro" still replays it on demand.
  const INTRO_SEEN_KEY = "terravise.intro-seen.v1";
  function hasSeenIntro() {
    try {
      return window.localStorage.getItem(INTRO_SEEN_KEY) === "1";
    } catch (_error) {
      return false;
    }
  }
  function markIntroSeen() {
    try {
      window.localStorage.setItem(INTRO_SEEN_KEY, "1");
    } catch (_error) {
      // Storage unavailable (private mode etc.): intro simply plays again.
    }
  }
  function showReplayButton() {
    if (skipBtn) skipBtn.classList.add("is-hidden");
    if (replayBtn) replayBtn.classList.remove("is-hidden");
  }

  letters.forEach((el, idx) => {
    el.style.setProperty("--letter-index", String(idx));
  });

  // =========================================================
  // Space Canvas: White & Yellow-White Twinkling Stars & Asteroids
  // =========================================================
  const STAR_PALETTE = [
    { color: "#ffffff", weight: 0.52 }, // pure white
    { color: "#fffdf2", weight: 0.18 }, // warm white
    { color: "#fef9c3", weight: 0.14 }, // yellow-white
    { color: "#bae6fd", weight: 0.10 }, // pale cyan
    { color: "#99f6e4", weight: 0.06 }  // pale teal
  ];

  let stars = [];
  let asteroids = [];
  let shootingStars = [];
  let nextMeteorAt = 0;
  let backdropCanvas = null;
  let canvasWidth = 0;
  let canvasHeight = 0;
  let canvasRafId = null;
  let canvasRunning = false;
  let lastFrameTime = 0;

  function pickStarColor() {
    const r = Math.random();
    let acc = 0;
    for (let i = 0; i < STAR_PALETTE.length; i++) {
      acc += STAR_PALETTE[i].weight;
      if (r <= acc) return STAR_PALETTE[i].color;
    }
    return "#ffffff";
  }

  function buildBackdropLayer() {
    backdropCanvas = document.createElement("canvas");
    backdropCanvas.width = Math.max(1, canvasWidth);
    backdropCanvas.height = Math.max(1, canvasHeight);
    const bctx = backdropCanvas.getContext("2d");
    if (!bctx) return;
    const w = canvasWidth;
    const h = canvasHeight;

    // Nebula colour washes, kept away from the centre for text contrast.
    const nebulae = [
      { x: 0.14, y: 0.16, r: 0.42, color: "14, 116, 144", alpha: 0.20 },
      { x: 0.88, y: 0.14, r: 0.38, color: "37, 99, 235", alpha: 0.15 },
      { x: 0.82, y: 0.86, r: 0.44, color: "13, 148, 136", alpha: 0.13 },
      { x: 0.08, y: 0.82, r: 0.34, color: "76, 29, 149", alpha: 0.11 }
    ];
    for (let i = 0; i < nebulae.length; i++) {
      const n = nebulae[i];
      const radius = Math.max(w, h) * n.r;
      const grad = bctx.createRadialGradient(w * n.x, h * n.y, 0, w * n.x, h * n.y, radius);
      grad.addColorStop(0, `rgba(${n.color}, ${n.alpha})`);
      grad.addColorStop(1, `rgba(${n.color}, 0)`);
      bctx.fillStyle = grad;
      bctx.fillRect(0, 0, w, h);
    }

    // Fine distant micro-star dust band, tilted across the frame.
    bctx.save();
    bctx.translate(w * 0.5, h * 0.46);
    bctx.rotate(-0.42);
    const bandLen = Math.hypot(w, h) * 1.25;
    const bandHalfH = Math.max(150, h * 0.28);
    const dustCount = Math.max(220, Math.min(460, Math.floor((w * h) / 4200)));
    for (let i = 0; i < dustCount; i++) {
      const gx = (Math.random() - 0.5) * bandLen;
      const gy = ((Math.random() + Math.random() + Math.random()) / 3 - 0.5) * bandHalfH * 1.9;
      const r = 0.35 + Math.random() * 0.75;
      bctx.globalAlpha = 0.10 + Math.random() * 0.30;
      const pick = Math.random();
      bctx.fillStyle = pick < 0.62 ? "#ffffff" : pick < 0.84 ? "#fef9c3" : "#bae6fd";
      bctx.beginPath();
      bctx.arc(gx, gy, r, 0, Math.PI * 2);
      bctx.fill();
    }
    bctx.restore();
    bctx.globalAlpha = 1;

    // Faint orbital survey rings around the centre stage.
    const rings = [
      { rx: 0.34, ry: 0.175, rot: -0.18, color: "rgba(125, 211, 252, 0.055)", dash: null },
      { rx: 0.47, ry: 0.245, rot: 0.12, color: "rgba(45, 212, 191, 0.04)", dash: [2, 8] }
    ];
    for (let i = 0; i < rings.length; i++) {
      const ring = rings[i];
      bctx.save();
      bctx.strokeStyle = ring.color;
      bctx.lineWidth = 1;
      if (ring.dash) bctx.setLineDash(ring.dash);
      bctx.beginPath();
      bctx.ellipse(w * 0.5, h * 0.47, w * ring.rx, h * ring.ry, ring.rot, 0, Math.PI * 2);
      bctx.stroke();
      bctx.restore();
    }

    // Earth-horizon glow rising from the bottom edge.
    const horizonGrad = bctx.createLinearGradient(0, h * 0.84, 0, h);
    horizonGrad.addColorStop(0, "rgba(56, 189, 248, 0.16)");
    horizonGrad.addColorStop(0.55, "rgba(14, 116, 144, 0.08)");
    horizonGrad.addColorStop(1, "rgba(5, 11, 22, 0)");
    bctx.save();
    bctx.fillStyle = horizonGrad;
    bctx.beginPath();
    bctx.ellipse(w * 0.5, h * 1.22, w * 0.74, h * 0.34, 0, Math.PI, Math.PI * 2);
    bctx.closePath();
    bctx.fill();
    bctx.strokeStyle = "rgba(125, 211, 252, 0.22)";
    bctx.lineWidth = 1.2;
    bctx.shadowColor = "rgba(56, 189, 248, 0.55)";
    bctx.shadowBlur = 14;
    bctx.beginPath();
    bctx.ellipse(w * 0.5, h * 1.22, w * 0.74, h * 0.34, 0, Math.PI * 1.08, Math.PI * 1.92);
    bctx.stroke();
    bctx.restore();
  }

  function createAsteroid(randomX) {
    const size = 6 + Math.random() * 13;
    const vertexCount = 7 + Math.floor(Math.random() * 4);
    const vertices = [];
    for (let i = 0; i < vertexCount; i++) {
      const angle = (i / vertexCount) * Math.PI * 2;
      const radius = size * (0.68 + Math.random() * 0.42);
      vertices.push({
        x: Math.cos(angle) * radius,
        y: Math.sin(angle) * radius
      });
    }
    return {
      x: randomX ? Math.random() * canvasWidth : -size * 2,
      y: Math.random() * canvasHeight,
      vx: 6 + Math.random() * 14,
      vy: (Math.random() - 0.5) * 5,
      rotation: Math.random() * Math.PI * 2,
      vr: (Math.random() - 0.5) * 0.35,
      size,
      vertices,
      alpha: 0.15 + Math.random() * 0.15,
      gradient: null
    };
  }

  function spawnShootingStar() {
    const fromLeft = Math.random() < 0.6;
    shootingStars.push({
      x: fromLeft ? canvasWidth * (0.1 + Math.random() * 0.45) : canvasWidth * (0.55 + Math.random() * 0.35),
      y: canvasHeight * (0.06 + Math.random() * 0.32),
      vx: (fromLeft ? 1 : -1) * (420 + Math.random() * 240),
      vy: 140 + Math.random() * 110,
      len: 75 + Math.random() * 55,
      life: 0,
      maxLife: 0.55 + Math.random() * 0.3
    });
  }

  function populateSpaceField() {
    const area = canvasWidth * canvasHeight;
    const starCount = Math.max(140, Math.min(300, Math.floor(area / 6200)));

    stars = [];
    for (let i = 0; i < starCount; i++) {
      const bright = Math.random() < 0.18;
      const hero = bright && Math.random() < 0.24;
      // Depth 0 (far) .. 1 (near): near stars are larger and drift faster,
      // giving the field parallax instead of a flat sheet.
      const depth = Math.pow(Math.random(), 1.6);
      stars.push({
        x: Math.random() * canvasWidth,
        y: Math.random() * canvasHeight,
        r: (hero ? 1.7 + Math.random() * 0.8 : bright ? 1.15 + Math.random() * 1.0 : 0.45 + Math.random() * 0.8) * (0.65 + depth * 0.6),
        color: pickStarColor(),
        baseAlpha: (bright ? 0.66 + Math.random() * 0.30 : 0.28 + Math.random() * 0.44) * (0.55 + depth * 0.45),
        twinkleSpeed: 0.7 + Math.random() * 2.1,
        phase: Math.random() * Math.PI * 2,
        vx: (Math.random() - 0.5) * (0.8 + depth * 3.4),
        vy: -(0.35 + depth * 2.6) - Math.random() * 0.8,
        bright,
        hero
      });
    }

    const asteroidCount = canvasWidth < 560 ? 3 : 5;
    asteroids = [];
    for (let i = 0; i < asteroidCount; i++) {
      asteroids.push(createAsteroid(true));
    }

    shootingStars = [];
    nextMeteorAt = performance.now() + 3400;
  }

  function resizeCanvas() {
    const width = window.innerWidth;
    const height = window.innerHeight;
    if (width === canvasWidth && height === canvasHeight && stars.length > 0) return;

    const scaleX = canvasWidth ? width / canvasWidth : 1;
    const scaleY = canvasHeight ? height / canvasHeight : 1;
    stars.forEach((star) => { star.x *= scaleX; star.y *= scaleY; });
    asteroids.forEach((rock) => { rock.x *= scaleX; rock.y *= scaleY; });
    shootingStars.forEach((meteor) => { meteor.x *= scaleX; meteor.y *= scaleY; });

    const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
    canvasWidth = width;
    canvasHeight = height;
    canvas.width = Math.floor(canvasWidth * dpr);
    canvas.height = Math.floor(canvasHeight * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    buildBackdropLayer();
    if (stars.length === 0) populateSpaceField();
  }

  function renderSpaceFrame(now) {
    if (!canvasRunning) return;

    const dt = lastFrameTime ? Math.min((now - lastFrameTime) / 1000, 0.08) : 0.016;
    lastFrameTime = now;
    const t = now / 1000;

    ctx.clearRect(0, 0, canvasWidth, canvasHeight);

    // Static nebula / dust band / orbital rings / horizon layer.
    if (backdropCanvas) {
      ctx.drawImage(backdropCanvas, 0, 0, canvasWidth, canvasHeight);
    }

    for (let i = 0; i < stars.length; i++) {
      const star = stars[i];
      star.x += star.vx * dt;
      star.y += star.vy * dt;

      if (star.x < -6) star.x = canvasWidth + 6;
      if (star.x > canvasWidth + 6) star.x = -6;
      if (star.y < -6) star.y = canvasHeight + 6;
      if (star.y > canvasHeight + 6) star.y = -6;

      const twinkle = 0.55 + 0.45 * Math.sin(t * star.twinkleSpeed + star.phase);
      const alpha = Math.max(0.06, Math.min(1, star.baseAlpha * twinkle));

      if (star.bright) {
        ctx.globalAlpha = alpha * 0.22;
        ctx.fillStyle = star.color;
        ctx.beginPath();
        ctx.arc(star.x, star.y, star.r * 3.4, 0, Math.PI * 2);
        ctx.fill();
      }

      // Subtle 4-point diffraction glint on the brightest hero stars.
      if (star.hero) {
        const spike = star.r * (4.2 + 1.3 * twinkle);
        ctx.globalAlpha = alpha * 0.42;
        ctx.strokeStyle = star.color;
        ctx.lineWidth = 0.75;
        ctx.beginPath();
        ctx.moveTo(star.x - spike, star.y);
        ctx.lineTo(star.x + spike, star.y);
        ctx.moveTo(star.x, star.y - spike);
        ctx.lineTo(star.x, star.y + spike);
        ctx.stroke();
      }

      ctx.globalAlpha = alpha;
      ctx.fillStyle = star.color;
      ctx.beginPath();
      ctx.arc(star.x, star.y, star.r, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.globalAlpha = 1;

    // Occasional distant shooting star.
    if (now >= nextMeteorAt) {
      spawnShootingStar();
      nextMeteorAt = now + 5200 + Math.random() * 4200;
    }

    if (shootingStars.length > 0) {
      const nextMeteors = [];
      for (let i = 0; i < shootingStars.length; i++) {
        const m = shootingStars[i];
        m.life += dt;
        if (m.life >= m.maxLife) continue;

        m.x += m.vx * dt;
        m.y += m.vy * dt;

        const progress = m.life / m.maxLife;
        const fade = Math.sin(progress * Math.PI);
        const speed = Math.hypot(m.vx, m.vy) || 1;
        const tx = m.x - (m.vx / speed) * m.len;
        const ty = m.y - (m.vy / speed) * m.len;

        const grad = ctx.createLinearGradient(m.x, m.y, tx, ty);
        grad.addColorStop(0, `rgba(255, 253, 240, ${(0.7 * fade).toFixed(3)})`);
        grad.addColorStop(1, "rgba(186, 230, 253, 0)");

        ctx.strokeStyle = grad;
        ctx.lineWidth = 1.4;
        ctx.lineCap = "round";
        ctx.beginPath();
        ctx.moveTo(m.x, m.y);
        ctx.lineTo(tx, ty);
        ctx.stroke();

        nextMeteors.push(m);
      }
      shootingStars = nextMeteors;
    }

    for (let i = 0; i < asteroids.length; i++) {
      const a = asteroids[i];
      a.x += a.vx * dt;
      a.y += a.vy * dt;
      a.rotation += a.vr * dt;

      if (a.x > canvasWidth + a.size * 3 || a.y < -a.size * 3 || a.y > canvasHeight + a.size * 3) {
        asteroids[i] = createAsteroid(false);
        continue;
      }

      // Gradient is in the asteroid's local space, so build it once.
      if (!a.gradient) {
        a.gradient = ctx.createLinearGradient(-a.size, -a.size, a.size, a.size);
        a.gradient.addColorStop(0, "rgba(100, 116, 139, 0.66)");
        a.gradient.addColorStop(0.55, "rgba(30, 41, 59, 0.9)");
        a.gradient.addColorStop(1, "rgba(5, 11, 22, 0.97)");
      }

      ctx.save();
      ctx.translate(a.x, a.y);
      ctx.rotate(a.rotation);
      ctx.globalAlpha = a.alpha;
      ctx.beginPath();
      for (let v = 0; v < a.vertices.length; v++) {
        const pt = a.vertices[v];
        if (v === 0) ctx.moveTo(pt.x, pt.y);
        else ctx.lineTo(pt.x, pt.y);
      }
      ctx.closePath();
      ctx.fillStyle = a.gradient;
      ctx.fill();
      ctx.strokeStyle = "rgba(148, 197, 235, 0.20)";
      ctx.lineWidth = 0.85;
      ctx.stroke();
      ctx.restore();
    }
    ctx.globalAlpha = 1;

    canvasRafId = requestAnimationFrame(renderSpaceFrame);
  }

  function startSpaceCanvas() {
    if (canvasRunning || document.hidden) return;
    canvasRunning = true;
    lastFrameTime = 0;
    canvasRafId = requestAnimationFrame(renderSpaceFrame);
  }

  function stopSpaceCanvas() {
    canvasRunning = false;
    if (canvasRafId !== null) {
      cancelAnimationFrame(canvasRafId);
      canvasRafId = null;
    }
  }

  // =========================================================
  // Pure 3D Projected Black Hole Ring Renderer
  // =========================================================
  class Pure3DRingRenderer {
    constructor(targetCanvas) {
      this.canvas = targetCanvas;
      this.ctx = targetCanvas ? targetCanvas.getContext("2d") : null;
      this.logicalSize = 210;
      this.dpr = 1;
      this.radialSegs = 96;
      this.profile = this.buildProfile();
      this.motes = this.initMotes();
      this.resize();
    }

    initMotes() {
      const motes = [];
      for (let i = 0; i < 28; i++) {
        motes.push({
          angle: Math.random() * Math.PI * 2,
          speed: 2.0 + Math.random() * 2.6,
          size: 0.9 + Math.random() * 1.5,
          hue: Math.random() < 0.55 ? "#fde68a" : "#fb923c"
        });
      }
      return motes;
    }

    buildProfile() {
      const R = 0.48;
      const rInner = R - 0.036;
      const rRim = R + 0.012;
      const rCrown = R + 0.046;
      const halfD = 0.072;

      const raw = [];

      // Outer surface sloped smoothly from back end (-halfD) -> crown (0) -> front end (+halfD)
      const outerSteps = 10;
      for (let i = 0; i <= outerSteps; i++) {
        const u = -1 + (2 * i) / outerSteps;
        const slopeCurve = Math.cos(u * Math.PI * 0.5);
        raw.push({
          r: rRim + (rCrown - rRim) * Math.pow(slopeCurve, 0.85),
          z: u * (halfD - 0.008)
        });
      }

      // Front rounded end rim (outer -> inner)
      const rimSteps = 4;
      for (let i = 1; i < rimSteps; i++) {
        const t = i / rimSteps;
        const a = t * Math.PI;
        raw.push({
          r: rRim - (rRim - rInner) * (0.5 - 0.5 * Math.cos(a)),
          z: halfD - 0.008 + Math.sin(a) * 0.009
        });
      }

      // Inner cylindrical wall (front -> back)
      const innerSteps = 6;
      for (let i = 0; i <= innerSteps; i++) {
        const u = 1 - (2 * i) / innerSteps;
        raw.push({
          r: rInner + 0.003 * (1 - u * u),
          z: u * (halfD - 0.008)
        });
      }

      // Back rounded end rim (inner -> outer)
      for (let i = 1; i < rimSteps; i++) {
        const t = i / rimSteps;
        const a = t * Math.PI;
        raw.push({
          r: rInner + (rRim - rInner) * (0.5 - 0.5 * Math.cos(a)),
          z: -(halfD - 0.008) - Math.sin(a) * 0.009
        });
      }

      // Compute smooth continuous normals from neighboring profile vertices
      const n = raw.length;
      const pts = [];
      for (let i = 0; i < n; i++) {
        const prev = raw[(i - 1 + n) % n];
        const next = raw[(i + 1) % n];
        const dr = next.r - prev.r;
        const dz = next.z - prev.z;
        let nr = dz;
        let nz = -dr;
        const len = Math.hypot(nr, nz) || 1;
        nr /= len;
        nz /= len;
        pts.push({ r: raw[i].r, z: raw[i].z, nr, nz });
      }
      return pts;
    }

    resize() {
      if (!this.canvas || !this.ctx) return;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const rect = this.canvas.getBoundingClientRect();
      const size = Math.max(160, Math.round(rect.width || 210));
      this.dpr = dpr;
      this.logicalSize = size;
      this.canvas.width = Math.floor(size * dpr);
      this.canvas.height = Math.floor(size * dpr);
      if (this.ctx) {
        this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      }
    }

    clear() {
      if (!this.ctx) return;
      this.ctx.clearRect(0, 0, this.logicalSize, this.logicalSize);
    }

    rotateVec(x, y, z, cx, sx, cy, sy, cz, sz) {
      const x1 = x * cz - y * sz;
      const y1 = x * sz + y * cz;
      const z1 = z;
      const x2 = x1;
      const y2 = y1 * cx - z1 * sx;
      const z2 = y1 * sx + z1 * cx;
      return {
        x: x2 * cy + z2 * sy,
        y: y2,
        z: -x2 * sy + z2 * cy
      };
    }

    render(rotX, rotY, rotZ, scale) {
      const c = this.ctx;
      if (!c) return;

      const size = this.logicalSize;
      c.clearRect(0, 0, size, size);

      const cxScreen = size * 0.5;
      const cyScreen = size * 0.5;

      // Gravitational accretion halo around the 3D black hole ring
      const aura = c.createRadialGradient(cxScreen, cyScreen, size * 0.12, cxScreen, cyScreen, size * 0.48 * scale);
      aura.addColorStop(0, "rgba(0, 0, 0, 0.92)");
      aura.addColorStop(0.32, "rgba(251, 146, 60, 0.26)");
      aura.addColorStop(0.60, "rgba(234, 88, 12, 0.12)");
      aura.addColorStop(1, "rgba(0, 0, 0, 0)");
      c.fillStyle = aura;
      c.beginPath();
      c.arc(cxScreen, cyScreen, size * 0.48 * scale, 0, Math.PI * 2);
      c.fill();

      const t = performance.now() / 1000;

      // Subtle inward-spiraling accretion motes
      for (let i = 0; i < this.motes.length; i++) {
        const m = this.motes[i];
        const progress = (t * 0.45 * m.speed + i * 0.19) % 1;
        const dist = (0.44 - progress * 0.28) * size * scale;
        const a = m.angle + t * m.speed;
        const mx = cxScreen + Math.cos(a) * dist * 0.65;
        const my = cyScreen + Math.sin(a) * dist;
        c.save();
        c.globalAlpha = Math.sin(progress * Math.PI) * 0.72;
        c.fillStyle = m.hue;
        c.beginPath();
        c.arc(mx, my, m.size * scale, 0, Math.PI * 2);
        c.fill();
        c.restore();
      }

      const cosX = Math.cos(rotX), sinX = Math.sin(rotX);
      const cosY = Math.cos(rotY), sinY = Math.sin(rotY);
      const cosZ = Math.cos(rotZ), sinZ = Math.sin(rotZ);

      const camDist = 2.45;
      const fov = size * 1.15 * scale;

      const radialSegs = this.radialSegs;
      const prof = this.profile;
      const profLen = prof.length;

      const grid = new Array(radialSegs);
      for (let i = 0; i < radialSegs; i++) {
        const theta = (i / radialSegs) * Math.PI * 2;
        const cosT = Math.cos(theta);
        const sinT = Math.sin(theta);

        const ringRow = new Array(profLen);
        for (let j = 0; j < profLen; j++) {
          const p = prof[j];
          const pos = this.rotateVec(
            p.r * cosT, p.r * sinT, p.z,
            cosX, sinX, cosY, sinY, cosZ, sinZ
          );
          const nrm = this.rotateVec(
            p.nr * cosT, p.nr * sinT, p.nz,
            cosX, sinX, cosY, sinY, cosZ, sinZ
          );
          const invZ = fov / Math.max(0.4, camDist - pos.z);
          ringRow[j] = {
            x: pos.x,
            y: pos.y,
            z: pos.z,
            nx: nrm.x,
            ny: nrm.y,
            nz: nrm.z,
            sx: cxScreen + pos.x * invZ,
            sy: cyScreen - pos.y * invZ
          };
        }
        grid[i] = ringRow;
      }

      const quads = [];
      for (let i = 0; i < radialSegs; i++) {
        const iNext = (i + 1) % radialSegs;
        const rowA = grid[i];
        const rowB = grid[iNext];

        for (let j = 0; j < profLen; j++) {
          const jNext = (j + 1) % profLen;
          const v00 = rowA[j];
          const v10 = rowB[j];
          const v11 = rowB[jNext];
          const v01 = rowA[jNext];

          const qx = (v00.x + v10.x + v11.x + v01.x) * 0.25;
          const qy = (v00.y + v10.y + v11.y + v01.y) * 0.25;
          const qz = (v00.z + v10.z + v11.z + v01.z) * 0.25;

          let nx = (v00.nx + v10.nx + v11.nx + v01.nx) * 0.25;
          let ny = (v00.ny + v10.ny + v11.ny + v01.ny) * 0.25;
          let nz = (v00.nz + v10.nz + v11.nz + v01.nz) * 0.25;
          const nLen = Math.hypot(nx, ny, nz) || 1;
          nx /= nLen;
          ny /= nLen;
          nz /= nLen;

          const vx = -qx;
          const vy = -qy;
          const vz = camDist - qz;
          const vLen = Math.hypot(vx, vy, vz) || 1;
          const vnx = vx / vLen;
          const vny = vy / vLen;
          const vnz = vz / vLen;

          const ndotv = nx * vnx + ny * vny + nz * vnz;
          if (ndotv <= -0.06) continue;

          quads.push({
            v00, v10, v11, v01,
            z: qz,
            nx, ny, nz,
            vnx, vny, vnz,
            ndotv: Math.max(0, ndotv),
            theta: ((i + 0.5) / radialSegs) * Math.PI * 2,
            isInner: j >= 11 && j <= 21
          });
        }
      }

      quads.sort((a, b) => a.z - b.z);

      const kLen = Math.hypot(0.58, 0.72, 0.85);
      const kx = 0.58 / kLen, ky = 0.72 / kLen, kz = 0.85 / kLen;
      const fLen = Math.hypot(-0.75, -0.35, 0.55);
      const fx = -0.75 / fLen, fy = -0.35 / fLen, fz = 0.55 / fLen;

      c.lineJoin = "round";
      c.lineWidth = 0.22;

      const drawQuad = (item) => {
        const { nx, ny, nz, vnx, vny, vnz, ndotv, theta, isInner } = item;

        const diffKey = Math.max(0, nx * kx + ny * ky + nz * kz);
        const diffFill = Math.max(0, nx * fx + ny * fy + nz * fz);
        const fresnel = Math.pow(1 - ndotv, 2.2);

        let hx = kx + vnx, hy = ky + vny, hz = kz + vnz;
        const hLen = Math.hypot(hx, hy, hz) || 1;
        hx /= hLen; hy /= hLen; hz /= hLen;
        const specBroad = Math.pow(Math.max(0, nx * hx + ny * hy + nz * hz), 16);
        const specSharp = Math.pow(Math.max(0, nx * hx + ny * hy + nz * hz), 64);

        // Swirling relativistic accretion plasma along the 3D black hole ring
        const plasma = 0.5 + 0.5 * Math.sin(theta * 3.0 - t * 4.8);
        const doppler = 0.5 + 0.5 * Math.sin(theta - t * 2.2);
        const heat = Math.min(
          1,
          0.16 +
            (isInner ? 0.42 : 0.08) +
            fresnel * 0.58 +
            diffKey * 0.28 +
            diffFill * 0.14 +
            plasma * 0.22 +
            doppler * 0.16 +
            specBroad * 0.45
        );

        // Deep obsidian void transitioning into fiery orange-gold-white photon ring
        const r = Math.round(Math.min(255, 14 + 241 * Math.pow(heat, 0.82) + specSharp * 120));
        const g = Math.round(Math.min(255, 6 + 195 * Math.pow(heat, 1.55) + specSharp * 145));
        const b = Math.round(Math.min(255, 8 + 135 * Math.pow(heat, 2.9) + specSharp * 150));

        const color = `rgb(${r},${g},${b})`;
        c.fillStyle = color;
        c.strokeStyle = color;

        c.beginPath();
        c.moveTo(item.v00.sx, item.v00.sy);
        c.lineTo(item.v10.sx, item.v10.sy);
        c.lineTo(item.v11.sx, item.v11.sy);
        c.lineTo(item.v01.sx, item.v01.sy);
        c.closePath();
        c.fill();
        c.stroke();
      };

      // 1. Back half of the 3D black hole ring
      let splitIdx = 0;
      while (splitIdx < quads.length && quads[splitIdx].z < 0) {
        drawQuad(quads[splitIdx]);
        splitIdx += 1;
      }

      // 2. Pitch-black Event Horizon Core + glowing photon rim inside the ring hole (z = 0)
      const innerIdx = 17; // midpoint of inner bore in buildProfile()
      c.save();
      c.beginPath();
      for (let i = 0; i < radialSegs; i++) {
        const pt = grid[i][innerIdx];
        if (i === 0) c.moveTo(pt.sx, pt.sy);
        else c.lineTo(pt.sx, pt.sy);
      }
      c.closePath();
      c.fillStyle = "#000000";
      c.fill();
      c.strokeStyle = "rgba(255, 237, 213, 0.82)";
      c.lineWidth = Math.max(1.2, 2.4 * scale);
      c.stroke();
      c.restore();

      // 3. Front half of the 3D black hole ring
      for (let q = splitIdx; q < quads.length; q++) {
        drawQuad(quads[q]);
      }
    }
  }

  const ring3D = new Pure3DRingRenderer(ringCanvas);

  // =========================================================
  // Video-Synchronized Web Audio Engine (Always On)
  // =========================================================
  class SpaceAudioEngine {
    constructor() {
      this.ctx = null;
      this.masterGain = null;
      this.reverbSend = null;
      this.activeNodes = [];
      this.cueTimers = [];
      this.isPlaying = false;
      this.introStartPerf = 0;
      this.unlockBound = false;
      this.unlockHandler = null;
    }

    ensureContext() {
      if (!this.ctx) {
        const AudioCtx = window.AudioContext || window.webkitAudioContext;
        if (!AudioCtx) return null;
        try {
          this.ctx = new AudioCtx();
        } catch (_) {
          return null;
        }
      }
      if (this.ctx.state === "suspended") {
        this.ctx.resume().catch(() => {});
      }
      return this.ctx;
    }

    createSpaceImpulse(ctx, seconds, decay) {
      const rate = ctx.sampleRate;
      const length = Math.floor(rate * seconds);
      const impulse = ctx.createBuffer(2, length, rate);
      for (let ch = 0; ch < 2; ch++) {
        const data = impulse.getChannelData(ch);
        let prev = 0;
        for (let i = 0; i < length; i++) {
          const env = Math.pow(1 - i / length, decay);
          const white = Math.random() * 2 - 1;
          prev = prev * 0.68 + white * 0.32;
          data[i] = prev * env;
        }
      }
      return impulse;
    }

    createNoiseBuffer(ctx, durationSec) {
      const length = Math.max(1, Math.floor(ctx.sampleRate * durationSec));
      const buffer = ctx.createBuffer(1, length, ctx.sampleRate);
      const data = buffer.getChannelData(0);
      let last = 0;
      for (let i = 0; i < length; i++) {
        const white = Math.random() * 2 - 1;
        last = last * 0.65 + white * 0.35;
        data[i] = last;
      }
      return buffer;
    }

    clearCueTimers() {
      this.cueTimers.forEach((id) => clearTimeout(id));
      this.cueTimers = [];
    }

    playWhoosh(duration, freqStart, freqPeak, freqEnd, gainPeak) {
      if (!this.isPlaying || !this.ctx || !this.masterGain) return;
      const ctx = this.ctx;
      const now = ctx.currentTime;

      const src = ctx.createBufferSource();
      src.buffer = this.createNoiseBuffer(ctx, duration + 0.05);

      const filter = ctx.createBiquadFilter();
      filter.type = "bandpass";
      filter.Q.value = 1.6;
      filter.frequency.setValueAtTime(freqStart, now);
      filter.frequency.exponentialRampToValueAtTime(freqPeak, now + duration * 0.42);
      filter.frequency.exponentialRampToValueAtTime(freqEnd, now + duration);

      const g = ctx.createGain();
      g.gain.setValueAtTime(0.0001, now);
      g.gain.linearRampToValueAtTime(gainPeak, now + duration * 0.35);
      g.gain.exponentialRampToValueAtTime(0.0001, now + duration);

      src.connect(filter);
      filter.connect(g);
      g.connect(this.masterGain);
      if (this.reverbSend) g.connect(this.reverbSend);

      src.start(now);
      src.stop(now + duration + 0.04);
    }

    playPitchGlide(freqStart, freqEnd, duration, gainPeak, type = "sine") {
      if (!this.isPlaying || !this.ctx || !this.masterGain) return;
      const ctx = this.ctx;
      const now = ctx.currentTime;

      const osc = ctx.createOscillator();
      osc.type = type;
      osc.frequency.setValueAtTime(freqStart, now);
      osc.frequency.exponentialRampToValueAtTime(freqEnd, now + duration);

      const g = ctx.createGain();
      g.gain.setValueAtTime(0.0001, now);
      g.gain.linearRampToValueAtTime(gainPeak, now + 0.025);
      g.gain.exponentialRampToValueAtTime(0.0001, now + duration);

      osc.connect(g);
      g.connect(this.masterGain);
      if (this.reverbSend) g.connect(this.reverbSend);

      osc.start(now);
      osc.stop(now + duration + 0.04);
    }

    playWakePop() {
      if (!this.isPlaying || !this.ctx || !this.masterGain) return;
      const ctx = this.ctx;
      const now = ctx.currentTime;

      // Playful pop-boing impact + wake chime (matching video 00:01-00:03)
      const pop = ctx.createOscillator();
      pop.type = "sine";
      pop.frequency.setValueAtTime(195, now);
      pop.frequency.exponentialRampToValueAtTime(520, now + 0.09);
      pop.frequency.exponentialRampToValueAtTime(640, now + 0.22);

      const popGain = ctx.createGain();
      popGain.gain.setValueAtTime(0.0001, now);
      popGain.gain.linearRampToValueAtTime(0.28, now + 0.015);
      popGain.gain.exponentialRampToValueAtTime(0.0001, now + 0.28);

      pop.connect(popGain);
      popGain.connect(this.masterGain);
      if (this.reverbSend) popGain.connect(this.reverbSend);
      pop.start(now);
      pop.stop(now + 0.3);

      this.playChime(880, 0.9, 0.14);
      this.playChime(1318.5, 1.0, 0.09);
    }

    playChime(freq, duration = 1.1, gainPeak = 0.10) {
      if (!this.isPlaying || !this.ctx || !this.masterGain) return;
      const ctx = this.ctx;
      const now = ctx.currentTime;

      const osc1 = ctx.createOscillator();
      osc1.type = "sine";
      osc1.frequency.setValueAtTime(freq, now);

      const osc2 = ctx.createOscillator();
      osc2.type = "triangle";
      osc2.frequency.setValueAtTime(freq * 2, now);
      const hGain = ctx.createGain();
      hGain.gain.value = 0.16;

      const g = ctx.createGain();
      g.gain.setValueAtTime(0.0001, now);
      g.gain.linearRampToValueAtTime(gainPeak, now + 0.018);
      g.gain.exponentialRampToValueAtTime(0.0001, now + duration);

      osc1.connect(g);
      osc2.connect(hGain);
      hGain.connect(g);
      g.connect(this.masterGain);
      if (this.reverbSend) g.connect(this.reverbSend);

      osc1.start(now);
      osc2.start(now);
      osc1.stop(now + duration + 0.04);
      osc2.stop(now + duration + 0.04);
    }

    scheduleCue(targetMs, elapsedMs, fn) {
      const delay = targetMs - elapsedMs;
      if (delay < -120) return;
      const id = window.setTimeout(() => {
        if (this.isPlaying) fn();
      }, Math.max(0, delay));
      this.cueTimers.push(id);
    }

    showAudioHint(visible) {
      if (!audioHint) return;
      if (visible) audioHint.classList.remove("is-hidden");
      else audioHint.classList.add("is-hidden");
    }

    start(introStartPerf, fromUserGesture = false) {
      this.introStartPerf = introStartPerf;
      this.stop(0.05);

      const ctx = this.ensureContext();
      if (!ctx) return false;

      if (ctx.state === "suspended" && !fromUserGesture) {
        this.bindAutoUnlock();
        this.showAudioHint(true);
        ctx.resume().then(() => {
          if (ctx.state === "running") {
            this.showAudioHint(false);
            if (introActive && !this.isPlaying) {
              this.beginPlayback(this.introStartPerf);
            }
          }
        }).catch(() => {});
        return true; // pending unlock; playback starts on first gesture
      }

      if (fromUserGesture && ctx.state === "suspended") {
        ctx.resume().catch(() => {});
      }

      this.showAudioHint(false);
      this.beginPlayback(introStartPerf);
      return true;
    }

    beginPlayback(introStartPerf) {
      const ctx = this.ctx;
      if (!ctx || this.isPlaying) return;

      this.isPlaying = true;
      const now = ctx.currentTime;
      const elapsedMs = Math.max(0, performance.now() - introStartPerf);

      const master = ctx.createGain();
      master.gain.setValueAtTime(0.0001, now);
      master.gain.exponentialRampToValueAtTime(0.58, now + 0.18);
      master.connect(ctx.destination);
      this.masterGain = master;

      const convolver = ctx.createConvolver();
      convolver.buffer = this.createSpaceImpulse(ctx, 2.8, 2.4);
      const reverbGain = ctx.createGain();
      reverbGain.gain.value = 0.45;
      convolver.connect(reverbGain);
      reverbGain.connect(master);
      this.reverbSend = convolver;

      // Subtle warm space pad bed
      const padFilter = ctx.createBiquadFilter();
      padFilter.type = "lowpass";
      padFilter.frequency.setValueAtTime(420, now);

      const padBus = ctx.createGain();
      padBus.gain.setValueAtTime(0.0001, now);
      padBus.gain.exponentialRampToValueAtTime(0.18, now + 1.0);
      padFilter.connect(padBus);
      padBus.connect(master);
      padBus.connect(convolver);

      [
        { freq: 55.00, type: "triangle", gain: 0.34 },
        { freq: 110.00, type: "sine", gain: 0.24 },
        { freq: 164.81, type: "sine", gain: 0.16 },
        { freq: 220.00, type: "sine", gain: 0.12 }
      ].forEach((v) => {
        const osc = ctx.createOscillator();
        const g = ctx.createGain();
        osc.type = v.type;
        osc.frequency.setValueAtTime(v.freq, now);
        g.gain.value = v.gain;
        osc.connect(g);
        g.connect(padFilter);
        osc.start(now);
        this.activeNodes.push(osc, g);
      });

      this.activeNodes.push(padFilter, padBus, convolver, reverbGain, master);

      // Synchronized sound cues matching intro video & choreography
      this.scheduleCue(40, elapsedMs, () => this.playWhoosh(0.55, 190, 880, 420, 0.14));
      this.scheduleCue(420, elapsedMs, () => this.playPitchGlide(820, 340, 0.46, 0.14, "sine"));
      this.scheduleCue(920, elapsedMs, () => this.playWakePop());
      this.scheduleCue(1520, elapsedMs, () => {
        this.playChime(740, 0.45, 0.09);
        this.playPitchGlide(520, 880, 0.14, 0.08, "sine");
      });
      this.scheduleCue(2220, elapsedMs, () => this.playPitchGlide(580, 760, 0.12, 0.06, "sine"));

      // 3.0s - 5.0s: Glide whoosh + sparkling ascending chimes for "TerraVise"
      this.scheduleCue(3000, elapsedMs, () => this.playWhoosh(0.85, 280, 1180, 340, 0.15));
      const wordChimes = [440, 493.88, 523.25, 587.33, 659.25, 783.99, 880, 987.77, 1318.51];
      wordChimes.forEach((freq, idx) => {
        this.scheduleCue(3260 + idx * 130, elapsedMs, () => this.playChime(freq, 1.05, 0.10));
      });

      // 6.2s: Wordmark vanishes from the end & emoji turns upright to sleep
      this.scheduleCue(6200, elapsedMs, () => {
        this.playWhoosh(0.85, 980, 560, 210, 0.14);
        this.playPitchGlide(540, 300, 0.4, 0.06, "sine");
      });

      // 7.45s: Circle spins anti-clockwise & shrinks to form the 3D ring
      this.scheduleCue(7450, elapsedMs, () => {
        this.playWhoosh(0.95, 260, 920, 420, 0.14);
        this.playChime(659.25, 1.1, 0.075);
      });

      // 8.42s: 3D Metallic ring forms & sweeps + aerodynamic wind + shimmer chord
      this.scheduleCue(8420, elapsedMs, () => {
        this.playWhoosh(1.45, 160, 1480, 290, 0.25);
        this.playChime(440, 2.1, 0.11);
        this.playChime(659.25, 2.2, 0.09);
        this.playChime(880, 2.3, 0.07);
      });

      // 10.8s: Reverse 3D ring wipe wind whoosh
      this.scheduleCue(10800, elapsedMs, () => {
        this.playWhoosh(1.05, 220, 1180, 180, 0.23);
        this.playChime(523.25, 1.3, 0.075);
      });
    }

    bindAutoUnlock() {
      if (this.unlockBound) return;
      this.unlockBound = true;

      const onGesture = () => {
        // (handler reference kept on the instance so stop() can unbind)
        if (!this.ctx) this.ensureContext();
        if (!this.ctx) return;

        this.ctx.resume().then(() => {
          this.showAudioHint(false);
          if (this.ctx.state === "running") {
            this.unbindAutoUnlock();
          }
          if (introActive && !this.isPlaying) {
            this.beginPlayback(this.introStartPerf);
          }
        }).catch(() => {});
      };

      this.unlockHandler = onGesture;
      window.addEventListener("pointerdown", onGesture, true);
      window.addEventListener("mousedown", onGesture, true);
      window.addEventListener("keydown", onGesture, true);
      window.addEventListener("touchstart", onGesture, true);
    }

    unbindAutoUnlock() {
      if (!this.unlockHandler) return;
      window.removeEventListener("pointerdown", this.unlockHandler, true);
      window.removeEventListener("mousedown", this.unlockHandler, true);
      window.removeEventListener("keydown", this.unlockHandler, true);
      window.removeEventListener("touchstart", this.unlockHandler, true);
      this.unlockHandler = null;
      this.unlockBound = false;
    }

    stop(fadeSeconds = 0.45) {
      this.clearCueTimers();
      this.unbindAutoUnlock();
      this.showAudioHint(false);

      if (!this.isPlaying || !this.ctx) {
        this.isPlaying = false;
        return;
      }

      this.isPlaying = false;
      const ctx = this.ctx;
      const now = ctx.currentTime;
      const nodesToCleanup = this.activeNodes.slice();
      this.activeNodes = [];

      if (this.masterGain) {
        try {
          this.masterGain.gain.cancelScheduledValues(now);
          this.masterGain.gain.setValueAtTime(Math.max(this.masterGain.gain.value, 0.0001), now);
          this.masterGain.gain.exponentialRampToValueAtTime(0.0001, now + fadeSeconds);
        } catch (_) {}
      }

      window.setTimeout(() => {
        nodesToCleanup.forEach((node) => {
          try {
            if (typeof node.stop === "function") node.stop();
          } catch (_) {}
          try {
            node.disconnect();
          } catch (_) {}
        });
      }, Math.ceil(fadeSeconds * 1000) + 60);

      this.masterGain = null;
      this.reverbSend = null;
    }
  }

  const spaceAudio = new SpaceAudioEngine();

  // =========================================================
  // Phase 4: Aerodynamic Wind Wake + Pure 3D Ring Sweep
  // =========================================================
  class WindWakeEffect {
    constructor(targetCanvas) {
      this.canvas = targetCanvas;
      this.ctx = targetCanvas ? targetCanvas.getContext("2d") : null;
      this.width = window.innerWidth;
      this.height = window.innerHeight;
      this.particles = [];
      this.prevX = null;
      this.lastTime = null;
      this.smoothSpeed = 0;
      this.wakeDir = 1;
      this.resize();
    }

    resize() {
      if (!this.canvas || !this.ctx) return;
      const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
      this.width = window.innerWidth;
      this.height = window.innerHeight;
      this.canvas.width = Math.floor(this.width * dpr);
      this.canvas.height = Math.floor(this.height * dpr);
      this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }

    clear() {
      this.particles = [];
      this.prevX = null;
      this.lastTime = null;
      this.smoothSpeed = 0;
      if (this.ctx) {
        this.ctx.clearRect(0, 0, this.width, this.height);
      }
    }

    updateAndDraw(now, ringX, centerY, ringSize, globalOpacity) {
      const c = this.ctx;
      if (!c) return;

      const dt = this.lastTime ? Math.min(0.05, Math.max(0.004, (now - this.lastTime) / 1000)) : 0.016;
      this.lastTime = now;

      let instSpeed = 0;
      if (this.prevX !== null) {
        const dx = ringX - this.prevX;
        const vx = dx / dt;
        instSpeed = Math.min(1, Math.abs(vx) / 1100);
        if (Math.abs(dx) > 0.35) {
          this.wakeDir = dx > 0 ? 1 : -1;
        }
      }
      this.prevX = ringX;

      this.smoothSpeed += (instSpeed - this.smoothSpeed) * Math.min(1, dt * 11);
      const speed = this.smoothSpeed;
      const dir = this.wakeDir;
      const t = now / 1000;

      c.clearRect(0, 0, this.width, this.height);

      // Emit fine wind-streak particles from the ring's wake while moving
      if (speed > 0.14 && globalOpacity > 0.1) {
        const spawnCount = speed > 0.45 ? 3 : 2;
        for (let i = 0; i < spawnCount; i++) {
          const spreadY = (Math.random() - 0.5) * ringSize * 0.56;
          this.particles.push({
            x: ringX - dir * (ringSize * 0.12 + Math.random() * 14),
            y: centerY + spreadY,
            vx: -dir * (160 + Math.random() * 260) * (0.55 + speed * 0.65),
            vy: (Math.random() - 0.5) * 34 + (spreadY > 0 ? 10 : -10),
            len: 16 + Math.random() * 34 * speed,
            life: 0,
            maxLife: 0.24 + Math.random() * 0.22,
            alpha: (0.28 + Math.random() * 0.42) * globalOpacity,
            width: 0.9 + Math.random() * 1.2
          });
        }
      }

      // Draw curved aerodynamic wind wake ribbons trailing behind the 3D ring
      const ribbonStrength = Math.min(1, speed * 1.28) * globalOpacity;
      if (ribbonStrength > 0.02) {
        const ribbons = [
          { yFrac: -0.21, curl: -18, len: 175, width: 1.5, alpha: 0.54 },
          { yFrac: -0.07, curl: 11,  len: 230, width: 2.1, alpha: 0.70 },
          { yFrac: 0.11,  curl: -13, len: 245, width: 2.3, alpha: 0.76 },
          { yFrac: 0.24,  curl: 22,  len: 185, width: 1.6, alpha: 0.58 }
        ];

        c.save();
        c.lineCap = "round";

        for (let i = 0; i < ribbons.length; i++) {
          const rb = ribbons[i];
          const tailLen = rb.len * (0.38 + 0.62 * ribbonStrength);
          const startX = ringX - dir * (ringSize * 0.10);
          const startY = centerY + rb.yFrac * ringSize;
          const endX = startX - dir * tailLen;
          const wave = Math.sin(t * 9.5 + i * 1.7) * 6 * ribbonStrength;
          const endY = startY + rb.curl * 0.55 + wave;

          const cp1x = startX - dir * tailLen * 0.34;
          const cp1y = startY + rb.curl * 0.95 - wave * 0.5;
          const cp2x = startX - dir * tailLen * 0.72;
          const cp2y = startY - rb.curl * 0.35 + wave * 0.7;

          const grad = c.createLinearGradient(startX, startY, endX, endY);
          const peakAlpha = rb.alpha * ribbonStrength;
          grad.addColorStop(0, `rgba(240, 249, 255, ${(peakAlpha * 0.95).toFixed(3)})`);
          grad.addColorStop(0.32, `rgba(147, 197, 253, ${(peakAlpha * 0.58).toFixed(3)})`);
          grad.addColorStop(1, "rgba(147, 197, 253, 0)");

          // Soft outer air glow
          c.strokeStyle = grad;
          c.lineWidth = rb.width * 2.5;
          c.globalAlpha = 0.32;
          c.beginPath();
          c.moveTo(startX, startY);
          c.bezierCurveTo(cp1x, cp1y, cp2x, cp2y, endX, endY);
          c.stroke();

          // Crisp wind core line
          c.lineWidth = rb.width;
          c.globalAlpha = 1;
          c.beginPath();
          c.moveTo(startX, startY);
          c.bezierCurveTo(cp1x, cp1y, cp2x, cp2y, endX, endY);
          c.stroke();
        }
        c.restore();
      }

      // Update & draw wind-streak particles
      if (this.particles.length > 0) {
        c.save();
        c.lineCap = "round";
        const nextParticles = [];
        for (let i = 0; i < this.particles.length; i++) {
          const p = this.particles[i];
          p.life += dt;
          if (p.life >= p.maxLife) continue;

          p.x += p.vx * dt;
          p.y += p.vy * dt;
          p.vx *= 0.96;

          const lifeRatio = 1 - p.life / p.maxLife;
          const a = p.alpha * lifeRatio;
          const tailX = p.x - (p.vx >= 0 ? 1 : -1) * p.len * lifeRatio;

          const pGrad = c.createLinearGradient(p.x, p.y, tailX, p.y);
          pGrad.addColorStop(0, `rgba(224, 242, 254, ${a.toFixed(3)})`);
          pGrad.addColorStop(1, "rgba(147, 197, 253, 0)");

          c.strokeStyle = pGrad;
          c.lineWidth = p.width;
          c.beginPath();
          c.moveTo(p.x, p.y);
          c.lineTo(tailX, p.y - p.vy * 0.04);
          c.stroke();

          nextParticles.push(p);
        }
        this.particles = nextParticles;
        c.restore();
      }
    }
  }

  const windWake = new WindWakeEffect(windCanvas);
  let ringRafId = null;

  function easeInOutCubic(t) {
    return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
  }

  function stopRingSweep() {
    if (ringRafId !== null) {
      cancelAnimationFrame(ringRafId);
      ringRafId = null;
    }
    windWake.clear();
    ring3D.clear();
    if (ringCanvas) {
      ringCanvas.style.opacity = "0";
      ringCanvas.style.transform = "translate3d(-9999px, -9999px, 0)";
    }
  }

  function startRingSweep() {
    if (!taglineStage || !taglineWrap || !ringCanvas) return;
    stopRingSweep();
    taglineStage.classList.add("is-visible");
    ring3D.resize();
    windWake.resize();

    const startTime = performance.now();
    const sweepRevealMs = 1550; // 8.42s -> 9.97s
    const holdMs = 750;         // 9.97s -> 10.72s
    const sweepWipeMs = 1150;   // 10.72s -> 11.87s
    const fadeOutMs = 450;      // 11.87s -> 12.32s
    const totalMs = sweepRevealMs + holdMs + sweepWipeMs + fadeOutMs;

    // Tagline is centred and static during the sweep: read its rect once
    // (refreshing only if the viewport size changes) instead of forcing
    // layout on every animation frame.
    let wrapRect = taglineWrap.getBoundingClientRect();
    let rectViewportWidth = window.innerWidth;
    let rectViewportHeight = window.innerHeight;

    function tick(now) {
      if (!introActive) return;
      const elapsed = Math.max(0, now - startTime);

      if (window.innerWidth !== rectViewportWidth || window.innerHeight !== rectViewportHeight) {
        rectViewportWidth = window.innerWidth;
        rectViewportHeight = window.innerHeight;
        wrapRect = taglineWrap.getBoundingClientRect();
      }
      const ringSize = ring3D.logicalSize || 210;
      const leftEdge = wrapRect.left - Math.max(48, ringSize * 0.25);
      const rightEdge = Math.min(
        window.innerWidth - ringSize * 0.34,
        wrapRect.right + Math.max(92, ringSize * 0.50)
      );
      const centerY = wrapRect.top + wrapRect.height / 2;

      let ringX = leftEdge;
      let clipRightPx = wrapRect.width;
      let opacity = 1;
      let scale = 1;
      let rotX = 0.22;
      let rotY = -1.04;
      let rotZ = 0;

      if (elapsed <= sweepRevealMs) {
        const formP = Math.min(1, elapsed / 260);
        const sweepP = elapsed <= 180 ? 0 : easeInOutCubic((elapsed - 180) / (sweepRevealMs - 180));
        ringX = leftEdge + (rightEdge - leftEdge) * sweepP;
        clipRightPx = Math.max(0, wrapRect.right - ringX);
        opacity = formP;
        scale = 0.56 + 0.44 * easeInOutCubic(formP);
        rotY = -1.50 + 0.54 * easeInOutCubic(formP) - 0.14 * sweepP;
        rotX = 0.14 + 0.08 * Math.sin(sweepP * Math.PI);
        rotZ = -0.35 * (1 - formP) + sweepP * 0.45;
      } else if (elapsed <= sweepRevealMs + holdMs) {
        const p = (elapsed - sweepRevealMs) / holdMs;
        ringX = rightEdge;
        clipRightPx = 0;
        opacity = 1;
        scale = 1;
        rotY = -1.10 + 0.16 * Math.sin(p * Math.PI);
        rotX = 0.20 + 0.05 * Math.cos(p * Math.PI);
        rotZ = 0.45 + p * 0.18;
      } else if (elapsed <= sweepRevealMs + holdMs + sweepWipeMs) {
        const p = easeInOutCubic((elapsed - sweepRevealMs - holdMs) / sweepWipeMs);
        ringX = rightEdge - (rightEdge - (leftEdge - 20)) * p;
        clipRightPx = Math.max(0, Math.min(wrapRect.width, wrapRect.right - ringX));
        opacity = 1;
        scale = 1;
        rotY = -1.10 + 0.26 * p;
        rotX = 0.20 - 0.08 * Math.sin(p * Math.PI);
        rotZ = 0.63 - p * 0.55;
      } else {
        const p = Math.min(1, (elapsed - sweepRevealMs - holdMs - sweepWipeMs) / fadeOutMs);
        ringX = leftEdge - 20;
        clipRightPx = wrapRect.width;
        opacity = 1 - p;
        scale = 1 - 0.28 * p;
        rotY = -0.84 + 0.2 * p;
      }

      taglineWrap.style.clipPath = `inset(0 ${clipRightPx.toFixed(1)}px 0 0)`;

      const tx = ringX - ringSize / 2;
      const ty = centerY - ringSize / 2;
      ringCanvas.style.transform = `translate3d(${tx.toFixed(1)}px, ${ty.toFixed(1)}px, 0)`;
      ringCanvas.style.opacity = opacity.toFixed(3);

      ring3D.render(rotX, rotY, rotZ, scale);
      windWake.updateAndDraw(now, ringX, centerY, ringSize, opacity);

      if (elapsed < totalMs) {
        ringRafId = requestAnimationFrame(tick);
      } else {
        stopRingSweep();
      }
    }

    ringRafId = requestAnimationFrame(tick);
  }

  // =========================================================
  // Choreography Timeline (~12.4 seconds)
  // =========================================================
  let phaseTimers = [];
  let doneTimer = null;
  let introActive = false;
  let soundEnabled = false;
  let sequenceStartPerf = 0;
  let previousBodyOverflow = "";

  function clearPhaseTimers() {
    phaseTimers.forEach((id) => clearTimeout(id));
    phaseTimers = [];
    if (doneTimer !== null) {
      clearTimeout(doneTimer);
      doneTimer = null;
    }
  }

  function schedulePhase(delayMs, fn) {
    const id = window.setTimeout(fn, delayMs);
    phaseTimers.push(id);
  }

  function updateLockupCenterOffset() {
    if (!brandLockup || !wordmark) return;
    const style = window.getComputedStyle(brandLockup);
    const gap = parseFloat(style.columnGap || style.gap || "20") || 20;
    const wordmarkWidth = wordmark.offsetWidth;
    const offset = (wordmarkWidth + gap) / 2;
    brandLockup.style.setProperty("--lockup-offset", `${offset.toFixed(1)}px`);
  }

  function resetChoreographyClasses() {
    stopRingSweep();
    overlay.classList.remove("is-ended", "is-done");
    if (orbitalEmblem) {
      orbitalEmblem.classList.remove("phase-emblem-in", "phase-arc-morph");
      orbitalEmblem.style.removeProperty("--morph-shift-x");
    }
    if (brandLockup) brandLockup.classList.remove("phase-wordmark", "phase-title-vanish");
    if (taglineStage) taglineStage.classList.remove("is-visible");
    if (taglineWrap) taglineWrap.style.clipPath = "inset(0 100% 0 0)";

    if (skipBtn) skipBtn.classList.remove("is-hidden");
    if (replayBtn) replayBtn.classList.add("is-hidden");

    void overlay.offsetWidth;
  }

  function finishIntro() {
    if (!introActive) return;
    introActive = false;
    markIntroSeen();
    clearPhaseTimers();
    stopRingSweep();
    stopSpaceCanvas();

    spaceAudio.showAudioHint(false);
    spaceAudio.stop(0.45);
    document.body.style.overflow = previousBodyOverflow;
    if (appRoot) appRoot.inert = false;
    if (overlay.contains(document.activeElement)) {
      const askInput = appRoot && appRoot.querySelector("#ask-input");
      if (askInput) askInput.focus({ preventScroll: true });
    }
    soundEnabled = false;
    if (soundBtn) {
      soundBtn.textContent = "Enable Sound";
      soundBtn.setAttribute("aria-pressed", "false");
    }
    overlay.classList.add("is-ended");
    if (taglineWrap) taglineWrap.style.clipPath = "inset(0 100% 0 0)";

    if (skipBtn) skipBtn.classList.add("is-hidden");
    if (replayBtn) replayBtn.classList.remove("is-hidden");

    doneTimer = window.setTimeout(() => {
      doneTimer = null;
      if (!introActive) {
        overlay.classList.add("is-done");
      }
    }, 520);
  }

  function startArcToRingMorph() {
    if (!taglineWrap || !orbitalEmblem) return;
    const wrapRect = taglineWrap.getBoundingClientRect();
    const ringSize = ring3D.logicalSize || 210;
    const targetX = wrapRect.left - Math.max(48, ringSize * 0.25);
    const embRect = orbitalEmblem.getBoundingClientRect();
    const embCenterX = embRect.left + embRect.width / 2;
    const shiftX = targetX - embCenterX;
    orbitalEmblem.style.setProperty("--morph-shift-x", `${shiftX.toFixed(1)}px`);
    orbitalEmblem.classList.add("phase-arc-morph");
  }

  function startIntroSequence(fromUserGesture = false) {
    if (introActive) return;
    clearPhaseTimers();
    if (!fromUserGesture && hasSeenIntro()) {
      // Already seen: skip straight to the workspace, replay stays available.
      introActive = false;
      stopRingSweep();
      stopSpaceCanvas();
      if (appRoot) appRoot.inert = false;
      document.body.style.overflow = previousBodyOverflow;
      overlay.classList.add("is-ended", "is-done");
      showReplayButton();
      return;
    }
    if (reducedMotionQuery.matches) {
      introActive = false;
      markIntroSeen();
      stopRingSweep();
      stopSpaceCanvas();
      if (appRoot) appRoot.inert = false;
      document.body.style.overflow = previousBodyOverflow;
      overlay.classList.add("is-ended", "is-done");
      showReplayButton();
      return;
    }

    introActive = true;
    previousBodyOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    if (appRoot) appRoot.inert = true;

    resetChoreographyClasses();
    resizeCanvas();
    ring3D.resize();
    windWake.resize();
    startSpaceCanvas();
    updateLockupCenterOffset();
    if (skipBtn) skipBtn.focus({ preventScroll: true });

    sequenceStartPerf = performance.now();
    if (soundEnabled) {
      soundEnabled = spaceAudio.start(sequenceStartPerf, fromUserGesture);
    } else {
      spaceAudio.stop(0.05);
      spaceAudio.showAudioHint(false);
    }

    requestAnimationFrame(() => {
      if (!introActive) return;
      updateLockupCenterOffset();

      // 0.0s - 3.0s: Rocket drops satellite -> hits sleeping circle -> wakes up & turns toward title
      if (orbitalEmblem) orbitalEmblem.classList.add("phase-emblem-in");

      // 3.0s - 6.2s: Glide left while "TerraVise" reveals; emoji watches title & blinks realistically
      schedulePhase(3000, () => {
        if (brandLockup) brandLockup.classList.add("phase-wordmark");
      });

      // 6.2s - 7.45s: Title vanishes from the end while emoji turns upright & goes back to sleep
      schedulePhase(6200, () => {
        if (brandLockup) brandLockup.classList.add("phase-title-vanish");
      });

      // 7.45s - 8.45s: Eyes disappear, circle spins anti-clockwise & shrinks toward ring start
      schedulePhase(7450, () => {
        startArcToRingMorph();
      });

      // 8.42s - 12.4s: Pure 3D silver ring forms from the arc, sweeps right, holds, wipes back, and fades
      schedulePhase(8420, () => {
        startRingSweep();
      });

      // End cleanly at 12.4s
      schedulePhase(12400, () => {
        finishIntro();
      });
    });
  }

  // =========================================================
  // Event Listeners
  // =========================================================
  if (skipBtn) {
    skipBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      finishIntro();
    });
  }

  if (replayBtn) {
    replayBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      startIntroSequence(true);
    });
  }

  if (soundBtn) {
    soundBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      if (!introActive) {
        soundEnabled = false;
        spaceAudio.stop(0.05);
        soundBtn.textContent = "Enable Sound";
        soundBtn.setAttribute("aria-pressed", "false");
        return;
      }
      if (soundEnabled) {
        soundEnabled = false;
        spaceAudio.stop(0.18);
      } else {
        soundEnabled = spaceAudio.start(sequenceStartPerf, true);
      }
      soundBtn.textContent = soundEnabled ? "Mute Sound" : "Enable Sound";
      soundBtn.setAttribute("aria-pressed", String(soundEnabled));
    });
  }

  // Older Safari exposes addListener instead of addEventListener here.
  const onReducedMotionChange = (event) => {
    if (event.matches && introActive) finishIntro();
  };
  if (typeof reducedMotionQuery.addEventListener === "function") {
    reducedMotionQuery.addEventListener("change", onReducedMotionChange);
  } else if (typeof reducedMotionQuery.addListener === "function") {
    reducedMotionQuery.addListener(onReducedMotionChange);
  }

  window.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && introActive) finishIntro();
  });

  let resizeRafId = null;
  window.addEventListener("resize", () => {
    if (!introActive || resizeRafId !== null) return;
    resizeRafId = requestAnimationFrame(() => {
      resizeRafId = null;
      if (!introActive) return;
      resizeCanvas();
      ring3D.resize();
      windWake.resize();
      updateLockupCenterOffset();
    });
  });

  document.addEventListener("visibilitychange", () => {
    if (document.hidden) {
      stopSpaceCanvas();
    } else if (introActive && !reducedMotionQuery.matches) {
      startSpaceCanvas();
    }
  });

  // Auto-play on initial load
  startIntroSequence();
})();
