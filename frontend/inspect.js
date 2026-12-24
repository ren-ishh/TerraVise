// Display coordinates are transient. A review always uses zero-based pixels on
// the exported evidence raster, including when viewing a registered overlap.
const clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x));
async function bitmap(src) {
  const img = new Image();
  img.src = src;
  await img.decode();
  return img;
}

function crop(input, trace, alignment, index) {
  if (alignment) return [alignment[index ? "b" : "a"], alignment.grid];
  const size = [input.width, input.height];
  return [trace.region?.source_xyxy || [0, 0, ...size], size];
}

function plot(ctx, points, left, top, sx, sy, radius) {
  ctx.font = `600 ${radius}px Inter, sans-serif`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  points.forEach(({ x, y }, i) => {
    const px = left + (x + 0.5) * sx,
      py = top + (y + 0.5) * sy;
    ctx.beginPath();
    ctx.arc(px, py, radius, 0, Math.PI * 2);
    ctx.lineWidth = 1.8;
    ctx.fillStyle = "#ffcb72";
    ctx.strokeStyle = "#21190f";
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "#21190f";
    ctx.fillText(String(i + 1), px, py + 0.5, 1.7 * radius);
  });
}

export async function inspect({ turn, dialog, modal, download, icon, save }) {
  const { data, inputs } = turn;
  const pair = inputs.length === 2;
  const layers = await Promise.all([
    bitmap(data.evidence_image),
    ...inputs.map((a) => bitmap(a.src)),
  ]);
  const W = layers[0].naturalWidth,
    H = layers[0].naturalHeight;
  const labels = pair ? ["Result", "Image A", "Image B"] : ["Result", "Input"];
  const points = data.review?.points.slice() || [],
    redo = [];
  const tool = (key, title, html) =>
    `<button type="button" data-tool="${key}" aria-label="${title}" title="${title}">${html}</button>`;
  modal(
    "Inspect evidence",
    `
    <div class="inspect-controls">
      <div class="inspect-layers" role="group" aria-label="Image layer">
        ${labels.map((text, i) => tool(i, text, text)).join("")}
      </div>
      <div class="inspect-zoom">
        ${tool("out", "Zoom out", "−")}${tool("fit", "Fit image", "1×")}${tool("in", "Zoom in", "+")}
      </div>
    </div>
    <div class="inspect-stage">
      <canvas tabindex="0" aria-label="Evidence. Use arrow keys to move the crosshair and Enter to place a marker in Count mode."></canvas>
      <span class="inspect-coords"></span>
    </div>
    <label class="inspect-blend">${pair ? "B" : "Input"}<input type="range" min="0" max="100" value="100" aria-label="Result opacity">Result</label>
    <div class="inspect-controls">
      <div class="inspect-tools">
        ${tool("mark", "Count objects", icon("map-pin") + "Count")}
        ${tool("undo", "Undo marker", icon("undo-2"))}
        ${tool("redo", "Redo marker", icon("undo-2"))}
        <output aria-live="polite"></output>
      </div>
      <div class="inspect-end">
        ${tool("export", "Download marked PNG", icon("download") + "PNG")}
        ${tool("apply", "Apply review", "Done")}
      </div>
    </div>
    <p class="inspect-hint"></p>`,
    "inspector",
  );
  const get = (s) => dialog.querySelector(s);
  const button = (id) => get(`[data-tool="${id}"]`);
  const canvas = get("canvas"),
    ctx = canvas.getContext("2d"),
    blend = get("input");
  const label = get(".inspect-coords"),
    hint = get(".inspect-hint");
  const box = canvas.parentElement;
  let zoom = 1,
    panX = 0,
    panY = 0,
    marking = data.trace.task_detected === "manual_count",
    opacity = 1,
    base = pair ? 2 : 1;
  let width,
    height,
    scale,
    left,
    top,
    keyboard = false;
  let cursor = { x: Math.floor(W / 2), y: Math.floor(H / 2) };
  const pointers = new Map();
  let start = null;
  function paint() {
    scale = Math.min(width / W, height / H) * zoom;
    const boundX = Math.max(0, (scale * W - width) / 2),
      boundY = Math.max(0, (scale * H - height) / 2);
    panX = clamp(panX, -boundX, boundX);
    panY = clamp(panY, -boundY, boundY);
    left = (width - W * scale) / 2 + panX;
    top = (height - H * scale) / 2 + panY;
    ctx.clearRect(0, 0, width, height);
    ctx.imageSmoothingEnabled = scale < 3;
    if (opacity < 1) {
      const img = layers[base];
      const [[x, y, r, b], [w, h]] = crop(
        inputs[base - 1],
        data.trace,
        data.alignment,
        base - 1,
      );
      const sx = img.naturalWidth / w,
        sy = img.naturalHeight / h;
      ctx.drawImage(
        img,
        x * sx,
        y * sy,
        (r - x) * sx,
        (b - y) * sy,
        left,
        top,
        W * scale,
        H * scale,
      );
    }
    ctx.globalAlpha = opacity;
    ctx.drawImage(layers[0], left, top, W * scale, H * scale);
    ctx.globalAlpha = 1;
    plot(ctx, points, left, top, scale, scale, 11);
    if (keyboard) {
      const x = left + (cursor.x + 0.5) * scale,
        y = top + (cursor.y + 0.5) * scale;
      ctx.beginPath();
      ctx.moveTo(x - 12, y);
      ctx.lineTo(x + 12, y);
      ctx.moveTo(x, y - 12);
      ctx.lineTo(x, y + 12);
      ctx.strokeStyle = "#001823";
      ctx.lineWidth = 3;
      ctx.stroke();
      ctx.strokeStyle = "#9ffaff";
      ctx.lineWidth = 1;
      ctx.stroke();
    }
    button("fit").textContent = +zoom.toFixed(1) + "×";
    button("in").disabled = zoom >= 16;
    button("out").disabled = zoom <= 1;
    button("mark").setAttribute("aria-pressed", marking);
    button("undo").disabled = !points.length;
    button("redo").disabled = !redo.length;
    labels.forEach((_, i) =>
      button(i).setAttribute(
        "aria-pressed",
        i === 0 ? opacity === 1 : i === base && opacity === 0,
      ),
    );
    get("output").textContent =
      points.length + (points.length === 1 ? " marker" : " markers");
    label.textContent = keyboard
      ? `x ${cursor.x} · y ${cursor.y}`
      : `${W} × ${H} px`;
    hint.textContent = marking
      ? points.length >= 500
        ? "500 markers reached. Undo a point to add another."
        : "Tap a feature to mark it. Drag to pan. Done applies this manual count to the report."
      : (data.alignment ? "A and B show only their aligned overlap. " : "") +
        "Drag to pan. Pinch or use + and − to zoom. Count adds manual markers.";
    canvas.style.cursor = marking ? "crosshair" : zoom > 1 ? "grab" : "default";
  }
  function resize() {
    width = box.clientWidth;
    height = box.clientHeight;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    paint();
  }
  const observer = new ResizeObserver(resize);
  observer.observe(box);
  dialog.addEventListener("close", () => observer.disconnect(), { once: true });
  function changeZoom(next, x = width / 2, y = height / 2) {
    next = clamp(next, 1, 16);
    const k = next / zoom;
    panX = k * panX + (1 - k) * (x - width / 2);
    panY = k * panY + (1 - k) * (y - height / 2);
    zoom = next;
    paint();
  }
  labels.forEach(
    (_, i) =>
      (button(i).onclick = () => {
        if (i) base = i;
        opacity = i ? 0 : 1;
        blend.value = opacity * 100;
        paint();
      }),
  );
  button("out").onclick = () => changeZoom(zoom / 2);
  button("in").onclick = () => changeZoom(zoom * 2);
  button("fit").onclick = () => changeZoom(1);
  button("mark").onclick = () => {
    marking = !marking;
    paint();
  };
  button("undo").onclick = () => {
    if (points.length) redo.push(points.pop());
    paint();
  };
  button("redo").onclick = () => {
    if (redo.length) points.push(redo.pop());
    paint();
  };
  blend.oninput = () => {
    base = pair ? 2 : 1;
    opacity = Number(blend.value) / 100;
    paint();
  };
  function add(x, y) {
    if (
      marking &&
      points.length < 500 &&
      x >= 0 &&
      y >= 0 &&
      x < W &&
      y < H &&
      !points.some((p) => p.x === x && p.y === y)
    ) {
      points.push({ x, y });
      redo.length = 0;
    }
    paint();
  }
  const position = (e) => {
    const rect = canvas.getBoundingClientRect();
    return { x: e.clientX - rect.left, y: e.clientY - rect.top };
  };
  canvas.onpointerdown = (e) => {
    if (e.button !== 0 || pointers.size >= 2) return;
    keyboard = false;
    canvas.setPointerCapture(e.pointerId);
    const p = position(e);
    pointers.set(e.pointerId, p);
    start = pointers.size === 1 ? p : null;
  };
  function pinch() {
    const [a, b] = pointers.values();
    return {
      x: (a.x + b.x) / 2,
      y: (a.y + b.y) / 2,
      distance: Math.max(1, Math.hypot(a.x - b.x, a.y - b.y)),
    };
  }
  canvas.onpointermove = (e) => {
    if (!pointers.has(e.pointerId)) return;
    const p = position(e),
      prev = pointers.get(e.pointerId);
    const before = pointers.size === 2 ? pinch() : null;
    pointers.set(e.pointerId, p);
    if (before) {
      const now = pinch();
      panX += now.x - before.x;
      panY += now.y - before.y;
      changeZoom((zoom * now.distance) / before.distance, now.x, now.y);
    } else {
      if (start && Math.hypot(start.x - p.x, start.y - p.y) <= 5) return;
      panX += p.x - (start || prev).x;
      panY += p.y - (start || prev).y;
      start = null;
      paint();
    }
  };
  canvas.onpointerup = (e) => {
    if (!pointers.delete(e.pointerId)) return;
    if (start)
      add(
        Math.floor((start.x - left) / scale),
        Math.floor((start.y - top) / scale),
      );
    start = null;
  };
  canvas.onlostpointercapture = canvas.onpointercancel = (e) => {
    if (pointers.delete(e.pointerId)) start = null;
  };
  canvas.onwheel = (e) => {
    e.preventDefault();
    const p = position(e);
    changeZoom(zoom * Math.exp(-0.002 * e.deltaY), p.x, p.y);
  };
  canvas.onkeydown = (e) => {
    const step = e.shiftKey ? 10 : 1;
    const keys = {
      ArrowLeft: [-step, 0],
      ArrowRight: [step, 0],
      ArrowUp: [0, -step],
      ArrowDown: [0, step],
    };
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      if (marking) add(cursor.x, cursor.y);
      return;
    }
    if (!Object.hasOwn(keys, e.key)) return;
    e.preventDefault();
    keyboard = true;
    const [dx, dy] = keys[e.key];
    cursor = {
      x: clamp(cursor.x + dx, 0, W - 1),
      y: clamp(cursor.y + dy, 0, H - 1),
    };
    const x = left + (cursor.x + 0.5) * scale,
      y = top + (cursor.y + 0.5) * scale;
    panX += clamp(x, 16, width - 16) - x;
    panY += clamp(y, 16, height - 16) - y;
    paint();
  };
  button("export").onclick = () => {
    const out = document.createElement("canvas");
    const ratio = clamp(1024 / Math.max(W, H), 1, 12);
    out.width = Math.round(W * ratio);
    out.height = Math.round(H * ratio);
    const ctx = out.getContext("2d");
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(layers[0], 0, 0, out.width, out.height);
    plot(ctx, points, 0, 0, out.width / W, out.height / H, 12);
    download(out.toDataURL(), turn.id + "-review.png");
  };
  button("apply").onclick = async () => {
    const review = points.length
      ? {
          method: "manual",
          coordinates: "evidence pixels, zero-based from top left",
          width: W,
          height: H,
          count: points.length,
          points: points.slice(),
        }
      : null;
    dialog.close();
    await save(review);
  };
  resize();
}
