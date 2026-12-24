// Same sample grid, rejection rules and overlap convention as agent/tools/alignment.py.
function luminance(rgba) {
  const out = new Uint8Array(rgba.length / 4);
  for (let i = 0, j = 0; i < rgba.length; i += 4)
    out[j++] = (77 * rgba[i] + 150 * rgba[i + 1] + 29 * rgba[i + 2]) >> 8;
  return out;
}

export function estimate(first, second, w, h) {
  if (
    Math.min(w, h) < 64 ||
    first.length !== w * h * 4 ||
    second.length !== first.length
  )
    return null;
  const a = luminance(first),
    b = luminance(second);
  const radius = Math.min(24, Math.floor(Math.min(w, h) / 16)),
    pad = radius + 1;
  const stride = (n) => Math.max(1, Math.floor((n - 2 * pad) / 48));
  const samples = [],
    zones = [[], [], [], []];
  for (let y = pad; y < h - pad; y += stride(h)) {
    for (let x = pad; x < w - pad; x += stride(w)) {
      const i = y * w + x;
      samples.push(i);
      zones[Number(x >= w / 2) + 2 * Number(y >= h / 2)].push(i);
    }
  }
  function correlation(indices, offset) {
    let x = 0,
      y = 0,
      xx = 0,
      yy = 0,
      xy = 0;
    const n = indices.length;
    for (let j = 0; j < n; j++) {
      const i = indices[j],
        u = a[i],
        v = b[i + offset];
      x += u;
      y += v;
      xx += u * u;
      yy += v * v;
      xy += u * v;
    }
    const uu = n * xx - x * x,
      vv = n * yy - y * y;
    if (Math.min(uu, vv) < 16 * n * n) return -1;
    return (n * xy - x * y) / Math.sqrt(uu * vv);
  }
  const scores = [];
  let dx = 0,
    dy = 0,
    peak = -Infinity,
    base;
  for (let j = -pad; j <= pad; j++)
    for (let i = -pad; i <= pad; i++) {
      const score = correlation(samples, j * w + i);
      if (!i && !j) base = score;
      if (score > peak) {
        peak = score;
        dx = i;
        dy = j;
      }
      scores.push({ i, j, score });
    }
  if (peak < 0.65 || Math.max(Math.abs(dx), Math.abs(dy)) > radius) return null;
  if ((dx || dy) && peak - base < 0.015) return null;
  if (
    scores.some(
      ({ i, j, score }) =>
        Math.max(Math.abs(i - dx), Math.abs(j - dy)) > 1 &&
        peak - score < 0.025,
    )
  )
    return null;
  if (zones.filter((z) => correlation(z, dy * w + dx) >= 0.5).length < 3)
    return null;
  return {
    dx,
    dy,
    grid: [w, h],
    correlation: Number(peak.toFixed(4)),
    radius,
    a: [
      Math.max(0, -dx),
      Math.max(0, -dy),
      w - Math.max(0, dx),
      h - Math.max(0, dy),
    ],
    b: [
      Math.max(0, dx),
      Math.max(0, dy),
      w - Math.max(0, -dx),
      h - Math.max(0, -dy),
    ],
  };
}

export function alignedDifference(a, b) {
  const { width: w, height: h } = a.canvas;
  if (a.width !== b.width || a.height !== b.height || Math.min(w, h) < 64)
    throw Error(
      "Use two equal-sized optical images with at least 64 pixels per side on the analysis grid.",
    );
  const first = a.ctx.getImageData(0, 0, w, h).data;
  const second = b.ctx.getImageData(0, 0, w, h).data;
  const shift = estimate(first, second, w, h);
  const metrics = {
    Source: a.width + " × " + a.height,
    "Analysis grid": w + " × " + h,
  };
  if (!shift)
    return {
      answer_status: "uncertain",
      metrics,
      answer:
        "I couldn’t verify a single shift across these views. Check that both images show the same ground at the same scale. Repeating patterns, low contrast or large changes can make the offset ambiguous.",
      confidence_definition:
        "No change percentage calculated. The preview shows the original first image.",
    };
  const [x0, y0, right, bottom] = shift.a;
  const width = right - x0,
    height = bottom - y0,
    n = width * height;
  const overlay = b.ctx.getImageData(shift.b[0], shift.b[1], width, height);
  const delta = (i, j) =>
    Math.abs(first[i] - second[j]) +
    Math.abs(first[i + 1] - second[j + 1]) +
    Math.abs(first[i + 2] - second[j + 2]);
  let marked = 0,
    raw = 0,
    k = 0;
  const offset = 4 * (shift.dy * w + shift.dx);
  for (let y = y0; y < bottom; y++)
    for (let x = x0; x < right; x++, k += 4) {
      const i = 4 * (w * y + x);
      if (delta(i, i) > 90) raw++;
      if (delta(i, i + offset) <= 90) continue;
      marked++;
      for (let c = 0; c < 3; c++)
        overlay.data[k + c] = Math.round(
          (175 * [255, 126, 50][c] + 80 * overlay.data[k + c]) / 255,
        );
    }
  Object.assign(shift, { overlap_pixels: n, marked, raw_marked: raw });
  a.canvas.width = width;
  a.canvas.height = height;
  a.ctx.putImageData(overlay, 0, 0);
  const pct = (count) => ((100 * count) / n).toFixed(2) + "%",
    signed = (v) => (v >= 0 ? "+" + v : String(v));
  const dx = signed(shift.dx),
    dy = signed(shift.dy);
  Object.assign(metrics, {
    "B offset (x, y)": dx + ", " + dy + " px",
    Overlap: ((100 * n) / (w * h)).toFixed(2) + "%",
    "Before alignment": pct(raw),
    "After alignment": pct(marked),
    "Marked pixels": marked.toLocaleString() + " / " + n.toLocaleString(),
  });
  const motion =
    shift.dx || shift.dy
      ? `Matching points in B are offset by ${dx} pixels horizontally and ${dy} vertically on the analysis grid.`
      : "The best match was at the original position.";
  return {
    alignment: shift,
    metrics,
    answer: `${pct(marked)} of the overlapping pixels exceed the change threshold after alignment, compared with ${pct(raw)} before. ${motion} Orange marks remaining differences. Check shadows and seasonal variation before interpreting them as surface change.`,
    confidence_definition:
      "Integer translation only. Positive offsets point right and down from A to B. Both rates use the same area of A and a mean absolute RGB difference above 30/255. Rotation, scale and terrain distortion are uncorrected.",
  };
}
