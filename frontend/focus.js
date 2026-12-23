// Normalized edges make the same selection work on a thumbnail and on the source.
const presets = [
  ["Center", [0.25, 0.25, 0.75, 0.75]],
  ["Left half", [0, 0, 0.5, 1]],
  ["Right half", [0.5, 0, 1, 1]],
  ["Top half", [0, 0, 1, 0.5]],
  ["Bottom half", [0, 0.5, 1, 1]],
];
export function mark(box) {
  if (!box) return "";
  const [x, y, r, b] = box;
  return `<i class="bounds" style="left:${100 * x}%;top:${100 * y}%;width:${100 * (r - x)}%;height:${100 * (b - y)}%"></i>`;
}
export function chooseArea(dialog, modal, input, onChange) {
  let selected = input.region || presets[0][1];
  modal(
    "Focus on an area",
    `<p>Drag a rectangle or choose a preset. New questions will use only this area until you clear it.</p>
  <div class="selection"><img src="${input.src}" alt="Select an area of the optical image" draggable="false"><span></span></div>
  <output aria-live="polite"></output>
  <div class="actions presets">${presets.map(([label]) => `<button type="button">${label}</button>`).join("")}</div>
  <div class="actions"><button class="apply" type="button">Use selection</button><button class="clear-focus" type="button">Full image</button></div>`,
    "region-dialog",
  );
  const area = dialog.querySelector(".selection");
  const apply = dialog.querySelector(".apply");
  const paint = () => {
    area.querySelector("span").innerHTML = mark(selected);
    const [x, y, r, b] = selected;
    const w = Math.ceil(r * input.width) - Math.floor(x * input.width);
    const h = Math.ceil(b * input.height) - Math.floor(y * input.height);
    apply.disabled = w < 8 || h < 8;
    dialog.querySelector("output").textContent = apply.disabled
      ? "Select at least 8 × 8 pixels"
      : `${w} × ${h} source pixels`;
  };
  const point = (e) => {
    const rect = area.getBoundingClientRect();
    return [
      (e.clientX - rect.left) / rect.width,
      (e.clientY - rect.top) / rect.height,
    ].map((v) => Math.max(0, Math.min(1, v)));
  };
  let start;
  area.onpointerdown = (e) => {
    if (!e.isPrimary) return;
    start = point(e);
    area.setPointerCapture(e.pointerId);
  };
  area.onpointermove = (e) => {
    if (!start || !e.isPrimary) return;
    const [a, b] = start,
      [x, y] = point(e);
    selected = [Math.min(x, a), Math.min(y, b), Math.max(x, a), Math.max(y, b)];
    paint();
  };
  area.onlostpointercapture = () => {
    start = null;
  };
  dialog.querySelectorAll(".presets button").forEach((button, i) => {
    button.onclick = () => {
      selected = presets[i][1];
      paint();
    };
  });
  const finish = (region) => {
    dialog.close();
    onChange(region);
  };
  apply.onclick = () => finish(selected);
  dialog.querySelector(".clear-focus").onclick = () => finish(null);
  paint();
}

// Project a local match back to the original raster, even for nested selections.
export function cellRegion(turn, index) {
  const source = turn.inputs[0];
  const [x, y, r, b] = turn.data.trace.region?.source_xyxy ?? [
    0,
    0,
    source.width,
    source.height,
  ];
  const last = turn.data.regions.at(-1).box_xyxy;
  const [left, top, right, bottom] = turn.data.regions[index].box_xyxy;
  const nx = (value) => (x + (value * (r - x)) / last[2]) / source.width;
  const ny = (value) => (y + (value * (b - y)) / last[3]) / source.height;
  return [nx(left), ny(top), nx(right), ny(bottom)];
}
