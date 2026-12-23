// CPU inference for the fused Conv/BatchNorm/ReLU network in scripts/train_mobile.py.
// HWC feature maps. Filter storage is output x kernel row x kernel column x input.
export function predict(rgb, config, weights) {
  let side = 64,
    channels = 3,
    offset = 0;
  let values = Float32Array.from(rgb, (v) => (v - 90) / 50);
  if (values.length !== side * side * channels)
    throw Error("Expected a 64 × 64 RGB tile.");
  for (const [outputs, stride] of config.layers) {
    if (!stride) {
      const avg = new Float32Array(channels);
      for (let i = 0; i < values.length; i++)
        avg[i % channels] += values[i] / (side * side);
      const logits = [];
      for (let i = 0; i < outputs; i++) {
        let sum = weights[offset + outputs * channels + i];
        for (let j = 0; j < channels; j++)
          sum += avg[j] * weights[offset + i * channels + j];
        logits.push(sum / config.temperature);
      }
      const max = Math.max(...logits);
      const exps = logits.map((v) => Math.exp(v - max));
      const total = exps.reduce((a, b) => a + b, 0);
      if (
        !Number.isFinite(total) ||
        offset + outputs * (channels + 1) !== weights.length
      )
        throw Error("Invalid model file.");
      return exps
        .map((v, i) => ({ label: config.labels[i], score: v / total }))
        .sort((a, b) => b.score - a.score);
    }
    const outSide = side / stride;
    const out = new Float32Array(outSide * outSide * outputs);
    const bias = offset + outputs * 9 * channels;
    for (let y = 0; y < outSide; y++)
      for (let x = 0; x < outSide; x++) {
        const dest = (y * outSide + x) * outputs;
        for (let f = 0; f < outputs; f++) {
          let sum = weights[bias + f];
          for (let dy = 0; dy < 3; dy++) {
            const row = y * stride + dy - 1;
            if (row < 0 || row >= side) continue;
            const col = x * stride - 1;
            const left = Math.max(0, -col);
            let src = (row * side + col + left) * channels;
            const end = (row * side + Math.min(col + 3, side)) * channels;
            let kernel = offset + (9 * f + dy * 3 + left) * channels;
            while (src < end) sum += values[src++] * weights[kernel++];
          }
          out[dest + f] = Math.max(0, sum);
        }
      }
    values = out;
    side = outSide;
    channels = outputs;
    offset = bias + outputs;
  }
  throw Error("Missing classifier output.");
}
let model;
async function init() {
  const [meta, data] = await Promise.all(
    ["eurosat.json", "eurosat.bin"].map((name) => fetch("./assets/" + name)),
  );
  if (!meta.ok || !data.ok) throw Error("Unable to load the on-device model.");
  return [await meta.json(), new Float32Array(await data.arrayBuffer())];
}
const cues = {
  "Annual crops":
    "Check for fields with distinct boundaries and different growth stages. A second date can help distinguish a seasonal crop from pasture.",
  Forest:
    "Check for continuous, uneven canopy texture. A dark patch alone could also be a shadow or water.",
  "Herbaceous vegetation":
    "Look for low, irregular plant cover. Straight fences and repeated field boundaries would also support managed pasture.",
  Highway:
    "Look for a continuous strip with junctions or parallel lanes. A single bright line could also be a cleared corridor.",
  Industrial:
    "Look for large rectangular roofs, storage yards and access roads. Compare their size with nearby residential blocks.",
  Pasture:
    "Check for fairly uniform grass within field boundaries. Cropland can look similar between growing seasons.",
  "Permanent crops":
    "Look for evenly spaced rows or repeated crowns, as in an orchard. A later image can help confirm that the pattern persists.",
  Residential:
    "Look for groups of small roofs connected by local streets. Fewer, much larger roofs could point to industrial use.",
  River:
    "Check whether a continuous channel curves through the image. Shadows and roads can also create narrow dark lines.",
  "Sea or lake":
    "Look for broad, smooth water and a consistent shoreline. A wider view can help distinguish open sea from an inland lake.",
};
export async function classify(tile, subject) {
  if (!model)
    model = init().catch((e) => {
      model = null;
      throw e;
    });
  const scores = predict(tile, ...(await model));
  const rankings = scores.slice(0, 3);
  const rank = scores.findIndex((r) => r.label.toLowerCase() === subject) + 1;
  const context = rank
    ? `For the whole image, ${subject} ranked ${rank} out of ${scores.length}. This comparison cannot confirm or rule out a smaller feature. `
    : "";
  const [first, second] = rankings;
  const close = first.score - second.score < 0.2 || first.score < 0.55;
  return {
    rankings,
    ranking_label: "Model score",
    answer_status: close ? "uncertain" : "candidate",
    answer:
      context +
      (close
        ? `The model cannot clearly distinguish ${first.label.toLowerCase()} from ${second.label.toLowerCase()}.`
        : `The closest of the ten land-use classes is ${first.label.toLowerCase()}. The next closest match is ${second.label.toLowerCase()}.`) +
      " " +
      cues[first.label],
    confidence_definition:
      "Trained on 64 × 64 Sentinel-2 RGB tiles covering about 640 m per side in Europe. Scores compare ten categories only. Other scales, cloud, snow and non-satellite photos can produce confident errors.",
  };
}
