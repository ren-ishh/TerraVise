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
export async function classify(tile) {
  if (!model)
    model = init().catch((e) => {
      model = null;
      throw e;
    });
  const rankings = predict(tile, ...(await model)).slice(0, 3);
  const [first, second] = rankings;
  const close = first.score - second.score < 0.2 || first.score < 0.55;
  return {
    rankings,
    ranking_label: "Model score",
    answer_status: close ? "uncertain" : "candidate",
    answer: close
      ? `The model cannot clearly distinguish ${first.label.toLowerCase()} from ${second.label.toLowerCase()}.`
      : `The closest of the ten land-use classes is ${first.label.toLowerCase()}.`,
    confidence_definition:
      "Trained on 64 × 64 Sentinel-2 RGB tiles covering about 640 m per side in Europe. Scores compare ten categories only. Other scales, cloud, snow and non-satellite photos can produce confident errors.",
  };
}
