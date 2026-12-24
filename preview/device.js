import { manualAnswer } from "./findings.js";
import { alignedDifference } from "./alignment.js";
import { classify } from "./inference.js";
import { modes, scenes } from "./catalog.js";
import {
  raster,
  resized,
  measure,
  requestTask,
  sceneSubject,
} from "./pixels.js";

// This distribution has no server requests. Only model files and public sample
// scenes are fetched. User images stay in the current browser.
for (const name of [
  "captioning",
  "vqa",
  "grounding",
  "optical_sar",
  "change_detection",
])
  delete modes[name];
modes.auto[2] = "Choose a tool from your request";
modes.scene[2] = "Compare ten EuroSAT land-use labels";
for (const scene of scenes.filter((s) =>
  s.urls.some((url) => url.endsWith(".tif")),
))
  scenes.splice(scenes.indexOf(scene), 1);
const tiles = ["Residential_1003", "Forest_100", "River_100"].map((id, i) => ({
  title: ["Town blocks", "Woodland", "River bend"][i],
  date: "EuroSAT RGB",
  source: "Sentinel-2",
  task: "scene",
  urls: [`assets/scenes/${id}.jpg`],
}));
const [everest] = scenes.splice(1, 1, tiles[0]);
scenes.splice(3, 0, everest, ...tiles.slice(1));
export const health = {
  status: "ok",
  device: true,
  capabilities: { scene: true },
};
export async function localPost(path, body, signal) {
  const start = performance.now();
  if (path === "preview") {
    const { canvas, width, height } = await raster(body.get("image"), 768);
    return { src: canvas.toDataURL(), width, height };
  }
  const query = body.get("query");
  const mode = body.get("task");
  const task = mode === "auto" ? requestTask(query) : mode;
  if (!modes[task])
    throw Error(
      "Try “Classify this scene”, “Measure brightness” or “Map green cover”. For a text follow-up, choose Chat. Open-ended image questions need the server edition.",
    );
  const region = JSON.parse(body.get("region"));
  const pair = body.has("image2");
  if (modes[task][3] !== 1 + Number(pair))
    throw Error(
      pair
        ? "Choose pixel difference or radar composite, or remove one image."
        : "This analysis needs two images.",
    );
  if (task === "composite" && body.get("modality1") === body.get("modality2"))
    throw Error("Select one optical and one SAR image.");
  if (
    ["scene", "green", "green_change", "aligned"].includes(task) &&
    [body.get("modality1"), body.get("modality2")].includes("SAR")
  )
    throw Error("Select an optical image for this tool.");
  const a = await raster(body.get("image1"), 1024, region);
  const b = pair ? await raster(body.get("image2"), 1024) : null;
  const warnings = [];
  if (b && (a.width !== b.width || a.height !== b.height))
    warnings.push("Images have different dimensions. Check alignment.");
  let report;
  if (task === "scene") {
    if (Math.min(a.width, a.height) < 32)
      throw Error("Select an area at least 32 pixels wide and high.");
    const rgb = resized(a, 64, 64).data.filter((_, i) => i % 4 !== 3);
    const luminance = [];
    for (let i = 0; i < rgb.length; i += 3)
      luminance.push(0.299 * rgb[i] + 0.587 * rgb[i + 1] + 0.114 * rgb[i + 2]);
    const mean = luminance.reduce((sum, v) => sum + v, 0) / luminance.length;
    const contrast = Math.sqrt(
      luminance.reduce((sum, v) => sum + (v - mean) ** 2, 0) / luminance.length,
    );
    if (contrast < 2)
      throw Error("Too little detail to classify. Try another scene.");
    report = await classify(
      rgb,
      mode === "auto" ? sceneSubject(query) : undefined,
    );
    if (a.width !== 64 || a.height !== 64) {
      warnings.push(
        "This view was resized for the classifier. Check that it covers roughly 640 m on each side.",
      );
      if (Math.max(a.width, a.height) / Math.min(a.width, a.height) > 1.25) {
        report.answer_status = "uncertain";
        warnings.push(
          "For a less distorted result, use Focus area to select a square.",
        );
      }
    }
  } else if (task === "manual_count") {
    report = {
      answer: manualAnswer(0),
      confidence_definition:
        "Only points you mark are counted. Review the image for duplicates and missed features.",
    };
  } else if (task === "aligned") report = alignedDifference(a, b);
  else report = measure(task, a, b, body);
  if (signal?.aborted) throw new DOMException("Stopped", "AbortError");
  return {
    ...report,
    evidence_image: a.canvas.toDataURL(),
    confidence: null,
    status: "completed",
    trace: {
      task_detected: task,
      query,
      model_used:
        task === "scene"
          ? "TerraVise · EuroSAT RGB"
          : task === "manual_count"
            ? "Manual count"
            : "On-device RGB measurement",
      router_score_method: mode === "auto" ? "local-keywords" : "manual",
      router_confidence: null,
      input_images: pair ? 2 : 1,
      region: region
        ? { normalized_xyxy: region, source_xyxy: a.pixels }
        : undefined,
      validation_status: "passed",
      warnings,
      latency_ms: performance.now() - start,
      timestamp_utc: new Date().toISOString(),
    },
  };
}
