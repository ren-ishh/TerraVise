// Smoke test the static distribution without sending images to a server.
// Run with Node 22.12+ from the project root after scripts/build_mobile.py.
import assert from "node:assert/strict";
import { readFileSync, existsSync } from "node:fs";
import { pathToFileURL } from "node:url";
import { resolve } from "node:path";

const dir = pathToFileURL(resolve(process.argv[2] || "dist") + "/");
const asset = (name) => new URL(name, dir);
const { explain, reportSource, intent } = await import(asset("findings.js"));
const { localPost } = await import(asset("device.js"));
const { cachedWeights } = await import(asset("assistant.js"));
if (!("caches" in globalThis)) assert.equal(await cachedWeights(), null);
const source = {
  id: 42,
  inputs: [{ name: "source.png", src: "data:original" }],
  data: {
    trace: { task_detected: "aligned" },
    metrics: { "After alignment": "13.13%" },
    alignment: { marked: 8304, raw_marked: 11464, overlap_pixels: 63252 },
  },
};
const details = explain(source, "How many pixels changed?");
assert.equal(details.trace.source_report_id, 42);
assert.match(details.answer, /8,304/);
assert.match(details.answer, /3,160 fewer/);
assert.equal(
  reportSource([source, { id: 43, data: details }], source.inputs),
  source,
);
assert.equal(
  reportSource([source], [{ ...source.inputs[0], region: [0, 0, 0.5, 1] }]),
  undefined,
);
assert.equal(
  reportSource([source], [{ ...source.inputs[0], src: "data:different" }]),
  undefined,
);
assert.equal(intent("How many cars are in this image?"), null);
assert.equal(intent("Explain this result"), "explain");
const { scenes, modes } = await import(asset("catalog.js"));
const { requestTask } = await import(asset("pixels.js"));
assert.match(
  readFileSync(asset("index.html"), "utf8"),
  /data-runtime="device"/,
);
for (const scene of scenes) {
  assert.ok(modes[scene.task]);
  if (scene.urls.length === 1)
    assert.equal(
      requestTask(modes[scene.task][2] + " · " + scene.title),
      scene.task,
    );
  for (const url of scene.urls) assert.ok(existsSync(asset(url)), url);
}
assert.equal(requestTask("How many cars are there?"), "manual_count");
assert.equal(requestTask("How many cars are near a river?"), null);
assert.equal(requestTask("Align these images"), "aligned");
assert.equal(requestTask("What is this?"), "scene");
assert.equal(requestTask("Is this a residential area?"), "scene");
assert.equal(requestTask("Is there a forest near this river?"), null);
for (const file of [
  "assistant.js",
  "assets/chat/wllama.js",
  "assets/chat/wllama.wasm",
  "assets/chat/compat.wasm",
]) {
  assert.ok(existsSync(asset(file)), file);
}
globalThis.fetch = async (url) => new Response(readFileSync(url));
const { localChat, history } = await import(asset("dialogue.js"));
const signal = new AbortController().signal;
const science = await localChat("Why is the sky blue?", [], signal);
const simple = await localChat(
  "Explain that to a child.",
  [{ question: "Why is the sky blue?", data: science }],
  signal,
);
assert.match(simple.answer, /more strongly than red/);
for (const [query, expected] of [
  ["Hello!", /Hi/],
  ["What is NDVI?", /near-infrared/],
  ["What is 23 × 17?", /391/],
  ["12 \/ 0", /undefined/],
]) {
  const reply = await localChat(query, [], signal);
  assert.match(reply.answer, expected);
  assert.deepEqual(reply.inputs, []);
}
assert.equal(
  history(Array(5).fill({ question: "hi", data: { answer: "Hello!" } })).length,
  4,
);
assert.equal(requestTask("Has green cover decreased?"), "green_change");

// Synthetic opaque RGBA rasters with complementary masks. Exercise the exported
// device methods and model loading independently of a particular browser decoder.
globalThis.fetch = async (url) => {
  assert.match(url, /^\.\/assets\/eurosat\.(json|bin)$/);
  return new Response(readFileSync(asset(url)));
};
globalThis.createImageBitmap = async (file) => ({
  width: 64,
  height: 64,
  reverse: file.name === "b.jpg",
  close() {},
});
globalThis.document = {
  createElement: () => {
    let reverse = false;
    const ctx = {
      drawImage(source) {
        reverse = source.reverse;
      },
      putImageData() {},
      getImageData() {
        const data = new Uint8ClampedArray(64 * 64 * 4);
        for (let i = 0; i < data.length; i += 4) {
          data[i + 1] = i < data.length / 2 !== reverse ? 255 : 0;
          data[i + 3] = 255;
        }
        return { data };
      },
    };
    return {
      get reverse() {
        return reverse;
      },
      getContext: () => ctx,
      toDataURL: () => "mock",
    };
  },
};
for (const task of Object.keys(modes).filter(
  (t) => t !== "auto" && t !== "chat",
)) {
  const body = new FormData();
  body.set("task", task);
  for (let i = 1; i <= modes[task][3]; i++) {
    body.set("image" + i, new File([], i === 1 ? "a.jpg" : "b.jpg"));
    body.set(
      "modality" + i,
      task === "composite" && i === 2 ? "SAR" : "Optical",
    );
  }
  const result = await localPost("ask", body);
  assert.equal(result.status, "completed");
  const explanation = explain({ id: 1, data: result }, "Explain this result");
  assert.ok(!/NaN|undefined/.test(explanation.answer), explanation.answer);
  if (task === "aligned") assert.equal(result.answer_status, "uncertain");
  if (task === "manual_count") assert.match(result.answer, /No points marked/);
  if (task === "scene") {
    assert.equal(result.rankings.length, 3);
    body.set("task", "auto");
    body.set("query", "Is this a forest?");
    const check = await localPost("ask", body);
    assert.match(check.answer, /forest ranked (?:[1-9]|10) out of 10/);
    assert.ok(
      result.answer.length > 100 && !result.answer.includes("undefined"),
    );
  }
  if (task === "green") assert.match(result.answer, /upper left/);
  if (task === "green_change") {
    assert.equal(result.metrics.Gained, "50.00%");
    assert.equal(result.metrics.Lost, "50.00%");
    assert.match(result.answer, /\+0\.00 percentage points/);
  }
  if (task === "difference") assert.match(result.answer, /100\.00%/);
}
console.log(
  "Verified device assets, sample routing, classifier load and all local measurements.",
);
