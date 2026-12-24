// The chat model runs in a worker. Only the pinned model is fetched externally.
const MODEL = "unsloth/Qwen3-0.6B-GGUF";
const REVISION = "50968a4468ef4233ed78cd7c3de230dd1d61a56b";
const URL_GGUF = `https://huggingface.co/${MODEL}/resolve/${REVISION}/Qwen3-0.6B-Q4_K_M.gguf`;
const SIZE = 396705472;
const CACHE = "terravise-llm-v1";
let model;

// Some browsers reject one large Cache entry. Use bounded Blob slices, keeping
// the revision in each key. A partial set is never treated as a valid model.
const PART = 8 * 1024 * 1024;
const pieces = Array.from({ length: Math.ceil(SIZE / PART) }, (_, index) => ({
  url: URL_GGUF + "?part=" + index,
  start: index * PART,
  end: Math.min(SIZE, (index + 1) * PART),
}));
export async function cachedWeights() {
  if (!("caches" in globalThis)) return null;
  try {
    if (!(await caches.has(CACHE))) return false;
    const keys = new Set(
      (await (await caches.open(CACHE)).keys()).map((r) => r.url),
    );
    return keys.has(URL_GGUF) || pieces.every((p) => keys.has(p.url));
  } catch {
    return null;
  }
}
export async function clearWeights() {
  // This cache contains only the TerraVise chat checkpoint.
  return caches.delete(CACHE);
}
async function readCache(cache, signal) {
  const legacy = await cache.match(URL_GGUF);
  if (legacy) {
    const blob = await legacy.blob();
    if (blob.size === SIZE) return blob;
    await cache.delete(URL_GGUF);
  }
  const slices = [];
  for (const { url, start, end } of pieces) {
    if (signal.aborted) return;
    const hit = await cache.match(url);
    if (!hit) return;
    const slice = await hit.blob();
    if (slice.size !== end - start) return;
    slices.push(slice);
  }
  return new Blob(slices);
}
const url = (name) => new URL("./assets/chat/" + name, import.meta.url).href;

async function weights(signal, update) {
  let cache;
  try {
    cache = await caches.open(CACHE);
    const saved = await readCache(cache, signal);
    if (saved) return saved;
  } catch {
    /* Private tabs may not support persistent storage. */
  }
  update(
    "Downloading the local chat model · 397 MB. Your messages stay on this device.",
  );
  const response = await fetch(URL_GGUF, {
    signal,
    credentials: "omit",
    referrerPolicy: "no-referrer",
  });
  if (!response.ok) throw Error("The local model download failed.");
  const length = Number(response.headers.get("content-length"));
  if (length && length !== SIZE) throw Error("Unexpected chat model size.");
  // Let the browser spool the stream to a Blob. Holding every chunk in JS
  // while constructing a duplicate Blob can double peak memory on smaller devices.
  let read = 0,
    previous = 0;
  const stream =
    typeof TransformStream === "undefined"
      ? response.body
      : response.body.pipeThrough(
          new TransformStream({
            transform(value, controller) {
              read += value.byteLength;
              if (read > SIZE) throw Error("Unexpected chat model size.");
              const percent = Math.floor((100 * read) / SIZE);
              if (percent !== previous) {
                previous = percent;
                update(
                  `Preparing local chat · ${percent}% of 397 MB downloaded`,
                );
              }
              controller.enqueue(value);
            },
          }),
        );
  const blob = await new Response(stream).blob();
  if (blob.size !== SIZE) throw Error("The download was interrupted.");
  if (signal.aborted) throw new DOMException("Stopped", "AbortError");
  if (cache) {
    update("Saving the model for future chats…");
    try {
      for (const { url, start, end } of pieces) {
        if (signal.aborted) throw new DOMException("Stopped", "AbortError");
        await cache.put(url, new Response(blob.slice(start, end)));
      }
    } catch {
      // Never leave hundreds of MB of unusable slices after a quota failure.
      await clearWeights().catch(() => {});
    }
  }
  return blob;
}

async function load(signal, update) {
  const { Wllama } = await import("./assets/chat/wllama.js");
  const instance = new Wllama(
    { default: url("wllama.wasm") },
    { suppressNativeLog: true },
  );
  instance.setCompat({ wasm: url("compat.wasm") });
  const blob = await weights(signal, update);
  if (signal.aborted) throw new DOMException("Stopped", "AbortError");
  update("Starting local chat…");
  await instance.loadModel([blob], {
    n_ctx: 4096,
    n_batch: 128,
    n_threads: 1,
    n_gpu_layers: 0,
    reasoning: false,
    jinja: true,
    warmup: false,
  });
  return instance;
}

export async function generate(system, prior, query, signal, update) {
  if (!model)
    model = load(signal, update).catch((e) => {
      model = null;
      throw e;
    });
  const runtime = await model;
  if (signal.aborted) throw new DOMException("Stopped", "AbortError");
  update("Writing a reply…");
  const clean = (s) => s.replaceAll("<|", "< |").replaceAll("|>", "| >");
  const messages = [{ role: "system", content: system }];
  let remaining = 4800 - query.length;
  for (const turn of [...prior].reverse()) {
    remaining -= turn.question.length + turn.answer.length;
    if (remaining < 0) break;
    messages.splice(
      1,
      0,
      { role: "user", content: clean(turn.question) },
      { role: "assistant", content: clean(turn.answer) },
    );
  }
  messages.push({ role: "user", content: clean(query) });
  let answer = "";
  const stream = await runtime.createChatCompletion({
    messages,
    max_tokens: 280,
    temperature: 0.35,
    top_p: 0.85,
    chat_template_kwargs: { enable_thinking: false },
    abortSignal: signal,
    stream: true,
  });
  for await (const chunk of stream) {
    answer += chunk.choices[0]?.delta?.content || "";
    if (answer) update(answer, true);
  }
  if (!answer.trim()) throw Error("Empty response");
  return { answer: answer.trim(), model: MODEL, revision: REVISION };
}
