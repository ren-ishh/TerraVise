// The chat model runs in a worker. Only the pinned model is fetched externally.
const MODEL = "unsloth/Qwen3-0.6B-GGUF";
const REVISION = "50968a4468ef4233ed78cd7c3de230dd1d61a56b";
const URL_GGUF = `https://huggingface.co/${MODEL}/resolve/${REVISION}/Qwen3-0.6B-Q4_K_M.gguf`;
const SIZE = 396705472;
let model;
const url = (name) => new URL("./assets/chat/" + name, import.meta.url).href;

async function weights(signal, update) {
  let cache;
  try {
    cache = await caches.open("terravise-llm-v1");
    const hit = await cache.match(URL_GGUF);
    if (hit) {
      const blob = await hit.blob();
      if (blob.size === SIZE) return blob;
    }
  } catch {
    /* Private tabs may not support persistent storage. */
  }
  update(
    "Downloading the local chat model · 397 MB once. Your messages stay on this device.",
  );
  const response = await fetch(URL_GGUF, {
    signal,
    credentials: "omit",
    referrerPolicy: "no-referrer",
  });
  if (!response.ok) throw Error("The local model download failed.");
  const reader = response.body.getReader();
  let read = 0,
    previous = 0;
  const chunks = [];
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    read += value.byteLength;
    if (read > SIZE) throw Error("Unexpected chat model size.");
    const percent = Math.floor((100 * read) / SIZE);
    if (percent !== previous) {
      previous = percent;
      update(`Preparing local chat · ${percent}% of 397 MB downloaded`);
    }
  }
  if (read !== SIZE) throw Error("The download was interrupted.");
  const blob = new Blob(chunks);
  chunks.length = 0;
  try {
    await cache?.put(URL_GGUF, new Response(blob));
  } catch {
    /* Run in memory. */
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
