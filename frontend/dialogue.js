const config = await fetch(new URL("./chat.json", import.meta.url)).then((r) =>
  r.json(),
);
export function quickReply(query, previous) {
  const math = query
    .trim()
    .match(
      /^(?:(?:what is|calculate|solve)\s+)?(-?\d{1,7})\s*([+*×÷/−-])\s*(-?\d{1,7})[?=]?$/i,
    );
  if (math) {
    const [, first, op, second] = math,
      a = Number(first),
      b = Number(second);
    if ("/÷".includes(op) && !b)
      return "Division by zero is undefined. There is no unique number you can multiply by zero to recover the dividend.";
    const [desc, result] =
      op === "+"
        ? ["sum", a + b]
        : "-−".includes(op)
          ? ["difference", a - b]
          : "*×".includes(op)
            ? ["product", a * b]
            : ["quotient", a / b];
    const value = Number.isInteger(result)
      ? result
      : "approximately " + Number(result.toPrecision(12));
    return `The ${desc} is ${value}. That’s the result of evaluating ${a} ${op} (${b}).`;
  }
  const clean = query
    .toLowerCase()
    .replace(/[^a-z0-9 ]/g, "")
    .trim();
  if (previous && new RegExp("^(?:" + config.simplify + ")$").test(clean)) {
    for (const [key, simple] of Object.entries(config.simple)) {
      if (previous === config.replies[key]) return simple;
    }
  }
  for (const [key, pattern] of Object.entries(config.patterns)) {
    if (new RegExp("^(?:" + pattern + ")$").test(clean))
      return config.replies[key];
  }
}

export function history(turns) {
  return turns.slice(-4).map((t) => ({
    question: t.question.slice(0, 1200),
    answer: t.data.answer.slice(0, 1200),
  }));
}

export async function localChat(query, turns, signal, update) {
  const start = performance.now();
  let answer = quickReply(query, turns.at(-1)?.data.answer),
    model = "TerraVise guide",
    revision;
  if (!answer) {
    try {
      const { generate } = await import("./assistant.js");
      ({ answer, model, revision } = await generate(
        config.system,
        history(turns),
        query,
        signal,
        update,
      ));
    } catch (err) {
      if (signal.aborted) throw new DOMException("Stopped", "AbortError");
      throw Error(
        "Couldn’t start local chat. Check your connection and available storage, or try a shorter message. Quick questions like “What is NDVI?” still work.",
      );
    }
  }
  if (signal.aborted) throw new DOMException("Stopped", "AbortError");
  return {
    answer,
    query,
    inputs: [],
    used_images: [],
    status: "completed",
    confidence: null,
    evidence_image: null,
    model_used: model,
    confidence_definition:
      "Text conversation. No image inference or accuracy score.",
    trace: {
      query,
      task_detected: "chat",
      model_used: model,
      model_revision: revision,
      input_images: 0,
      warnings: [],
      latency_ms: performance.now() - start,
      timestamp_utc: new Date().toISOString(),
    },
  };
}
