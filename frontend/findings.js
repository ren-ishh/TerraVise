// Follow-ups on a specific report read its recorded values. Never ask a
// language model to reconstruct measurements from prose.
export function intent(text) {
  const query = text
    .toLowerCase()
    .trim()
    .replace(/[.?!]+$/, "")
    .replace(/^please /, "")
    .replace(/\s+/g, " ");
  if (
    /^(?:how (?:reliable|accurate|certain|confident|sure) (?:is (?:it|that|this|the result|this result|the answer)|are you)|can i trust (?:it|this|the result)|what does (?:the|this) score mean|how can i (?:check|verify) (?:it|this|that))$/.test(
      query,
    )
  )
    return "reliability";
  if (
    /^(?:how many (?:markers|points)(?: are there| did i (?:add|mark))?|what(?: is|s|'s) my (?:manual )?count|how many did i (?:mark|count))$/.test(
      query,
    )
  )
    return "markers";
  if (
    /^(?:how many pixels (?:changed|were marked|are highlighted)|what percentage (?:changed|was marked)|what was the (?:change|difference))$/.test(
      query,
    )
  )
    return "pixels";
  if (
    /^(?:tell me more|why|explain (?:this|that|it|the answer|(?:the|this|that|your) (?:result|report|analysis|answer|prediction))(?: in (?:more detail|simple terms|simple words))?|what does (?:this|that|it|this result|the result) mean|summari[sz]e (?:that|the report|this result))$/.test(
      query,
    )
  )
    return "explain";
  return null;
}

export function reportSource(turns, attachments) {
  const last = turns.at(-1);
  if (!last) return;
  const source =
    last.data.trace.task_detected === "chat"
      ? turns.find((t) => t.id === last.data.trace.source_report_id)
      : last;
  if (!source) return;
  // Selecting new imagery or a different focus must not reuse an older result.
  if (
    attachments.length &&
    (source.inputs.length !== attachments.length ||
      attachments.some((a, i) => {
        const b = source.inputs[i];
        return (
          a.src !== b.src ||
          a.name !== b.name ||
          a.modality !== b.modality ||
          JSON.stringify(a.region || null) !== JSON.stringify(b.region || null)
        );
      }))
  )
    return;
  return source;
}

export function manualAnswer(count) {
  return count
    ? `You marked ${count} ${count === 1 ? "point" : "points"} in this view. Use Inspect & count to review each numbered point and check for duplicates or missed features.`
    : "No points marked yet. Open Inspect & count and tap each feature once. Choose Done to attach the total and coordinates to this report.";
}

export function explain(source, query) {
  const start = performance.now();
  const kind = intent(query);
  if (!source || !kind) return;
  const { data } = source,
    { trace, review, alignment, rankings, regions, metrics: m = {} } = data;
  const task = trace.task_detected;
  const manual = review?.count
    ? `You marked ${review.count} ${review.count === 1 ? "point" : "points"} on the ${review.width} × ${review.height} evidence image. These are manual observations. Review the numbered points to check for gaps or duplicates.`
    : "This report has no manual markers. Open Inspect & count, select Count, and tap each feature once to record a total.";
  let answer;
  if (kind === "markers" || task === "manual_count") answer = manual;
  else if (
    task === "green" &&
    /pixels changed|percentage changed|was the (change|difference)/i.test(query)
  )
    answer =
      "This report measured visible green in one image. Compare two aligned views with Green cover change to see where pixels gained or lost green.";
  else if (
    kind === "pixels" &&
    !["green", "difference", "green_change", "aligned"].includes(task)
  ) {
    answer =
      "This report doesn’t include a changed-pixel count. Compare two views of the same area with Pixel difference or Align & compare to measure it.";
  } else if (task === "aligned") {
    if (!alignment)
      answer =
        "The images did not yield a reliable alignment. A shift that works for one part of a scene can be wrong elsewhere. No percentage was calculated. Check the scale and orientation of both views.";
    else {
      const { raw_marked, marked, overlap_pixels } = alignment;
      const difference = raw_marked - marked;
      const comparison =
        difference === 0
          ? "The count stayed the same."
          : `That’s ${Math.abs(difference).toLocaleString("en-US")} ${difference > 0 ? "fewer" : "more"} than before alignment.`;
      answer = `Of the ${overlap_pixels.toLocaleString("en-US")} pixels shared by the two views, ${marked.toLocaleString("en-US")} crossed the threshold (${m["After alignment"]}). ${comparison} The comparison excludes the outer strips that only one image covers.\n\nSwitch between A and B in Inspect & count. If stable roads or roofs still move, some of the orange marks may come from misalignment.`;
    }
  } else if (task === "green_change") {
    answer = `Green pixels covered ${m["Green in A"]} in A and ${m["Green in B"]} in B. The mint areas gained green (${m.Gained}) and the pink areas lost green (${m.Lost}). Both percentages use the full comparison grid. Gains and losses can cancel in the net change.\n\nCheck the same features in A and B under similar light. A change in visible color alone cannot establish a change in plant health.`;
    if (kind === "pixels" && m["Marked pixels"])
      answer = `${m["Marked pixels"]} pixels changed green status. ` + answer;
  } else if (task === "green" || task === "difference") {
    const green = task === "green";
    answer = `${m["Marked pixels"]} pixels on the ${m["Analysis grid"]} grid ${green ? "passed the green threshold" : "crossed the change threshold"}. ${green ? "A pixel qualifies if twice its green value exceeds red plus blue by more than 30. Green roofs and sports fields can also pass this test." : "A pixel qualifies when the average absolute difference across red, green and blue exceeds 30 on a 0–255 scale. The average across all pixels was " + m["Mean difference"] + "."}\n\n${green ? "Fade the mint mask in Inspect & count to check the underlying colors. This measurement uses visible light. NDVI also requires near-infrared data." : "Switch between A and B to check for a camera shift. Repeated orange edges around stable objects can be a sign of misalignment."}`;
  } else if (task === "statistics") {
    answer = `The darkest pixel measured ${m.Darkest} and the brightest ${m.Brightest}, a spread of ${m.Brightest - m.Darkest} on the 0–255 scale. Mean red, green and blue values were ${m["Mean RGB"]}. The standard deviation describes how far brightness typically varies from its mean. Resizing and exposure affect these display values.`;
  } else if (rankings?.length >= 2) {
    const [a, b] = rankings;
    const gap = (a.score - b.score).toFixed(3);
    const count = regions?.filter((r) => r.label === a.label).length;
    const caution =
      data.answer_status === "uncertain"
        ? "This ranking is inconclusive. "
        : "";
    answer =
      caution +
      `The top match, ${a.label}, scored ${a.score.toFixed(3)}. The runner-up, ${b.label}, scored ${b.score.toFixed(3)}. The gap is ${gap}. ` +
      (regions?.length
        ? `${count} of ${regions.length} overlapping local views also ranked ${a.label} first. This count cannot measure area. `
        : "") +
      "\n\nThe scores compare the available labels. They don’t give the probability that this answer is correct. Check a smaller area and compare the alternatives, especially if the scene mixes different land uses.";
  } else {
    answer = `${data.answer}\n\n${data.confidence_definition || "Check the result against the original image."}`;
  }
  if (kind === "reliability" && trace.warnings?.length)
    answer += "\n\n" + trace.warnings.join(" ");
  if (review?.count && kind !== "markers" && task !== "manual_count")
    answer += "\n\n" + manual;
  const model = "Report details";
  return {
    query,
    answer,
    model_used: model,
    status: "completed",
    inputs: [],
    used_images: [],
    confidence: null,
    evidence_image: null,
    confidence_definition:
      "Explanation based on the recorded report. No new inference.",
    trace: {
      query,
      task_detected: "chat",
      model_used: model,
      input_images: 0,
      source_report_id: source.id,
      source_task: task,
      latency_ms: performance.now() - start,
      timestamp_utc: new Date().toISOString(),
      warnings: [],
    },
  };
}
