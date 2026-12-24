export async function raster(file, max = 1024, region = null) {
  if (
    !file ||
    file.size > 25 * 1024 * 1024 ||
    !/\.(png|jpe?g)$/i.test(file.name)
  )
    throw Error("The browser preview supports PNG and JPEG only.");
  const bitmap = await createImageBitmap(file);
  let width = bitmap.width,
    height = bitmap.height;
  if (width * height > 25000000) {
    bitmap.close();
    throw Error("Image exceeds 25 megapixels.");
  }
  const pixels = region
    ? [
        Math.floor(width * region[0]),
        Math.floor(height * region[1]),
        Math.ceil(width * region[2]),
        Math.ceil(height * region[3]),
      ]
    : [0, 0, width, height];
  width = pixels[2] - pixels[0];
  height = pixels[3] - pixels[1];
  const scale = Math.min(1, max / Math.max(width, height));
  const canvas = document.createElement("canvas");
  canvas.width = Math.max(1, Math.round(width * scale));
  canvas.height = Math.max(1, Math.round(height * scale));
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(
    bitmap,
    pixels[0],
    pixels[1],
    width,
    height,
    0,
    0,
    canvas.width,
    canvas.height,
  );
  bitmap.close();
  return { canvas, ctx, width, height, pixels };
}
export function resized(a, w, h) {
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  const ctx = c.getContext("2d");
  ctx.drawImage(a.canvas, 0, 0, w, h);
  return ctx.getImageData(0, 0, w, h);
}

export function sceneSubject(query) {
  const match = query
    .trim()
    .toLowerCase()
    .match(
      /^is (?:this|the) (?:(?:image|scene|area|view) )?(?:mostly |mainly )?(?:an? )?(annual crops|forest|herbaceous vegetation|highway|industrial|pasture|permanent crops|residential|river|sea or lake)(?: area)?[?.!]*$/,
    );
  return match?.[1];
}

export function requestTask(query) {
  if (
    /^(?:please )?(?:align (?:and compare |& compare )?(?:the |these |both )?(?:images|scenes|photos)|align (?:and|&) compare|aligned (?:pixel )?difference[s]?|correct (?:small )?shifts?)[.!?]*$/i.test(
      query.trim(),
    )
  )
    return "aligned";
  if (
    /^(?:please )?(?:how many|count)(?: the)? (?:buildings|houses|trees|cars|trucks|boats|vehicles|roads|planes|airplanes|fields|bridges|ships|objects|features|structures)(?: are there| are visible| can you see)?(?: in (?:the|this) (?:image|view|photo))?[.!?]*$/i.test(
      query.trim(),
    )
  )
    return "manual_count";
  if (sceneSubject(query)) return "scene";
  if (/green (cover|excess|pixels)|excess green|greenness/i.test(query))
    return /\b(change[ds]?|gain(ed)?|loss|lost|increase[ds]?|decrease[ds]?|compare|before|after|between|over time|difference)\b/i.test(
      query,
    )
      ? "green_change"
      : "green";
  if (
    /pixel (difference|change)|what changed|compare (these |the )?(images|scenes)/i.test(
      query,
    )
  )
    return "difference";
  if (/brightness|contrast|statistics|luminance|mean rgb/i.test(query))
    return "statistics";
  if (/composite/i.test(query)) return "composite";
  if (
    /^(?:what is this|analy[sz]e (?:this |the )?(?:scene|image|photo)|describe this)[.?!]*$|classify|land[ -](use|cover)|scene matches|what (is visible|type of scene|is in (this|the) image|can you see)|describe (this|the) (scene|image)/i.test(
      query,
    )
  )
    return "scene";
  return null;
}
export function measure(task, a, b, body) {
  const w = a.canvas.width,
    h = a.canvas.height,
    n = w * h;
  let pixels = a.ctx.getImageData(0, 0, w, h),
    data = pixels.data,
    sum = 0,
    sum2 = 0,
    diff = 0,
    before = 0,
    after = 0,
    gained = 0,
    lost = 0,
    marked = 0,
    rgb = [0, 0, 0],
    low = 255,
    high = 0;
  const second = b ? resized(b, w, h).data : null,
    light = (r, g, b) => Math.round(0.299 * r + 0.587 * g + 0.114 * b);
  let answer = "",
    definition = "",
    metrics = {
      Source: a.width + " × " + a.height,
      "Analysis grid": w + " × " + h,
    };
  const zones = ["upper left", "upper right", "lower left", "lower right"].map(
    (name) => ({ name, n: 0, marked: 0, luma: 0 }),
  );
  for (let i = 0; i < data.length; i += 4) {
    const r = data[i],
      g = data[i + 1],
      b = data[i + 2],
      l = light(r, g, b);
    const z =
      zones[
        Number((i / 4) % w >= w / 2) +
          2 * Number(Math.floor(i / (4 * w)) >= h / 2)
      ];
    z.n++;
    z.luma += l;
    rgb[0] += r;
    rgb[1] += g;
    rgb[2] += b;
    sum += l;
    sum2 += l * l;
    low = Math.min(low, l);
    high = Math.max(high, l);
    if (task === "statistics") continue;
    if (task === "composite") {
      const l2 = light(second[i], second[i + 1], second[i + 2]),
        firstSar = body.get("modality1") === "SAR";
      data[i] = firstSar ? l : l2;
      data[i + 1] = data[i + 2] = firstSar ? l2 : l;
      continue;
    }
    let on = false,
      base = [r, g, b],
      color = [63, 255, 166];
    if (task === "green") {
      on = 2 * g - r - b > 30;
    } else if (task === "green_change") {
      const wasGreen = 2 * g - r - b > 30;
      const nowGreen = 2 * second[i + 1] - second[i] - second[i + 2] > 30;
      before += Number(wasGreen);
      after += Number(nowGreen);
      gained += Number(!wasGreen && nowGreen);
      lost += Number(wasGreen && !nowGreen);
      base = [second[i], second[i + 1], second[i + 2]];
      on = wasGreen !== nowGreen;
      if (wasGreen) color = [241, 108, 149];
    } else {
      const d =
        (Math.abs(r - second[i]) +
          Math.abs(g - second[i + 1]) +
          Math.abs(b - second[i + 2])) /
        3;
      diff += d;
      on = d > 30;
      base = [second[i], second[i + 1], second[i + 2]];
      color = [255, 126, 50];
    }
    if (on) {
      marked++;
      z.marked++;
    }
    for (let j = 0; j < 3; j++)
      data[i + j] = on
        ? Math.round(0.686 * color[j] + 0.314 * base[j])
        : base[j];
  }
  if (task === "statistics") {
    answer =
      "Average brightness is " +
      (sum / n).toFixed(1) +
      " on a 0–255 scale. Standard deviation " +
      Math.sqrt(Math.max(0, sum2 / n - (sum / n) ** 2)).toFixed(1) +
      ".";
    metrics["Mean RGB"] = rgb.map((v) => (v / n).toFixed(1)).join(" / ");
    metrics.Darkest = low;
    metrics.Brightest = high;
    definition =
      "Computed on the browser-decoded RGB display preview. No reflectance calibration.";
  } else if (task === "composite") {
    answer =
      "Red shows stronger radar intensity relative to optical brightness. Cyan shows the reverse. Pale gray or white indicates similar brightness in both channels. Check the alignment before interpreting colored edges.";
    definition =
      "Browser false-color composite. Channels have different scales.";
  } else if (task === "green_change") {
    const percent = (count) => ((100 * count) / n).toFixed(2) + "%";
    answer = `Visible green went from ${percent(before)} in A to ${percent(after)} in B. The net change was ${after >= before ? "+" : ""}${((100 * (after - before)) / n).toFixed(2)} percentage points.`;
    answer += ` New green pixels account for ${percent(gained)} of the image and losses for ${percent(lost)}. Check the mint and pink areas for seasonal or lighting differences.`;
    Object.assign(metrics, {
      "Green in A": percent(before),
      "Green in B": percent(after),
      "Marked pixels": marked.toLocaleString() + " / " + n.toLocaleString(),
      Gained: percent(gained),
      Lost: percent(lost),
    });
    definition =
      "Mint marks new green pixels and pink marks losses on B. Both use 2G − R − B > 30. This measures display color only. Check registration, lighting and season before interpreting a change.";
  } else {
    answer =
      ((100 * marked) / n).toFixed(2) +
      "% of preview pixels " +
      (task === "green"
        ? "show excess green."
        : "exceed the change threshold.");
    metrics["Marked pixels"] =
      marked.toLocaleString() + " / " + n.toLocaleString();
    if (task === "difference")
      metrics["Mean difference"] = (diff / n).toFixed(1) + " / 255";
    definition =
      task === "green"
        ? "Mint marks 2G − R − B > 30. Color cannot establish vegetation health."
        : "Orange marks RGB mean absolute difference > 30. Resizing does not align scenes.";
  }
  if (task === "statistics")
    answer += ` Brightness ranges from ${low} to ${high}. A wider spread indicates more variation in light and dark tones.`;
  if (task === "green")
    answer +=
      " Mint highlights pixels with a strong green component. The mask can include painted surfaces as well as plants.";
  if (task === "difference")
    answer += ` The average channel difference is ${(diff / n).toFixed(1)} out of 255. Check the orange areas for movement, shadows or misalignment before inferring a physical change.`;
  if (task !== "composite" && zones.every((z) => z.n)) {
    const value = (z) =>
      task === "statistics" ? z.luma / z.n : (100 * z.marked) / z.n;
    const [best, , , last] = zones.sort((a, b) => value(b) - value(a));
    if (value(best) - value(last) > 1) {
      const describe = (z) =>
        `${value(z).toFixed(1)}${task === "statistics" ? "" : "%"} in the ${z.name}`;
      answer += ` Comparing quarters of the image, ${task === "statistics" ? "average brightness" : "the share of highlighted pixels"} ranges from ${describe(last)} to ${describe(best)}.`;
    }
  }
  a.ctx.putImageData(pixels, 0, 0);
  return { answer, metrics, confidence_definition: definition };
}
