// The science tools share an upload contract but use different numbers of inputs.
export const modes = {
  auto: ["Auto detect", "orbit", "Route a question to a specialist", 0],
  chat: ["Chat", "send-horizontal", "Talk without sending images", 0],
  scene: [
    "Scene matches",
    "layers-2",
    "Rank aerial scene types and inspect local matches",
    1,
  ],
  manual_count: ["Count by hand","map-pin","Mark features and record a manual count",1],
  statistics: [
    "Image statistics",
    "chart-no-axes-column",
    "Measure brightness and contrast",
    1,
  ],
  green: ["Green cover", "leaf", "Map visible green excess", 1],
  green_change: [
    "Green cover change",
    "leaf",
    "Map gains and losses in visible green",
    2,
  ],
  aligned: ["Align & compare", "scan-line", "Correct small shifts between two optical images", 2],
  difference: [
    "Pixel difference",
    "columns-2",
    "Map RGB changes across aligned scenes",
    2,
  ],
  composite: [
    "Radar composite",
    "radar",
    "Combine optical and SAR intensities in false color",
    2,
  ],
  vqa: [
    "Ask a question",
    "scan-eye",
    "Answer a question about an optical scene",
    1,
  ],
  captioning: ["Scene description", "file-text", "Generate a short caption", 1],
  grounding: [
    "Locate features",
    "focus",
    "Find regions matching a description",
    1,
  ],
  change_detection: [
    "Change detection",
    "layers-2",
    "Compare visual features across dates",
    2,
  ],
  optical_sar: [
    "Optical + SAR",
    "radar",
    "Classify land cover using both sensors",
    2,
  ],
};
export const measurements = [
  "manual_count",
  "statistics",
  "green",
  "green_change",
  "aligned",
  "difference",
  "composite",
];
export const scenes = [
  ["Bahama Banks", "04 Mar 2024", "bahamas", "statistics"],
  ["Mount Everest", "05 Nov 2023", "everest", "statistics"],
  ["Nile Delta", "20 Jun 2024", "egypt", "green"],
  ["European Alps", "10 Aug 2024", "alps", "green"],
].map(([title, date, file, task]) => ({
  title,
  date,
  task,
  source: "Terra MODIS",
  urls: [`assets/scenes/${file}.jpg`],
}));
for (const [i, title] of [
  "Rural crossroads",
  "Field boundary",
  "Guatemala volcano",
].entries()) {
  scenes.push({
    title,
    source: i === 2 ? "xBD" : "S2Looking",
    date: "Before / after",
    task: "difference",
    urls: ["before", "after"].map(
      (t) => `samples/change_pair/pair_0${i + 1}_${t}.png`,
    ),
  });
}
for (const i of [1, 2, 3]) {
  scenes.push({
    title: `Sentinel pair 0${i}`,
    source: "BigEarthNet",
    date: "Optical / SAR",
    task: "composite",
    urls: ["optical", "sar"].map(
      (t) =>
        `samples/optical_sar_pair/pair_0${i}_${t}.${i === 3 ? "tif" : "png"}`,
    ),
  });
}
export const pages = {
  analysis: ["Analysis", "scan-line"],
  library: ["Image library", "images"],
  compare: ["Compare", "columns-2"],
  analytics: ["Analytics", "chart-no-axes-column"],
  history: ["History", "history"],
  saved: ["Saved reports", "bookmark"],
  guide: ["Field guide", "book-open"],
  settings: ["Settings", "settings"],
};
