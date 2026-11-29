// Build the 10-slide deck from results/final/metrics.json so slide numbers equal the report's.
// Usage: TEAM="Name (Roll)" REPO="https://github.com/.../..." node scripts/build_slides.js out.pptx
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");

const ROOT = path.resolve(__dirname, "..");
const M = JSON.parse(fs.readFileSync(path.join(ROOT, "results/final/metrics.json"), "utf8"));
const RUN = JSON.parse(fs.readFileSync(path.join(ROOT, "results/final/run.json"), "utf8"));
const OUT = process.argv[2] || path.join(ROOT, "P48_slides.pptx");
const TEAM = process.env.TEAM || "Team name, roll numbers";
const REPO = process.env.REPO || "https://github.com/gaurvit06/p48-adversarial-patch-person-detection";

const DET = { n: "YOLOv8n", s: "YOLOv8s", f: "Faster R-CNN" };
const D = { n: "YOLOv8n", s: "YOLOv8s", f: "Faster R-CNN" };
const ap = (d, c) => (100 * M[D[d]][c].person_ap).toFixed(1);
const asr = (d, c) => (100 * M[D[d]][c].attack_success_rate).toFixed(1);
const ci = (d, c) => M[D[d]][c].attack_success_rate_ci95.map((v) => (100 * v).toFixed(0)).join("-");
const fp = (d, c) => M[D[d]][c].fixed.fp;
const seeds = (d) => ["yolo_s48", "yolo_s1", "yolo_s2"].map((c) => 100 * M[D[d]][c].attack_success_rate);
const lo = (a) => Math.min(...a).toFixed(0), hi = (a) => Math.max(...a).toFixed(0);

// Palette: ink navy dominant, signal orange accent, off-white content background.
const NAVY = "14213D", INK = "1F2937", ORANGE = "F26B38", MIST = "EEF1F6", STEEL = "5B6B84", WHITE = "FFFFFF", TEAL = "1F7A8C";
const pres = new pptxgen();
pres.layout = "LAYOUT_16x9"; // 10 x 5.625 in
pres.title = "P48 adversarial patch attack and defence";
pres.theme = { headFontFace: "Cambria", bodyFontFace: "Calibri" };

function title(slide, text, dark = false) {
  slide.addText(text, { x: 0.5, y: 0.3, w: 9, h: 0.8, fontFace: "Cambria", fontSize: 32, bold: true, color: dark ? WHITE : NAVY, isTextBox: true, margin: 0 });
}
function bullets(slide, items, o) {
  slide.addText(
    items.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < items.length - 1, paraSpaceAfter: 8 } })),
    Object.assign({ fontFace: "Calibri", fontSize: 24, color: INK, valign: "top", isTextBox: true, margin: 0 }, o)
  );
}
function card(slide, x, y, w, h, head, body) {
  slide.addShape(pres.ShapeType.roundRect, { x, y, w, h, fill: { color: MIST }, line: { color: MIST }, rectRadius: 0.08 });
  slide.addText(head, { x: x + 0.2, y: y + 0.12, w: w - 0.4, h: 0.45, fontFace: "Cambria", fontSize: 24, bold: true, color: ORANGE, isTextBox: true, margin: 0 });
  slide.addText(body, { x: x + 0.2, y: y + 0.65, w: w - 0.4, h: h - 0.75, fontFace: "Calibri", fontSize: 24, color: INK, valign: "top", isTextBox: true, margin: 0 });
}
function stat(slide, x, y, w, big, small, color = ORANGE) {
  slide.addText(big, { x, y, w, h: 0.9, fontFace: "Cambria", fontSize: 54, bold: true, color, isTextBox: true, margin: 0 });
  slide.addText(small, { x, y: y + 0.95, w, h: 0.8, fontFace: "Calibri", fontSize: 20, color: STEEL, valign: "top", isTextBox: true, margin: 0 });
}

// 1 Title + problem
let s = pres.addSlide();
s.background = { color: NAVY };
s.addText("P48: Adversarial patch attack and defence on person detectors", { x: 0.6, y: 0.7, w: 8.8, h: 1.6, fontFace: "Cambria", fontSize: 38, bold: true, color: WHITE, isTextBox: true, margin: 0 });
s.addText("A printed patch can hide a person from a detector. Optimise one, measure transfer, evaluate a defence.", { x: 0.6, y: 2.5, w: 8.8, h: 1.1, fontFace: "Calibri", fontSize: 24, color: "CBD5E1", isTextBox: true, margin: 0, valign: "top" });
s.addText(TEAM + "   |   UCS532 Open Challenge", { x: 0.6, y: 4.5, w: 8.8, h: 0.4, fontFace: "Calibri", fontSize: 18, color: "CBD5E1", isTextBox: true, margin: 0 });
s.addText("Digital experiments only: nothing was printed or photographed", { x: 0.6, y: 4.9, w: 8.8, h: 0.4, fontFace: "Calibri", fontSize: 16, italic: true, color: ORANGE, isTextBox: true, margin: 0 });

// 2 Baseline and the gap
s = pres.addSlide(); s.background = { color: WHITE };
title(s, "Baseline and the gap");
bullets(s, ["Baseline: Thys et al. 2019, patch vs YOLOv2 on INRIA", "Their paper: poor transfer to Faster R-CNN, no numbers", "Gap: modern YOLOv8, measured two-way transfer, defences"], { x: 0.5, y: 1.4, w: 5.4, h: 3.6 });
stat(s, 6.3, 1.5, 3.2, "26-39%", "recall left on YOLOv2 by Thys et al. patches (noise: 87%)");

// 3 Method
s = pres.addSlide(); s.background = { color: WHITE };
title(s, "Method");
[["1", "Paste", "Patch on every person, 20% of box"], ["2", "Optimise", "Adam on pixels to lower detector score"], ["3", "Test", "3 detectors, controls, defences"]].forEach((c, i) => {
  const x = 0.5 + i * 3.05;
  s.addShape(pres.ShapeType.ellipse, { x, y: 1.5, w: 0.7, h: 0.7, fill: { color: ORANGE }, line: { color: ORANGE } });
  s.addText(c[0], { x, y: 1.5, w: 0.7, h: 0.7, fontFace: "Cambria", fontSize: 26, bold: true, color: WHITE, align: "center", valign: "middle", isTextBox: true, margin: 0 });
  s.addText(c[1], { x: x + 0.85, y: 1.5, w: 2, h: 0.7, fontFace: "Cambria", fontSize: 24, bold: true, color: NAVY, valign: "middle", isTextBox: true, margin: 0 });
  s.addText(c[2], { x, y: 2.4, w: 2.85, h: 1.9, fontFace: "Calibri", fontSize: 24, color: INK, valign: "top", isTextBox: true, margin: 0 });
});
s.addText("Faster R-CNN loss: person logit minus best rival.", { x: 0.5, y: 4.5, w: 9, h: 0.6, fontFace: "Calibri", fontSize: 24, italic: true, color: STEEL, isTextBox: true, margin: 0 });

// 4 Setup
s = pres.addSlide(); s.background = { color: WHITE };
title(s, "Setup");
card(s, 0.5, 1.3, 4.35, 1.75, "Data", `INRIA. Test: ${RUN.images} scenes, ${RUN.people} people`);
card(s, 5.15, 1.3, 4.35, 1.75, "Detectors", "YOLOv8n, YOLOv8s,\nFaster R-CNN");
card(s, 0.5, 3.25, 4.35, 1.75, "Metrics", "mAP; attack success rate");
card(s, 5.15, 3.25, 4.35, 1.75, "Seeds, hardware", "Seed 48 (+1, 2). RTX 4050");

// 5 Main table
s = pres.addSlide(); s.background = { color: WHITE };
title(s, "mAP: clean, attacked, defended");
const hdr = (t) => ({ text: t, options: { bold: true, color: WHITE, fill: { color: NAVY }, align: "center", fontSize: 20 } });
const cell = (t, o = {}) => ({ text: String(t), options: Object.assign({ align: "center", fontSize: 20, color: INK }, o) });
const rows = [[hdr("Target, patch"), hdr("Clean"), hdr("Attacked"), hdr("+JPEG"), hdr("+blur")]];
[["n", "yolo_s48", "YOLOv8n, YOLO patch"], ["f", "frcnn_s48", "F-RCNN, F-RCNN patch"], ["f", "yolo_s48", "F-RCNN, YOLO patch"], ["n", "frcnn_s48", "YOLOv8n, F-RCNN patch"]].forEach(([d, p, label]) => {
  rows.push([cell(label, { align: "left" }), cell(ap(d, "clean")), cell(ap(d, p), { bold: true, color: ORANGE }), cell(ap(d, p + "+jpeg")), cell(ap(d, p + "+blur"))]);
});
s.addTable(rows, { x: 0.5, y: 1.4, w: 9, colW: [3.5, 1.2, 1.7, 1.3, 1.3], rowH: 0.62, border: { type: "solid", pt: 0.75, color: "CBD5E1" }, fontFace: "Calibri" });
s.addText(`mAP in %. Defences do not restore mAP (non-adaptive).`, { x: 0.5, y: 4.8, w: 9, h: 0.5, fontFace: "Calibri", fontSize: 20, italic: true, color: STEEL, isTextBox: true, margin: 0 });

// 6 Transfer
s = pres.addSlide(); s.background = { color: WHITE };
title(s, "Transfer: attack success rate (%)");
const cats = ["YOLOv8n", "YOLOv8s", "Faster R-CNN"];
const series = (c) => ["n", "s", "f"].map((d) => +asr(d, c));
s.addChart(pres.charts.BAR, [
  { name: "YOLO patch", labels: cats, values: series("yolo_s48") },
  { name: "F-RCNN patch", labels: cats, values: series("frcnn_s48") },
  { name: "Gray square", labels: cats, values: series("gray_patch") },
], { x: 0.5, y: 1.2, w: 6.2, h: 3.9, barDir: "col", barGrouping: "clustered", chartColors: [ORANGE, TEAL, "9AA5B8"], showLegend: true, legendPos: "b", legendFontSize: 14, legendColor: INK, showValue: true, dataLabelFontSize: 12, dataLabelColor: INK, dataLabelFormatCode: "0", catAxisLabelFontSize: 14, catAxisLabelColor: INK, valAxisLabelFontSize: 12, valAxisLabelColor: INK, valAxisMaxVal: 100, valGridLine: { color: "E2E8F0", size: 0.5 }, catGridLine: { style: "none" } });
stat(s, 7.0, 1.5, 2.6, `${asr("f", "yolo_s48")}%`, "YOLO patch on Faster R-CNN");
stat(s, 7.0, 3.3, 2.6, `${asr("n", "frcnn_s48")}%`, "F-RCNN patch on YOLOv8n", TEAL);

// 7 Ablation
s = pres.addSlide(); s.background = { color: WHITE };
title(s, "Ablation: patch size and tilt");
const sizes = ["10%", "15%", "20%", "30%"];
const sw = (d, p) => [p + "@scale010", p + "@scale015", p, p + "@scale030"].map((c) => +asr(d, c));
s.addChart(pres.charts.LINE, [
  { name: "YOLO patch on YOLOv8n", labels: sizes, values: sw("n", "yolo_s48") },
  { name: "YOLO patch on F-RCNN", labels: sizes, values: sw("f", "yolo_s48") },
  { name: "F-RCNN patch on F-RCNN", labels: sizes, values: sw("f", "frcnn_s48") },
], { x: 0.5, y: 1.2, w: 5.8, h: 3.9, chartColors: [ORANGE, "9AA5B8", TEAL], lineSize: 3, lineDataSymbolSize: 8, showLegend: true, legendPos: "b", legendFontSize: 13, legendColor: INK, catAxisLabelFontSize: 14, catAxisLabelColor: INK, valAxisLabelFontSize: 12, valAxisLabelColor: INK, valAxisMaxVal: 100, valGridLine: { color: "E2E8F0", size: 0.5 }, catGridLine: { style: "none" }, showCatAxisTitle: true, catAxisTitle: "Patch side, % of box diagonal", catAxisTitleFontSize: 13, catAxisTitleColor: STEEL });
stat(s, 6.6, 1.3, 3, `${asr("n", "yolo_s48@tilt60")}%`, "YOLOv8n success at 60 degree tilt (untilted: " + asr("n", "yolo_s48") + "%)");
s.addText(`Gray square at 30% alone: ${asr("n", "gray_patch@scale030")}%`, { x: 6.6, y: 3.6, w: 3.1, h: 1.6, fontFace: "Calibri", fontSize: 20, italic: true, color: STEEL, valign: "top", isTextBox: true, margin: 0 });

// 8 Failure cases
s = pres.addSlide(); s.background = { color: WHITE };
title(s, "Failure cases");
bullets(s, [
  `10% patch: ${asr("n", "yolo_s48@scale010")}% success`,
  `30 degree tilt: ${asr("n", "yolo_s48@tilt30")}% success`,
  `False boxes: ${fp("n", "clean")} to ${fp("n", "yolo_s48")}`,
  `Seeds: ${lo(seeds("n"))}-${hi(seeds("n"))}% success`,
], { x: 0.5, y: 1.3, w: 4.7, h: 3.9, fontSize: 24 });
s.addImage({ path: path.join(ROOT, "results/final/examples.png"), x: 5.3, y: 1.3, w: 4.2, h: 3.3, sizing: { type: "contain", w: 4.2, h: 3.3 } });
s.addText("Clean, YOLO patch, F-RCNN patch. Green: YOLOv8n, red: F-RCNN", { x: 5.3, y: 4.7, w: 4.2, h: 0.5, fontFace: "Calibri", fontSize: 14, italic: true, color: STEEL, isTextBox: true, margin: 0 });

// 9 Extension
s = pres.addSlide(); s.background = { color: WHITE };
title(s, "Our extension beyond the baseline");
bullets(s, [
  "Two-way transfer: new Faster R-CNN logit-margin attack",
  "Three seeds: run-to-run spread",
  "Size, tilt and person-height analysis",
  "Negative result: JPEG and blur do not defend",
], { x: 0.5, y: 1.4, w: 9, h: 3.4 });

// 10 Limitations + repo
s = pres.addSlide(); s.background = { color: NAVY };
title(s, "Limitations and repository", true);
s.addText([
  { text: "Digital edits only; no printing or camera", options: { bullet: true, breakLine: true, paraSpaceAfter: 8 } },
  { text: `${RUN.people} people: wide intervals`, options: { bullet: true, breakLine: true, paraSpaceAfter: 8 } },
  { text: "Defences are not adaptive", options: { bullet: true, breakLine: true, paraSpaceAfter: 8 } },
  { text: "Patch size comes from ground-truth boxes", options: { bullet: true } },
], { x: 0.5, y: 1.3, w: 9, h: 2.6, fontFace: "Calibri", fontSize: 24, color: WHITE, valign: "top", isTextBox: true, margin: 0 });
s.addText(REPO, { x: 0.5, y: 4.4, w: 9, h: 0.6, fontFace: "Calibri", fontSize: 22, bold: true, color: ORANGE, isTextBox: true, margin: 0 });

pres.writeFile({ fileName: OUT }).then(() => console.log("Wrote", OUT));
