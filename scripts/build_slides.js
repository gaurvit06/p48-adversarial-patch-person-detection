// Build the 10-slide deck from results/final/metrics.json so slide numbers equal the report's.
// All text is >= 24 pt and slides use bullets only (course rule).
// Usage: TEAM="Name (Roll)" REPO="https://github.com/.../..." node scripts/build_slides.js out.pptx
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");

const ROOT = path.resolve(__dirname, "..");
const M = JSON.parse(fs.readFileSync(path.join(ROOT, "results/final/metrics.json"), "utf8"));
const RUN = JSON.parse(fs.readFileSync(path.join(ROOT, "results/final/run.json"), "utf8"));
const TRAIN = JSON.parse(fs.readFileSync(path.join(ROOT, "results/patches/yolo_s48/run.json"), "utf8"));
const OUT = process.argv[2] || path.join(ROOT, "P48_slides.pptx");
const TEAM = process.env.TEAM || "Gaurvit Joshi (1024170145)";
const REPO = process.env.REPO || "github.com/gaurvit06/p48-adversarial-patch-person-detection";

const D = { n: "YOLOv8n", s: "YOLOv8s", f: "Faster R-CNN" };
const ap = (d, c) => (100 * M[D[d]][c].person_ap).toFixed(1);
const asr = (d, c) => (100 * M[D[d]][c].attack_success_rate).toFixed(1);
const fp = (d, c) => M[D[d]][c].fixed.fp;
const seeds = (d) => ["yolo_s48", "yolo_s1", "yolo_s2"].map((c) => 100 * M[D[d]][c].attack_success_rate);

const NAVY = "14213D", INK = "1F2937", ORANGE = "F26B38", STEEL = "5B6B84", WHITE = "FFFFFF", TEAL = "1F7A8C";
const pres = new pptxgen();
pres.layout = "LAYOUT_16x9"; // 10 x 5.625 in
pres.title = "P48 adversarial patch attack and defence";
pres.theme = { headFontFace: "Cambria", bodyFontFace: "Calibri" };

function title(slide, text, dark = false) {
  slide.addText(text, { x: 0.5, y: 0.25, w: 9, h: 0.8, fontFace: "Cambria", fontSize: 32, bold: true, color: dark ? WHITE : NAVY, isTextBox: true, margin: 0 });
}
function bullets(slide, items, o) {
  const color = (o && o.color) || INK;
  slide.addText(
    items.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < items.length - 1, paraSpaceAfter: 6 } })),
    Object.assign({ fontFace: "Calibri", fontSize: 24, color, valign: "top", isTextBox: true, margin: 0 }, o)
  );
}
function stat(slide, x, y, w, big, small, color = ORANGE) {
  slide.addText(big, { x, y, w, h: 0.9, fontFace: "Cambria", fontSize: 54, bold: true, color, isTextBox: true, margin: 0 });
  slide.addText(small, { x, y: y + 0.95, w, h: 1.5, fontFace: "Calibri", fontSize: 24, color: STEEL, valign: "top", isTextBox: true, margin: 0 });
}
const chartBase = {
  showLegend: true, legendPos: "b", legendFontSize: 24, legendColor: INK, catAxisLabelFontSize: 24, catAxisLabelColor: INK,
  valAxisLabelFontSize: 24, valAxisLabelColor: INK, valAxisMaxVal: 100, valGridLine: { color: "E2E8F0", size: 0.5 }, catGridLine: { style: "none" },
};

// 1 Title and problem
let s = pres.addSlide();
s.background = { color: NAVY };
s.addText("P48: Adversarial patch attack and defence on person detectors", { x: 0.6, y: 0.4, w: 8.8, h: 1.4, fontFace: "Cambria", fontSize: 36, bold: true, color: WHITE, isTextBox: true, margin: 0 });
bullets(s, ["A printed patch can hide a person from a detector", "Optimise one, measure transfer, evaluate a defence"], { x: 0.6, y: 2.0, w: 8.8, h: 1.6, color: "CBD5E1" });
s.addText(TEAM + " | UCS532", { x: 0.6, y: 3.9, w: 8.8, h: 0.5, fontFace: "Calibri", fontSize: 24, color: "CBD5E1", isTextBox: true, margin: 0 });
s.addText("Digital experiments only", { x: 0.6, y: 4.5, w: 8.8, h: 0.5, fontFace: "Calibri", fontSize: 24, italic: true, color: ORANGE, isTextBox: true, margin: 0 });

// 2 Baseline and the gap
s = pres.addSlide(); s.background = { color: WHITE };
title(s, "Baseline and the gap");
bullets(s, ["Baseline: Thys et al. 2019, patch vs YOLOv2 on INRIA", "Their paper: poor transfer to Faster R-CNN, no numbers", "Gap: YOLOv8, two-way transfer, defences"], { x: 0.5, y: 1.3, w: 5.5, h: 3.8 });
stat(s, 6.3, 1.4, 3.3, "26-39%", "recall left on YOLOv2 (noise patch: 87%)");

// 3 Method
s = pres.addSlide(); s.background = { color: WHITE };
title(s, "Method");
bullets(s, [
  "Patch side = 20% of box diagonal, on every person",
  "Adam on pixels lowers detector score, plus smoothness",
  "YOLO loss: top person score",
  "Faster R-CNN loss: person logit minus best rival",
  "Test: 3 detectors, gray and noise controls, JPEG, blur",
], { x: 0.5, y: 1.2, w: 9, h: 4.1 });

// 4 Setup
s = pres.addSlide(); s.background = { color: WHITE };
title(s, "Setup");
bullets(s, [
  `INRIA: ${TRAIN.train_scenes} train, ${TRAIN.val_scenes} validation positive scenes`,
  `Test: 90 positive + 70 negative scenes, ${RUN.people} people`,
  "YOLOv8n, YOLOv8s, Faster R-CNN R50-FPN",
  "mAP = AP50-95; ASR: confidence 0.50, IoU 0.50",
  "Seeds 48, 1, 2; RTX 4050",
], { x: 0.5, y: 1.2, w: 9, h: 4.1 });

// 5 Main table (24 pt)
s = pres.addSlide(); s.background = { color: WHITE };
title(s, "mAP: clean, attacked, defended");
const hdr = (t) => ({ text: t, options: { bold: true, color: WHITE, fill: { color: NAVY }, align: "center", fontSize: 24 } });
const cell = (t, o = {}) => ({ text: String(t), options: Object.assign({ align: "center", fontSize: 24, color: INK }, o) });
const rows = [[hdr("Target, patch"), hdr("Clean"), hdr("Attacked"), hdr("+JPEG"), hdr("+blur")]];
[["n", "yolo_s48", "YOLOv8n, YOLO"], ["f", "frcnn_s48", "F-RCNN, F-RCNN"], ["f", "yolo_s48", "F-RCNN, YOLO"], ["n", "frcnn_s48", "YOLOv8n, F-RCNN"]].forEach(([d, p, label]) => {
  rows.push([cell(label, { align: "left" }), cell(ap(d, "clean")), cell(ap(d, p), { bold: true, color: ORANGE }), cell(ap(d, p + "+jpeg")), cell(ap(d, p + "+blur"))]);
});
s.addTable(rows, { x: 0.5, y: 1.15, w: 9, colW: [3.5, 1.2, 1.9, 1.2, 1.2], rowH: 0.62, border: { type: "solid", pt: 0.75, color: "CBD5E1" }, fontFace: "Calibri" });
bullets(s, ["mAP %. Defences do not restore mAP"], { x: 0.5, y: 4.6, w: 9, h: 0.7 });

// 6 Transfer
s = pres.addSlide(); s.background = { color: WHITE };
title(s, "Transfer: attack success rate (%)");
const cats = ["YOLOv8n", "YOLOv8s", "F-RCNN"];
const series = (c) => ["n", "s", "f"].map((d) => +asr(d, c));
s.addChart(pres.charts.BAR, [
  { name: "YOLO patch", labels: cats, values: series("yolo_s48") },
  { name: "F-RCNN patch", labels: cats, values: series("frcnn_s48") },
  { name: "Gray square", labels: cats, values: series("gray_patch") },
], Object.assign({ x: 0.5, y: 1.0, w: 9, h: 3.6, barDir: "col", barGrouping: "clustered", chartColors: [ORANGE, TEAL, "9AA5B8"], showValue: true, dataLabelFontSize: 24, dataLabelColor: INK, dataLabelFormatCode: "0" }, chartBase));
bullets(s, ["F-RCNN patch hits YOLO; YOLO patch barely hits F-RCNN"], { x: 0.5, y: 4.65, w: 9, h: 0.8 });

// 7 Ablation
s = pres.addSlide(); s.background = { color: WHITE };
title(s, "Ablation: patch size and tilt");
const sizes = ["10%", "15%", "20%", "30%"];
const sw = (d, p) => [p + "@scale010", p + "@scale015", p, p + "@scale030"].map((c) => +asr(d, c));
s.addChart(pres.charts.LINE, [
  { name: "YOLO to n", labels: sizes, values: sw("n", "yolo_s48") },
  { name: "YOLO to F", labels: sizes, values: sw("f", "yolo_s48") },
  { name: "F to F", labels: sizes, values: sw("f", "frcnn_s48") },
], Object.assign({ x: 0.5, y: 0.95, w: 9, h: 2.9, chartColors: [ORANGE, "9AA5B8", TEAL], lineSize: 3, lineDataSymbolSize: 8 }, chartBase));
bullets(s, ["x: patch side, % of box diagonal; A to B: patch on A, test on B", `60 degree tilt: ${asr("n", "yolo_s48@tilt60")}% (untilted ${asr("n", "yolo_s48")}%)`, `Gray square at 30%: ${asr("n", "gray_patch@scale030")}%`], { x: 0.5, y: 3.85, w: 9, h: 1.65 });

// 8 Failure cases
s = pres.addSlide(); s.background = { color: WHITE };
title(s, "Failure cases");
const sd = seeds("n");
bullets(s, [
  `10% patch: ${asr("n", "yolo_s48@scale010")}% success`,
  `30 degree tilt: ${asr("n", "yolo_s48@tilt30")}% success`,
  `False boxes: ${fp("n", "clean")} to ${fp("n", "yolo_s48")}`,
  `Seeds: ${Math.min(...sd).toFixed(1)}-${Math.max(...sd).toFixed(1)}% success`,
], { x: 0.5, y: 1.2, w: 4.7, h: 4.0 });
s.addImage({ path: path.join(ROOT, "results/final/examples.png"), x: 5.3, y: 1.1, w: 4.2, h: 2.5, sizing: { type: "contain", w: 4.2, h: 2.5 } });
bullets(s, ["Clean, YOLO patch, F-RCNN patch", "Green YOLOv8n, red F-RCNN"], { x: 5.3, y: 3.7, w: 4.3, h: 1.7 });

// 9 Extension
s = pres.addSlide(); s.background = { color: WHITE };
title(s, "Our extension beyond the baseline");
bullets(s, [
  "Two-way transfer: new Faster R-CNN attack",
  "Three seeds: run-to-run spread",
  "Size, tilt, rotation, brightness, person height",
  "Negative result: JPEG and blur do not defend",
], { x: 0.5, y: 1.3, w: 9, h: 3.8 });

// 10 Limitations and repository
s = pres.addSlide(); s.background = { color: NAVY };
title(s, "Limitations and repository", true);
bullets(s, [
  "Digital edits only; no printing or camera",
  `${RUN.people} people: wide intervals`,
  "Defences are not adaptive",
  "Patch size comes from ground-truth boxes",
  REPO,
], { x: 0.5, y: 1.2, w: 9, h: 4.1, color: WHITE });

pres.writeFile({ fileName: OUT }).then(() => console.log("Wrote", OUT));
