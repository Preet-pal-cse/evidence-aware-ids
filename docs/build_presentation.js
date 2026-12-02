// Builds the Evidence-Aware IDS presentation (structured deck: theme, layouts, sections, notes).
const path = require("path");
const pptxgen = require("pptxgenjs");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const sharp = require("sharp");
const md = require("react-icons/md");
const { applyTheme } = require(process.env.SKILL_DIR + "/scripts/apply_theme.js");

const OUT = process.argv[2];
const SHOTS = process.argv[3];

const THEME = {
  name: "Evidence-Aware IDS",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "0B1730", lt1: "FFFFFF", dk2: "1E3A6B", lt2: "EEF2F8",
    accent1: "2F6FEB", accent2: "C9A227", accent3: "C7353B", accent4: "D9822B",
    accent5: "B8960F", accent6: "23855A", hlink: "2F6FEB", folHlink: "6B4FBB",
  },
};
const HEX = THEME.colors;
const MUTED = "5A6680";      // secondary text on light slides
const MUTED_DARK = "A9B6CF"; // secondary text on dark slides
const GRID = "D9E0EC";

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in
pres.title = "Evidence-Aware Network Intrusion Detection";
pres.subject = "Project presentation";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;
const W = 13.333, M = 0.6;

// ------------------------------------------------------------------ layouts
const footer = (dark) => [
  { text: { text: "Evidence-Aware Network Intrusion Detection", options: {
    x: M, y: 7.0, w: 7, h: 0.3, fontSize: 10, color: dark ? C.background2 : C.text2, margin: 0 } } },
];
pres.defineSlideMaster({
  title: "TITLE_DARK",
  background: { color: C.text1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 2.35, w: 11.5, h: 1.7, fontSize: 44, bold: true,
      color: C.background1, valign: "bottom", align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: M, y: 4.2, w: 9.6, h: 1.0, fontSize: 20,
      color: C.background2, valign: "top", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: C.background1 },
  margin: [0.6, 0.6, 0.7, 0.6],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 0.4, w: W - 2 * M, h: 0.85, fontSize: 32,
      bold: true, color: C.text1, valign: "middle", margin: 0 }, text: "" } },
    ...footer(false),
  ],
  slideNumber: { x: W - M - 0.6, y: 7.0, w: 0.6, h: 0.3, fontSize: 10, color: C.text2, align: "right" },
});
pres.defineSlideMaster({
  title: "CONTENT_DARK",
  background: { color: C.text1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 0.4, w: W - 2 * M, h: 0.85, fontSize: 32,
      bold: true, color: C.background1, valign: "middle", margin: 0 }, text: "" } },
    ...footer(true),
  ],
  slideNumber: { x: W - M - 0.6, y: 7.0, w: 0.6, h: 0.3, fontSize: 10, color: C.background2, align: "right" },
});

// ------------------------------------------------------------------ helpers
async function icon(name, hex, px = 256) {
  const svg = ReactDOMServer.renderToStaticMarkup(React.createElement(md[name], { color: "#" + hex, size: px }));
  const buf = await sharp(Buffer.from(svg)).resize(px, px).png().toBuffer();
  return "image/png;base64," + buf.toString("base64");
}
// Motif: white icon inside a solid circle.
async function iconBadge(slide, name, x, y, d, fill, id) {
  slide.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: fill }, line: { color: fill }, objectName: id + "-circle" });
  const pad = d * 0.22;
  slide.addImage({ data: await icon(name, "FFFFFF"), x: x + pad, y: y + pad, w: d - 2 * pad, h: d - 2 * pad, objectName: id + "-icon" });
}
const T = (slide, text, opts) => slide.addText(text, { isTextBox: true, margin: 0, fontSize: 16, color: C.text1, valign: "top", ...opts });
function card(slide, x, y, w, h, id, fill) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: fill || C.background2 },
    line: { color: fill || C.background2 }, objectName: id });
}
const chartText = { catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt",
  legendFontFace: "+mn-lt", titleFontFace: "+mn-lt" };

function content(section, title) {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: section });
  s.addText(title, { placeholder: "title" });
  return s;
}

(async () => {
  // ================================================================ INTRODUCTION
  pres.addSection({ title: "Introduction" });
  {
    const s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Introduction" });
    s.addText("Evidence-Aware Network Intrusion Detection", { placeholder: "title" });
    s.addText("Machine-learning threat detection that checks its evidence and its own model before it acts",
      { placeholder: "body" });
    await iconBadge(s, "MdOutlineShield", M, 1.15, 0.95, C.accent1, "title-shield");
    T(s, "Project presentation  ·  29 November 2026  ·  Dataset: UNSW-NB15", { x: M, y: 6.35, w: 9, h: 0.4, fontSize: 14,
      color: C.accent2, objectName: "title-meta" });
    s.addNotes("Introduce the project: an intrusion detection system that, unlike conventional detectors, checks whether the data it receives and the model it uses can be trusted before recommending an automated action.");
  }
  {
    const s = content("Introduction", "Automated detectors trust their input blindly");
    const cols = [
      { icon: "MdReportProblem", fill: C.accent3, head: "Corrupted telemetry",
        body: "Sensors drop fields, overflow counters and report impossible values. Standard pipelines silently fill the gaps and still output a confident verdict." },
      { icon: "MdTravelExplore", fill: C.accent4, head: "Unfamiliar networks",
        body: "A model trained on one network can be confidently wrong on another, because some of what it learned belongs to the original environment." },
    ];
    for (let i = 0; i < 2; i++) {
      const x = M + i * 6.17, c = cols[i];
      card(s, x, 1.6, 5.87, 3.35, `problem-card-${i}`);
      await iconBadge(s, c.icon, x + 0.35, 1.9, 0.75, c.fill, `problem-${i}`);
      T(s, c.head, { x: x + 0.35, y: 2.85, w: 5.2, h: 0.5, fontSize: 22, bold: true, objectName: `problem-head-${i}` });
      T(s, c.body, { x: x + 0.35, y: 3.4, w: 5.2, h: 1.4, fontSize: 16, color: C.text2, objectName: `problem-body-${i}` });
    }
    T(s, [
      { text: "Result: ", options: { bold: true } },
      { text: "false alarms reach analysts, and real attacks are closed as harmless, with no warning that the input was bad." },
    ], { x: M, y: 5.3, w: W - 2 * M, h: 0.5, fontSize: 18, objectName: "problem-result" });
    T(s, "Question addressed: when can an automated intrusion-detection verdict be trusted enough to act on without a human?",
      { x: M, y: 5.95, w: W - 2 * M, h: 0.6, fontSize: 18, italic: true, color: C.accent1, objectName: "problem-question" });
    s.addNotes("Two failure modes. Corrupted telemetry: real sensors lose packets and fields, and median imputation hides that. Unfamiliar networks: a model can learn shortcuts specific to its training network. Both lead to confident but wrong automated decisions.");
  }
  {
    const s = content("Introduction", "Check the evidence and the model before acting");
    const stages = [
      ["Flow source", "CSV, dataset replay or live capture", false],
      ["Schema mapping", "19 canonical features", false],
      ["Evidence checker", "21 rules on raw values", true],
      ["Applicability guard", "Is the flow like the training data?", true],
      ["Detection model", "Random Forest (primary)", false],
      ["Decision policy", "Four response tiers", false],
      ["Output", "Console, alerts, audit trail", false],
    ];
    const bw = 1.55, gap = 0.18, y = 2.2;
    stages.forEach(([h, b, key], i) => {
      const x = M + i * (bw + gap);
      s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w: bw, h: 1.9, rectRadius: 0.08,
        fill: { color: key ? C.accent1 : C.background2 }, line: { color: key ? C.accent1 : C.background2 }, objectName: `stage-${i}` });
      T(s, h, { x: x + 0.12, y: y + 0.2, w: bw - 0.24, h: 0.7, fontSize: 15, bold: true, color: key ? C.background1 : C.text1,
        objectName: `stage-head-${i}` });
      T(s, b, { x: x + 0.12, y: y + 0.95, w: bw - 0.24, h: 0.85, fontSize: 12, color: key ? C.background1 : C.text2,
        objectName: `stage-body-${i}` });
      if (i < stages.length - 1) {
        s.addShape(pres.shapes.ISOSCELES_TRIANGLE, { x: x + bw + 0.02, y: y + 0.88, w: 0.14, h: 0.14, rotate: 90,
          fill: { color: C.text2 }, line: { color: C.text2 }, objectName: `arrow-${i}` });
      }
    });
    T(s, "Blue stages are this project's contribution beyond a conventional ML detector.",
      { x: M, y: 4.3, w: 8, h: 0.4, fontSize: 13, color: C.text2, objectName: "pipeline-note" });
    const points = [
      ["Before the model:", " every flow's raw telemetry is checked and scored for reliability, with each defect explained."],
      ["Alongside the model:", " the guard flags traffic unlike anything the model was trained on."],
      ["At the decision:", " automated escalation or closure happens only when both checks pass; everything else goes to an analyst."],
    ];
    T(s, points.flatMap(([a, b], i) => [
      { text: a, options: { bold: true, bullet: true, breakLine: false } },
      { text: b, options: { breakLine: i < points.length - 1 } },
    ]), { x: M, y: 4.9, w: W - 2 * M, h: 1.8, fontSize: 16, paraSpaceAfter: 6, objectName: "pipeline-points" });
    s.addNotes("Walk the pipeline left to right. The two highlighted stages are the novelty: an evidence checker that runs before imputation, and a model applicability guard. The policy then combines attack probability with both checks.");
  }
  {
    const s = content("Introduction", "Results at a glance");
    const stats = [
      ["0.921", "F1 score on the official UNSW-NB15 test set", C.accent1],
      ["0.980", "ROC-AUC, Random Forest", C.accent1],
      ["99.9%", "of corrupted flows flagged before the model", C.accent6],
      ["93.3%", "of corrupted flows kept away from automated action", C.accent6],
      ["0.86%", "of attacks auto-closed as harmless", C.accent3],
      ["1.50%", "of benign flows auto-escalated", C.accent3],
    ];
    const cw = 3.85, ch = 2.25;
    stats.forEach(([v, l, col], i) => {
      const x = M + (i % 3) * (cw + 0.3), y = 1.6 + Math.floor(i / 3) * (ch + 0.3);
      card(s, x, y, cw, ch, `stat-card-${i}`);
      T(s, v, { x: x + 0.3, y: y + 0.25, w: cw - 0.6, h: 1.0, fontSize: 48, bold: true, color: col, fontFace: "Cambria",
        objectName: `stat-value-${i}` });
      T(s, l, { x: x + 0.3, y: y + 1.3, w: cw - 0.6, h: 0.8, fontSize: 15, color: C.text2, objectName: `stat-label-${i}` });
    });
    T(s, "All figures: official UNSW-NB15 test partition, 82,332 flows, never used for training.",
      { x: M, y: 6.55, w: W - 2 * M, h: 0.35, fontSize: 12, color: C.text2, objectName: "stat-source" });
    s.addNotes("Headline numbers. Detection quality is in line with published UNSW-NB15 results. The distinctive results are the robustness numbers: almost all corrupted flows are detected, and automated errors stay around one percent.");
  }

  // ================================================================ HOW IT WORKS
  pres.addSection({ title: "How it works" });
  {
    const s = content("How it works", "Trained on the official UNSW-NB15 benchmark");
    s.addTable([
      [{ text: "Partition", options: { bold: true, color: C.background1, fill: { color: C.text1 } } },
       { text: "Flows", options: { bold: true, color: C.background1, fill: { color: C.text1 }, align: "right" } },
       { text: "Benign", options: { bold: true, color: C.background1, fill: { color: C.text1 }, align: "right" } },
       { text: "Attack", options: { bold: true, color: C.background1, fill: { color: C.text1 }, align: "right" } }],
      ["Training", { text: "175,341", options: { align: "right" } }, { text: "56,000", options: { align: "right" } }, { text: "119,341", options: { align: "right" } }],
      ["Testing", { text: "82,332", options: { align: "right" } }, { text: "37,000", options: { align: "right" } }, { text: "45,332", options: { align: "right" } }],
    ], { x: M, y: 1.6, w: 6.4, colW: [1.6, 1.6, 1.6, 1.6], fontSize: 16, color: C.text1, border: { type: "solid", pt: 0.75, color: GRID },
      rowH: 0.5, objectName: "dataset-table" });
    T(s, [
      { text: "Nine attack families: ", options: { bold: true } },
      { text: "Generic, Exploits, Fuzzers, DoS, Reconnaissance, Analysis, Backdoor, Shellcode, Worms." },
    ], { x: M, y: 3.35, w: 6.4, h: 0.9, fontSize: 16, objectName: "dataset-families" });
    T(s, [
      { text: "Strict separation: ", options: { bold: true } },
      { text: "the test set is never used for training, threshold learning or calibration, so results are comparable with published work." },
    ], { x: M, y: 4.35, w: 6.4, h: 1.1, fontSize: 16, objectName: "dataset-separation" });
    // TTL callout
    const x = 7.5, w = W - M - x;
    card(s, x, 1.6, w, 4.9, "ttl-card");
    await iconBadge(s, "MdBlock", x + 0.35, 1.9, 0.7, C.accent4, "ttl");
    T(s, "Lab shortcut removed", { x: x + 1.25, y: 1.98, w: w - 1.5, h: 0.5, fontSize: 20, bold: true, objectName: "ttl-head" });
    T(s, "In UNSW-NB15 the packet TTL almost gives away the label: it reflects the lab's network layout, not attacker behaviour.",
      { x: x + 0.35, y: 2.8, w: w - 0.7, h: 1.0, fontSize: 15, color: C.text2, objectName: "ttl-body" });
    const pairs = [["31", "typical benign TTL"], ["254", "typical attack TTL"]];
    pairs.forEach(([v, l], i) => {
      T(s, v, { x: x + 0.35 + i * 2.5, y: 3.85, w: 2.2, h: 0.8, fontSize: 40, bold: true, color: C.accent4, fontFace: "Cambria",
        objectName: `ttl-val-${i}` });
      T(s, l, { x: x + 0.35 + i * 2.5, y: 4.65, w: 2.2, h: 0.4, fontSize: 13, color: C.text2, objectName: `ttl-lbl-${i}` });
    });
    T(s, "TTL is withheld from the models. Cost: F1 0.925 → 0.921. Gain: a detector that does not depend on one lab's topology.",
      { x: x + 0.35, y: 5.25, w: w - 0.7, h: 1.0, fontSize: 15, objectName: "ttl-result" });
    s.addNotes("UNSW-NB15 is a standard benchmark from UNSW Canberra. We use the official partitions unchanged. Important design choice: TTL values are an artefact of the lab, so we removed them from the models. We lose 0.4 F1 points but avoid a shortcut that would not transfer to any other network.");
  }
  {
    const s = content("How it works", "21 rules check every flow before the model sees it");
    const fams = [
      ["MdChecklist", "Completeness", "5 rules", "Missing critical fields, Inf values, overall missingness", C.accent1],
      ["MdStraighten", "Range", "6 rules", "Negative counters, invalid ports and TTLs, rates above a 100 Gbps link", C.accent2],
      ["MdBolt", "Physics", "5 rules", "Bytes without packets, rates that disagree with totals ÷ duration", C.accent4],
      ["MdLan", "Protocol", "5 rules", "TCP flags on UDP, ICMP with ports, service incompatible with protocol", C.accent3],
    ];
    const cw = 5.9, ch = 2.15;
    for (let i = 0; i < fams.length; i++) {
      const [ic, head, n, body, col] = fams[i];
      const x = M + (i % 2) * (cw + 0.33), y = 1.6 + Math.floor(i / 2) * (ch + 0.3);
      card(s, x, y, cw, ch, `family-card-${i}`);
      await iconBadge(s, ic, x + 0.3, y + 0.3, 0.7, col, `family-${i}`);
      T(s, head, { x: x + 1.2, y: y + 0.3, w: 3.0, h: 0.45, fontSize: 20, bold: true, objectName: `family-head-${i}` });
      T(s, n, { x: x + 1.2, y: y + 0.75, w: 3.0, h: 0.35, fontSize: 14, color: col, bold: true, objectName: `family-count-${i}` });
      T(s, body, { x: x + 0.3, y: y + 1.2, w: cw - 0.6, h: 0.8, fontSize: 15, color: C.text2, objectName: `family-body-${i}` });
    }
    T(s, "Reliability score = 1 − sum of rule penalties, bounded to [0, 1]. Fields a dataset never provides are marked absent, not missing.",
      { x: M, y: 6.5, w: W - 2 * M, h: 0.4, fontSize: 14, color: C.text2, objectName: "family-note" });
    s.addNotes("The evidence checker runs on raw values, before any imputation, so defects cannot be hidden. Each rule that fires records a rule ID, severity, penalty and a plain-language message, which the analyst sees in the console.");
  }
  {
    const s = content("How it works", "The guard knows when the model is out of its depth");
    const cmp = [["97.4%", "of official UNSW-NB15 test flows recognised as familiar", C.accent6],
                 ["8.1%", "of real laptop traffic recognised as familiar", C.accent3]];
    cmp.forEach(([v, l, col], i) => {
      const x = M + i * 3.2;
      card(s, x, 1.6, 2.95, 2.6, `guard-card-${i}`);
      T(s, v, { x: x + 0.3, y: 1.85, w: 2.4, h: 1.0, fontSize: 48, bold: true, color: col, fontFace: "Cambria", objectName: `guard-val-${i}` });
      T(s, l, { x: x + 0.3, y: 2.95, w: 2.4, h: 1.1, fontSize: 15, color: C.text2, objectName: `guard-lbl-${i}` });
    });
    T(s, [
      { text: "How it works", options: { bold: true, breakLine: true, fontSize: 20 } },
      { text: "Each flow's distance to its 5 nearest training flows is measured in the model's own feature space.", options: { bullet: true, breakLine: true } },
      { text: "Beyond the 99th percentile of familiar traffic, the flow gets a critical MODEL_OUT_OF_DOMAIN finding.", options: { bullet: true, breakLine: true } },
      { text: "Critical findings always block automated action, so unfamiliar traffic goes to an analyst.", options: { bullet: true } },
    ], { x: 7.3, y: 1.6, w: W - M - 7.3, h: 2.9, fontSize: 16, paraSpaceAfter: 8, objectName: "guard-how" });
    card(s, M, 4.75, W - 2 * M, 1.4, "guard-why", C.background2);
    await iconBadge(s, "MdRadar", M + 0.3, 5.1, 0.7, C.accent1, "guard");
    T(s, "Why it matters: without the guard, ordinary laptop traffic such as HTTPS and a ping to a public DNS server was auto-escalated as an attack. With the guard, about 9 in 10 of those flows go to an analyst instead.",
      { x: M + 1.25, y: 4.95, w: W - 2 * M - 1.6, h: 1.0, fontSize: 16, valign: "middle", objectName: "guard-why-text" });
    s.addNotes("This is the second trust check. We discovered the problem when testing live capture: the UNSW-trained model labelled normal laptop traffic as attacks. The guard measures how unusual a flow is compared with the training data and routes unfamiliar flows to analysts.");
  }
  {
    const s = content("How it works", "Four response tiers; only trusted verdicts act automatically");
    const hdr = (t) => ({ text: t, options: { bold: true, color: C.background1, fill: { color: C.text1 }, align: "center", valign: "middle" } });
    const cell = (t, fill, col) => ({ text: t, options: { bold: true, fill: { color: fill }, color: col, align: "center", valign: "middle" } });
    const T1 = cell("Tier 1 · Auto-escalate", "FBE7E8", C.accent3), T2 = cell("Tier 2 · Manual triage", "FBEEDF", C.accent4);
    const T3 = cell("Tier 3 · Monitor & enrich", "F8F1D3", C.accent5), T4 = cell("Tier 4 · Benign close", "E2F3EA", C.accent6);
    const rowh = (t) => ({ text: t, options: { bold: true, color: C.text1, fill: { color: C.background2 }, valign: "middle" } });
    s.addTable([
      [hdr("Attack probability  ×  evidence"), hdr("Reliability ≥ 0.80, no critical finding"), hdr("Reliability 0.55 – 0.80"), hdr("Reliability < 0.55 or critical finding")],
      [rowh("High (≥ prob_high)"), T1, T2, T2],
      [rowh("Ambiguous"), T2, T3, T3],
      [rowh("Low (< prob_low)"), T4, T4, T3],
    ], { x: M, y: 1.6, w: W - 2 * M, colW: [2.9, 3.05, 3.05, 3.133], rowH: [0.75, 0.85, 0.85, 0.85], fontSize: 15,
      border: { type: "solid", pt: 2, color: "FFFFFF" }, objectName: "policy-matrix" });
    T(s, [
      { text: "Only Tier 1 and Tier 4 are automated. ", options: { bold: true } },
      { text: "Any critical finding, including an unfamiliar-traffic finding, blocks both, so the system never acts alone on evidence it cannot trust." },
    ], { x: M, y: 5.25, w: W - 2 * M, h: 0.7, fontSize: 17, objectName: "policy-note" });
    T(s, "Severity score per tier: Tier 1 85–100 · Tier 2 60–85 · Tier 3 25–60 · Tier 4 0–20, so the analyst queue sorts without overlap.",
      { x: M, y: 6.1, w: W - 2 * M, h: 0.5, fontSize: 14, color: C.text2, objectName: "policy-severity" });
    s.addNotes("The policy is fully transparent. Read across: a high attack probability is escalated automatically only when the evidence is reliable and there is no critical finding; otherwise it goes to manual triage. A low probability is closed automatically only on acceptable evidence.");
  }
  {
    const s = content("How it works", "Thresholds are learned, not guessed");
    const cols = [
      { head: "Before: set by hand", rows: [["prob_high", "0.75"], ["prob_low", "0.35"], ["Attacks auto-closed", "1.8%"], ["Benign auto-escalated", "1.8%"]], fill: C.background2, col: C.text1 },
      { head: "Now: learned per model", rows: [["prob_high", "0.750"], ["prob_low", "0.302"], ["Attacks auto-closed", "0.86%"], ["Benign auto-escalated", "1.50%"]], fill: C.accent1, col: C.background1 },
    ];
    cols.forEach((c, i) => {
      const x = M + i * 3.85;
      s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.6, w: 3.55, h: 4.3, rectRadius: 0.08, fill: { color: c.fill }, line: { color: c.fill },
        objectName: `thr-card-${i}` });
      T(s, c.head, { x: x + 0.3, y: 1.85, w: 3.0, h: 0.5, fontSize: 19, bold: true, color: c.col, objectName: `thr-head-${i}` });
      c.rows.forEach(([k, v], j) => {
        T(s, k, { x: x + 0.3, y: 2.6 + j * 0.8, w: 3.0, h: 0.3, fontSize: 13, color: c.col, objectName: `thr-k-${i}-${j}` });
        T(s, v, { x: x + 0.3, y: 2.88 + j * 0.8, w: 3.0, h: 0.45, fontSize: 24, bold: true, color: c.col, fontFace: "Cambria",
          objectName: `thr-v-${i}-${j}` });
      });
    });
    T(s, [
      { text: "Method", options: { bold: true, fontSize: 20, breakLine: true } },
      { text: "3-fold out-of-fold predictions on the training data only.", options: { bullet: true, breakLine: true } },
      { text: "Targets: at most 1% of benign flows auto-escalated and at most 1% of attacks auto-closed.", options: { bullet: true, breakLine: true } },
      { text: "Final model then trained on 100% of the training data.", options: { bullet: true, breakLine: true } },
      { text: "Missed attacks that are closed automatically fell by half on the unseen test set.", options: { bullet: true } },
    ], { x: 8.5, y: 1.6, w: W - M - 8.5, h: 4.3, fontSize: 16, paraSpaceAfter: 8, objectName: "thr-method" });
    s.addNotes("Policy thresholds used to be chosen by hand. Now each model learns them from its own out-of-fold predictions with explicit error budgets. Comparison is for Random Forest on the official test set; the earlier version also used the TTL shortcut.");
  }

  // ================================================================ SYSTEM IN OPERATION
  pres.addSection({ title: "System in operation" });
  {
    const s = content("System in operation", "Real-time monitoring: dataset replay and live capture");
    s.addImage({ path: path.join(SHOTS, "live.png"), x: M, y: 1.55, w: 7.68, h: 4.8, objectName: "live-screenshot",
      altText: "Live monitoring view of the dashboard streaming UNSW-NB15 flows" });
    const x = 8.6, w = W - M - x;
    const items = [
      ["MdSensors", "Two sources", "Replay of the test set at 5–500 flows/s, or live packet capture from a network card."],
      ["MdTimer", "Fast verdicts", "Captured flows are scored when idle 3 s, at 8 s age, or 1 s after a TCP close."],
      ["MdNotificationsActive", "Alerts that last", "Every decision saved per session; Tier 1 alerts as SIEM-ready JSON, optional webhook."],
    ];
    for (let i = 0; i < items.length; i++) {
      const [ic, h, b] = items[i], y = 1.6 + i * 1.6;
      await iconBadge(s, ic, x, y, 0.6, C.accent1, `live-${i}`);
      T(s, h, { x: x + 0.8, y: y + 0.02, w: w - 0.8, h: 0.4, fontSize: 18, bold: true, objectName: `live-head-${i}` });
      T(s, b, { x: x + 0.8, y: y + 0.45, w: w - 0.8, h: 1.0, fontSize: 14, color: C.text2, objectName: `live-body-${i}` });
    }
    T(s, "Tested at about 330 flows/s on a laptop; the evidence checker alone handles about 5,200 flows/s per CPU core.",
      { x: M, y: 6.45, w: W - 2 * M, h: 0.4, fontSize: 13, color: C.text2, objectName: "live-perf" });
    s.addNotes("Live demonstration slide. In replay mode we can inject sensor faults and attack bursts while it runs, and compare every verdict with ground truth. Live capture reads real packets with Npcap and scapy. Sessions and alerts are written to disk.");
  }
  {
    const s = content("System in operation", "The analyst console explains every verdict");
    s.addImage({ path: path.join(SHOTS, "investigate.png"), x: M, y: 1.55, w: 6.82, h: 4.8, objectName: "console-screenshot",
      altText: "Flow investigation view with verdict, evidence assessment and feature contributions" });
    const views = [
      ["Executive overview", "Key figures, written summary, tier mix"],
      ["Triage queue", "Flows ranked by severity, filters, export"],
      ["Flow investigation", "Verdict, rule findings, feature contributions"],
      ["Model assurance", "Clean vs. degraded metrics, confusion matrices"],
      ["Audit trail", "Every decision and analyst verdict, CSV / JSON"],
      ["Live monitoring", "Real-time timeline and alert feed"],
    ];
    const x = 7.75, w = W - M - x;
    s.addTable(views.map(([a, b]) => [{ text: a, options: { bold: true } }, { text: b, options: { color: C.text2 } }]),
      { x, y: 1.6, w, colW: [1.95, w - 1.95], fontSize: 14, color: C.text1, rowH: 0.62, valign: "middle",
        border: { type: "solid", pt: 0.75, color: GRID }, objectName: "console-views" });
    T(s, "Each flow shows why it was flagged: which evidence rules fired and which features pushed the attack score up.",
      { x, y: 5.6, w, h: 0.8, fontSize: 14, color: C.text2, objectName: "console-note" });
    s.addNotes("The console is built for SOC analysts and for decision-makers. Show the flow investigation view: the recommended action, the rationale, the evidence findings and the feature contributions that explain the score.");
  }

  // ================================================================ RESULTS
  pres.addSection({ title: "Results" });
  {
    const s = content("Results", "Random Forest leads on the official test set");
    s.addChart(pres.charts.BAR, [
      { name: "Random Forest", labels: ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"], values: [0.911, 0.902, 0.942, 0.921, 0.980] },
      { name: "Gradient Boosting", labels: ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"], values: [0.908, 0.899, 0.938, 0.918, 0.980] },
      { name: "Logistic Regression", labels: ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"], values: [0.770, 0.757, 0.859, 0.805, 0.900] },
    ], { x: M, y: 1.5, w: 8.3, h: 5.1, barDir: "col", barGrouping: "clustered", barGapWidthPct: 60,
      chartColors: [HEX.accent1, "8BA3CF", "C5CEDD"], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00",
      dataLabelFontSize: 9, dataLabelColor: HEX.dk2, valAxisMinVal: 0, valAxisMaxVal: 1, valAxisLabelFormatCode: "0.0",
      catAxisLabelColor: HEX.dk2, valAxisLabelColor: MUTED, catAxisLabelFontSize: 12, valAxisLabelFontSize: 11,
      valGridLine: { color: GRID, size: 0.5 }, catGridLine: { style: "none" }, showLegend: true, legendPos: "t", legendFontSize: 12,
      legendColor: HEX.dk2, showTitle: false, objectName: "chart-models", ...chartText });
    const x = 9.3, w = W - M - x;
    T(s, [
      { text: "Random Forest is the primary model", options: { bold: true, breakLine: true, fontSize: 18 } },
      { text: "F1 0.921 and ROC-AUC 0.980 on 82,332 unseen flows.", options: { bullet: true, breakLine: true } },
      { text: "Gradient Boosting is almost identical (F1 0.918).", options: { bullet: true, breakLine: true } },
      { text: "Logistic Regression cannot capture the non-linear patterns and serves as the baseline.", options: { bullet: true, breakLine: true } },
      { text: "Confusion matrix: 42,691 attacks caught, 32,343 benign correctly passed.", options: { bullet: true } },
    ], { x, y: 1.6, w, h: 4.9, fontSize: 15, paraSpaceAfter: 8, objectName: "models-commentary" });
    s.addNotes("Detection quality at the standard 0.5 threshold. These numbers are consistent with published results on the official UNSW-NB15 split, which is known to be harder than random splits.");
  }
  {
    const s = content("Results", "Seven of nine attack types detected at 97% or better");
    const cats = [["Analysis", 100.0], ["Worms", 100.0], ["Generic", 99.7], ["Backdoor", 99.5], ["Reconnaissance", 99.0],
      ["DoS", 98.1], ["Exploits", 97.2], ["Normal (benign)", 87.4], ["Shellcode", 75.4], ["Fuzzers", 65.8]].reverse();
    s.addChart(pres.charts.BAR, [{ name: "Correctly classified (%)", labels: cats.map(c => c[0]), values: cats.map(c => c[1]) }],
      { x: M, y: 1.5, w: 8.3, h: 5.15, barDir: "bar", barGapWidthPct: 45, chartColors: [HEX.accent1],
        showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: '0.0"%"', dataLabelFontSize: 11, dataLabelColor: HEX.dk2,
        valAxisMinVal: 0, valAxisMaxVal: 110, valAxisMajorUnit: 25, valAxisLabelFormatCode: '0"%"', valAxisHidden: true,
        catAxisLabelColor: HEX.dk2, catAxisLabelFontSize: 12, valGridLine: { style: "none" }, catGridLine: { style: "none" },
        showLegend: false, objectName: "chart-categories", ...chartText });
    const x = 9.3, w = W - M - x;
    card(s, x, 1.6, w, 2.4, "cat-strong");
    T(s, [
      { text: "Strong", options: { bold: true, color: C.accent6, breakLine: true, fontSize: 18 } },
      { text: "Generic, Exploits, DoS, Reconnaissance, Backdoor, Analysis and Worms are all detected at 97–100%.", options: {} },
    ], { x: x + 0.3, y: 1.85, w: w - 0.6, h: 1.95, fontSize: 15, objectName: "cat-strong-text" });
    card(s, x, 4.2, w, 2.4, "cat-weak");
    T(s, [
      { text: "Hardest", options: { bold: true, color: C.accent4, breakLine: true, fontSize: 18 } },
      { text: "Fuzzers (65.8%) and Shellcode (75.4%) look like ordinary traffic at the flow level. These are the target of future work.", options: {} },
    ], { x: x + 0.3, y: 4.45, w: w - 0.6, h: 1.95, fontSize: 15, objectName: "cat-weak-text" });
    s.addNotes("Per-category detection for Random Forest on the test set. For the Normal row the bar is the share of benign flows correctly passed. Be open about Fuzzers and Shellcode.");
  }
  {
    const s = content("Results", "Corrupted data is caught before it causes harm");
    s.addChart(pres.charts.BAR, [
      { name: "Tier 1 · Auto-escalate", labels: ["34.8% corrupted", "Clean data"], values: [32.2, 47.6] },
      { name: "Tier 2 · Manual triage", labels: ["34.8% corrupted", "Clean data"], values: [29.8, 23.2] },
      { name: "Tier 3 · Monitor", labels: ["34.8% corrupted", "Clean data"], values: [18.7, 1.2] },
      { name: "Tier 4 · Benign close", labels: ["34.8% corrupted", "Clean data"], values: [19.4, 28.0] },
    ], { x: M, y: 1.5, w: 7.6, h: 3.4, barDir: "bar", barGrouping: "percentStacked", barGapWidthPct: 40,
      chartColors: [HEX.accent3, HEX.accent4, HEX.accent5, HEX.accent6], showValue: true, dataLabelPosition: "ctr",
      dataLabelFormatCode: '0"%"', dataLabelFontSize: 11, dataLabelColor: "FFFFFF", valAxisHidden: true,
      catAxisLabelColor: HEX.dk2, catAxisLabelFontSize: 13, valGridLine: { style: "none" }, catGridLine: { style: "none" },
      showLegend: true, legendPos: "b", legendFontSize: 12, legendColor: HEX.dk2, objectName: "chart-tiers", ...chartText });
    T(s, "Share of flows in each tier, Random Forest. Under corruption, flows move out of the automated tiers (1 and 4) into analyst review.",
      { x: M, y: 4.95, w: 7.6, h: 0.6, fontSize: 13, color: C.text2, objectName: "tiers-caption" });
    const stats = [["0.921 → 0.893", "F1, clean → corrupted"], ["99.9%", "of corrupted flows flagged"], ["93.3%", "of corrupted flows kept from automated action"]];
    stats.forEach(([v, l], i) => {
      const y = 1.6 + i * 1.65, x = 8.75, w = W - M - x;
      card(s, x, y, w, 1.45, `robust-card-${i}`);
      T(s, v, { x: x + 0.3, y: y + 0.18, w: w - 0.6, h: 0.65, fontSize: 30, bold: true, color: C.accent1, fontFace: "Cambria",
        objectName: `robust-val-${i}` });
      T(s, l, { x: x + 0.3, y: y + 0.88, w: w - 0.6, h: 0.45, fontSize: 14, color: C.text2, objectName: `robust-lbl-${i}` });
    });
    T(s, "Test: 28,629 of 82,332 flows corrupted with missing fields, out-of-range values, physics violations and protocol breaks.",
      { x: M, y: 5.8, w: 7.6, h: 0.7, fontSize: 14, objectName: "robust-setup" });
    s.addNotes("Robustness experiment: about a third of the test flows were deliberately corrupted. F1 drops by less than 0.03, the checker catches almost every corrupted flow, and the policy keeps 93 percent of them away from automated decisions.");
  }
  {
    const s = content("Results", "Automated mistakes stay close to 1%");
    const hdr = (t, a) => ({ text: t, options: { bold: true, color: C.background1, fill: { color: C.text1 }, align: a || "right" } });
    const r = (t, b) => ({ text: t, options: { align: "right", bold: !!b } });
    s.addTable([
      [hdr("Model", "left"), hdr("Benign auto-escalated"), hdr("Attacks auto-closed"), hdr("…on corrupted data"), hdr("…on corrupted data")],
      [{ text: "Random Forest", options: { bold: true, fill: { color: "E3ECFC" } } }, { ...r("1.50%", 1), options: { align: "right", bold: true, fill: { color: "E3ECFC" } } },
       { text: "0.86%", options: { align: "right", bold: true, fill: { color: "E3ECFC" } } }, { text: "1.03%", options: { align: "right", fill: { color: "E3ECFC" } } },
       { text: "0.59%", options: { align: "right", fill: { color: "E3ECFC" } } }],
      ["Gradient Boosting", r("2.04%"), r("1.01%"), r("1.44%"), r("0.77%")],
      ["Logistic Regression", r("0.61%"), r("1.25%"), r("0.59%"), r("2.03%")],
    ], { x: M, y: 1.6, w: W - 2 * M, colW: [3.0, 2.28, 2.28, 2.28, 2.293], rowH: 0.6, fontSize: 16, color: C.text1,
      border: { type: "solid", pt: 0.75, color: GRID }, objectName: "safety-table" });
    T(s, "Columns 4 and 5 repeat the two error rates on the 34.8%-corrupted test data.",
      { x: M, y: 4.15, w: W - 2 * M, h: 0.4, fontSize: 13, color: C.text2, objectName: "safety-caption" });
    card(s, M, 4.8, W - 2 * M, 1.7, "safety-callout");
    await iconBadge(s, "MdPersonSearch", M + 0.3, 5.15, 0.75, C.accent1, "safety");
    T(s, [
      { text: "12.6% → 1.50%.  ", options: { bold: true, color: C.accent1, fontSize: 24, fontFace: "Cambria" } },
      { text: "At a plain 0.5 threshold Random Forest misjudges 12.6% of benign flows. The policy sends the uncertain ones to analysts, so only 1.50% are escalated automatically." },
    ], { x: M + 1.35, y: 5.0, w: W - 2 * M - 1.7, h: 1.35, fontSize: 16, valign: "middle", objectName: "safety-callout-text" });
    s.addNotes("These are the errors that matter for automation: escalating harmless traffic and closing real attacks. Under corruption both rates fall further, because unreliable evidence moves flows into analyst review.");
  }
  {
    const s = content("Results", "44 automated tests, all passing");
    s.addChart(pres.charts.BAR, [{ name: "Tests", labels: ["Evidence checker", "Decision policy", "Real-time streaming", "Thresholds, models, alerts", "Web engine parity", "Dashboard"].reverse(),
      values: [11, 10, 7, 7, 6, 3].reverse() }], { x: M, y: 1.5, w: 7.4, h: 4.2, barDir: "bar", barGapWidthPct: 45, chartColors: [HEX.accent6],
      showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 12, dataLabelColor: HEX.dk2, valAxisHidden: true, valAxisMinVal: 0, valAxisMaxVal: 14,
      catAxisLabelColor: HEX.dk2, catAxisLabelFontSize: 13, valGridLine: { style: "none" }, catGridLine: { style: "none" },
      showLegend: false, objectName: "chart-tests", ...chartText });
    const x = 8.4, w = W - M - x;
    await iconBadge(s, "MdBugReport", x, 1.6, 0.65, C.accent4, "tests");
    T(s, "Defects found by the tests, then fixed", { x: x + 0.85, y: 1.65, w: w - 0.85, h: 0.6, fontSize: 18, bold: true, objectName: "tests-head" });
    T(s, [
      { text: "Threshold rounding could exceed the 1% error budget by 0.02 points.", options: { bullet: true, breakLine: true } },
      { text: "Missing values were written to alert files as NaN, which is not valid JSON for SIEM tools.", options: { bullet: true } },
    ], { x, y: 2.5, w, h: 2.2, fontSize: 15, paraSpaceAfter: 8, objectName: "tests-bugs" });
    T(s, "Dashboard tests drive the real application headlessly: every view renders, every model can be selected, and live replay streams flows.",
      { x: M, y: 5.9, w: W - 2 * M, h: 0.7, fontSize: 14, color: C.text2, objectName: "tests-note" });
    s.addNotes("Testing covers every rule family, every policy tier, the streaming engine, threshold learning, alert files and the user interface itself. The tests found two genuine defects, both fixed.");
  }

  // ================================================================ CONCLUSION
  pres.addSection({ title: "Conclusion" });
  {
    const s = content("Conclusion", "Limitations we report openly");
    const lim = [
      ["MdDataset", "One dataset from 2015", "No cross-dataset validation yet."],
      ["MdDevices", "Live capture is a demonstration", "Trustworthy verdicts on a new network need labelled local traffic."],
      ["MdWarningAmber", "Two hard attack types", "Fuzzers 65.8% and Shellcode 75.4%."],
      ["MdScience", "Synthetic sensor faults", "Real failures may differ from the simulated ones."],
      ["MdSpeed", "Laboratory scale", "About 5,000 flows/s per core, not an enterprise backbone."],
      ["MdPolicy", "Advisory only", "Recommends and alerts; no traffic blocking, no user login."],
    ];
    const cw = 3.85, ch = 2.2;
    for (let i = 0; i < lim.length; i++) {
      const [ic, h, b] = lim[i];
      const x = M + (i % 3) * (cw + 0.3), y = 1.6 + Math.floor(i / 3) * (ch + 0.3);
      card(s, x, y, cw, ch, `lim-card-${i}`);
      await iconBadge(s, ic, x + 0.3, y + 0.3, 0.6, C.text2, `lim-${i}`);
      T(s, h, { x: x + 0.3, y: y + 1.0, w: cw - 0.6, h: 0.45, fontSize: 17, bold: true, objectName: `lim-head-${i}` });
      T(s, b, { x: x + 0.3, y: y + 1.45, w: cw - 0.6, h: 0.65, fontSize: 14, color: C.text2, objectName: `lim-body-${i}` });
    }
    s.addNotes("Be candid about limitations; they are all documented in the report. The most important: verdicts on live traffic from a new network are not yet trustworthy, which is exactly why the applicability guard exists.");
  }
  {
    const s = content("Conclusion", "Next steps");
    const steps = [
      ["MdLayers", "Validate more widely", "CICIDS2017, CSE-CIC-IDS2018 and labelled traffic from the target network."],
      ["MdAutoGraph", "Adapt to a new network", "Local baseline learning for the guard and the models."],
      ["MdInsights", "Catch the hard attacks", "Payload and sequence features for Fuzzers and Shellcode."],
      ["MdHub", "Integrate and scale", "Parallel evidence checking, SIEM and firewall integration."],
      ["MdSecurity", "Deploy securely", "Single sign-on and role-based access for analyst teams."],
    ];
    for (let i = 0; i < steps.length; i++) {
      const [ic, h, b] = steps[i], y = 1.55 + i * 1.02;
      await iconBadge(s, ic, M, y, 0.7, C.accent1, `next-${i}`);
      T(s, h, { x: M + 0.95, y: y + 0.02, w: 3.6, h: 0.65, fontSize: 18, bold: true, valign: "middle", objectName: `next-head-${i}` });
      T(s, b, { x: 5.2, y: y + 0.02, w: W - M - 5.2, h: 0.65, fontSize: 16, color: C.text2, valign: "middle", objectName: `next-body-${i}` });
    }
    s.addNotes("Next steps follow directly from the limitations: broader validation, adaptation to a new network, better coverage of hard attack types, integration and secure deployment.");
  }
  {
    const s = pres.addSlide({ masterName: "CONTENT_DARK", sectionTitle: "Conclusion" });
    s.addText("Trust is checked before any automated action", { placeholder: "title" });
    const take = [
      ["MdVerified", "Accurate", "F1 0.921 and ROC-AUC 0.980 on the official UNSW-NB15 test set, without lab shortcuts."],
      ["MdOutlineShield", "Robust", "99.9% of corrupted flows flagged; 93.3% kept from automated action."],
      ["MdRadar", "Self-aware", "Recognises unfamiliar traffic and hands it to a person instead of guessing."],
    ];
    for (let i = 0; i < take.length; i++) {
      const [ic, h, b] = take[i], x = M + i * 4.15;
      await iconBadge(s, ic, x, 1.75, 0.8, C.accent1, `take-${i}`);
      T(s, h, { x, y: 2.8, w: 3.8, h: 0.55, fontSize: 24, bold: true, color: C.background1, objectName: `take-head-${i}` });
      T(s, b, { x, y: 3.4, w: 3.8, h: 1.3, fontSize: 16, color: MUTED_DARK, objectName: `take-body-${i}` });
    }
    T(s, "A working prototype for decision support, with a clear path to deployment through validation on the target network.",
      { x: M, y: 5.05, w: W - 2 * M, h: 0.7, fontSize: 18, italic: true, color: C.accent2, objectName: "conclusion-line" });
    T(s, "Thank you  ·  Questions welcome", { x: M, y: 6.05, w: W - 2 * M, h: 0.5, fontSize: 20, bold: true, color: C.background1,
      objectName: "conclusion-thanks" });
    s.addNotes("Close with the three takeaways: accurate, robust and self-aware. The core idea, checking evidence and model applicability before acting, is what makes automated decisions safer. Invite questions.");
  }

  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("written", OUT);
})().catch((e) => { console.error(e); process.exit(1); });
