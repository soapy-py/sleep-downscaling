const pptxgen = require("pptxgenjs");
const sizeOf = (p) => { const b = require("fs").readFileSync(p); return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) }; };
const pres = new pptxgen();
pres.defineLayout({ name: "POSTER", width: 48, height: 36 }); pres.layout = "POSTER";
pres.title = "How a Small Transformer Breaks and Recovers When Critical Weights Are Removed"; pres.author = "Sophie Chen";
pres.theme = { headFontFace: "Arial", bodyFontFace: "Arial" };
const s = pres.addSlide(); s.background = { color: "DCE6F2" };
const INK = "111827", BLUE = "0B4EA2", NAVY = "0A3A82", MUTE = "374151", WHITE = "FFFFFF", LINE = "B8C4D6";
const F = "Arial";
const T = (text, o) => s.addText(text, Object.assign({ fontFace: F, color: INK, margin: 0, valign: "top", isTextBox: true, fit: "none" }, o));
const M = 0.7, G = 0.45, PAD = 0.5, CW = (48 - 2 * M - 3 * G) / 4, IW = CW - 2 * PAD, Y0 = 5.2, END = 36 - M;
const X = [0, 1, 2, 3].map(i => M + i * (CW + G));
let BODY = 24; const HEAD = 34, CAP = 18, TAB = 19, GAP0 = 0.22;
const plain = (t) => typeof t === "string" ? t : t.map(r => r.text).join("");
const th = (t, pt, w, mult, bold) => { const cpl = w * 72 / (pt * (bold ? 0.53 : 0.475)); const lines = Math.ceil(plain(t).length / cpl); return lines * pt / 72 * 1.2 * (mult || 1.08) + 0.05; };
const B = (t) => ({ text: t, options: { bold: true } }), R = (t) => ({ text: t, options: {} });
const L = (t) => ({ text: t, options: { bold: true, color: BLUE } });
const title = (t) => ({ k: "title", t, h: th(t, HEAD, IW, 1.0, true) });
const p = (t, o) => { o = o || {}; const pt = o.fontSize || BODY; return { k: "p", t, o: Object.assign({ fontSize: pt }, o), h: th(t, pt, IW, 1.08, o.bold) }; };
const img = (path, alt, scale) => { const d = sizeOf(path); const w = IW * (scale || 1); return { k: "img", path, alt, w, h: w * d.h / d.w }; };
const fig = (n, t) => ({ k: "cap", pre: "Figure " + n + ": ", t, h: th("Figure " + n + ": " + t, CAP, IW, 1.05) });
const tabc = (n, t) => ({ k: "cap", pre: "Table " + n + ": ", t, h: th("Table " + n + ": " + t, CAP, IW, 1.05) });
const bl = (arr) => { const pt = BODY; const o = p(arr.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < arr.length - 1, paraSpaceAfter: 6 } }))); o.h = arr.reduce((a, t) => a + th(t, pt, IW - 0.5, 1.08) + 0.1, 0); return o; };
const nl = (arr) => { const pt = BODY; const o = p(arr.map((t, i) => ({ text: t, options: { bullet: { type: "number" }, breakLine: i < arr.length - 1, paraSpaceAfter: 4 } }))); o.h = arr.reduce((a, t) => a + th(t, pt, IW - 0.55, 1.08) + 0.07, 0); return o; };
const table = (rows, colW) => ({ k: "table", rows, colW, h: rows.length * 0.5 + 0.05 });
const qbox = (t) => ({ k: "qbox", t, h: th(t, BODY + 2, IW - 0.8, 1.05, true) + 0.5 });
const cardH = (items, gap) => 2 * PAD + items.reduce((a, it) => a + it.h, 0) + gap * (items.length - 1);
function drawCard(ci, y, items, gap) {
  const x = X[ci], ix = x + PAD, h = cardH(items, gap);
  s.addShape(pres.ShapeType.roundRect, { x, y, w: CW, h, fill: { color: WHITE }, line: { color: WHITE, width: 0 }, rectRadius: 0.18 });
  let cy = y + PAD;
  for (const it of items) {
    if (it.k === "title") T(it.t, { x: ix, y: cy, w: IW, h: it.h, fontSize: HEAD, bold: true, color: BLUE, lineSpacingMultiple: 1.0 });
    else if (it.k === "p") T(it.t, Object.assign({ x: ix, y: cy, w: IW, h: it.h, lineSpacingMultiple: 1.08 }, it.o));
    else if (it.k === "img") s.addImage({ path: it.path, x: ix + (IW - it.w) / 2, y: cy, w: it.w, h: it.h, altText: it.alt });
    else if (it.k === "cap") T([{ text: it.pre, options: { bold: true } }, { text: it.t, options: {} }], { x: ix, y: cy, w: IW, h: it.h, fontSize: CAP, lineSpacingMultiple: 1.05, color: MUTE });
    else if (it.k === "qbox") { s.addShape(pres.ShapeType.roundRect, { x: ix, y: cy, w: IW, h: it.h, fill: { color: "EEF4FB" }, line: { color: BLUE, width: 2.5 }, rectRadius: 0.2 }); s.addText(it.t, { x: ix + 0.4, y: cy, w: IW - 0.8, h: it.h, fontFace: F, fontSize: BODY + 2, bold: true, color: INK, valign: "middle", margin: 0, isTextBox: true }); }
    else if (it.k === "table") {
      const rows = it.rows.map((r, ri) => r.map((c, cj) => ({ text: String(c), options: { bold: ri === 0, color: INK, fill: { color: ri === 0 ? "E3EAF4" : WHITE }, align: cj === 0 ? "left" : "center", fontFace: F, fontSize: TAB, valign: "middle" } })));
      s.addTable(rows, { x: ix, y: cy, colW: it.colW.map(f => f * IW), rowH: 0.5, border: { type: "solid", color: LINE, pt: 0.75 }, margin: 0.06 });
    }
    cy += it.h + gap;
  }
  return y + h;
}
const AR = "→", MN = "−";
// ---------- content, as functions of BODY
const COLS = [
 () => [
  [title("Introduction"),
   p("This project started from sleep. The synaptic homeostasis hypothesis says that sleep scales all synapses down together, so strong ones stay strong relative to weak ones. I wanted to know if the way you shrink a transformer's weights matters when the amount of shrinking is the same."),
   p("It does, but not how I expected. One kind of shrinking broke the model, and when I traced the damage it came down to two single weights."),
   qbox("Main question: what happens when a transformer loses its most important weights, and can training repair it?"),
   p([L("My result: "), R("setting two weights (out of 494 million) to zero raises the loss from 2.95 to 9.86. After 300 training steps the loss is back to 2.69, and the two weights are still at zero.")])],
  [title("Background"),
   p([L("Weight decay. "), R("AdamW multiplies every weight by a number just under 1 at each step, so transformers already shrink their weights in proportion to their size.")]),
   p([L("Effective learning rate. "), R("With Adam the size of a step does not depend on the size of the weight, so a smaller matrix changes faster in relative terms. A shrink can then look like a learning-rate increase.")]),
   p([L("Super weights. "), R("Yu et al. (2024) found single weights in language models whose removal ruins the output. As far as I know, nobody has looked at two of them together or at training after removing them.")])],
  [title("Methods"),
   p([L("Shrinking. "), R("I bring each of the 168 attention and MLP matrices W to γ times its norm in one of four ways:")]),
   nl(["Scale:  W ← γW", "Subtract:  W ← sign(W) · max(|W| " + MN + " t, 0)", "Cap:  W ← clip(W, " + MN + "c, c)", "Cap, top spared:  same as 3, but the largest 0.01% of weights are left alone"]),
   img("k_shapes_def.png", "The four shrink methods drawn as functions of the original weight", 0.86),
   fig(1, "The four methods as functions of the original weight (dashed line is no change). t and c are solved per matrix so that all four remove the same amount of norm."),
   p([L("Zeroing. "), R("I set one entry of one matrix to 0 and change nothing else. I then record what the MLPs of layers 2 and 3 add to channel 62 of the residual stream at the first token.")]),
   p([L("Patching. "), R("I overwrite channel 62 after layer 3 with its value from another run.")]),
   p([L("Repair. "), R("After zeroing I train all weights (the zeroed ones too) for 300 steps on Wikipedia text with AdamW, learning rate 1e-5, batch 8, no weight decay.")])],
 ],
 () => [
  [title("Evaluation"),
   p([L("Model. "), R("Qwen2.5-0.5B base (24 layers, 494M weights). Qwen3-1.7B is a second model for Finding 1.")]),
   p([L("Metric. "), R("Cross-entropy loss per token on 50 held-out passages from each of four domains: Wikipedia, general web text, Python code and biomedical abstracts. The untouched model gets 2.95 on Wikipedia.")]),
   p([L("Error bars. "), R("95% paired bootstrap over passages. Training runs use 3 seeds, and seeds differ by about 0.01 in final loss.")])],
  [title("Finding 1: how you shrink matters more than how much"),
   img("a_shapes.png", "Loss increase against share of norm removed for four shrink methods in two models", 0.86),
   fig(2, "Loss increase on Wikipedia text against the share of each matrix's norm removed. Qwen3 has no error bars, and scaling was only measured at 10% (+0.06)."),
   p("With no training, capping the largest weights at 0.1% of the norm costs +3.83. Scaling every weight by the same factor costs nothing I can measure. If I leave the largest 0.01% of weights in each matrix alone (36,205 weights), 99% of the capping damage goes away. The order of the four methods is the same on Python code and in Qwen3.")],
  [title("Finding 2: two weights carry most of the damage"),
   p("The capping damage comes from the MLP output matrices of layers 2 and 3, so I zeroed the largest weight in each (" + MN + "0.449 and " + MN + "0.520)."),
   img("d_two.png", "Loss increase from zeroing each weight alone and both together", 0.76),
   fig(3, "Loss increase with no training. The dashed bar is what the two separate costs add up to."),
   p("Zeroing both costs 4.4 times the sum of zeroing each one alone. To check that these two are special, I zeroed other pairs from the same two matrices."),
   img("j_controls.png", "Loss increase from zeroing other pairs of weights in the same two matrices", 0.84),
   fig(4, "Other pairs, one weight from each matrix. None costs more than +0.05.")],
 ],
 () => [
  [title("Finding 3: the damage goes through one channel"),
   p("Both weights sit in row 62 of their matrix, which means both write into channel 62 of the residual stream."),
   img("e_channel.png", "What layers 2 and 3 write into channel 62 with the single weights zeroed", 0.86),
   fig(5, "What each MLP writes into channel 62 when I zero the weights (mean of 50 passages). The loss is above each bar."),
   p("With one weight gone the channel keeps 50% or 68% of its value. With both gone it keeps 11%. To test if this is what breaks the model, I overwrote channel 62 after layer 3 at the first token."),
   img("p_patch.png", "Loss increase when channel 62 is put back in the damaged model or damaged in the healthy model", 0.96),
   fig(6, "Patching channel 62 after layer 3 at the first token. Error bars are 95% intervals."),
   p("Putting the healthy value back removes 91% of the damage. Giving a healthy model the damaged value causes 85% of it. So most of what the two weights do goes through this one number.")],
  [title("Finding 4: training repairs the loss but not the weights"),
   img("f_heal.png", "Loss before and after 300 training steps on Wikipedia and Python code", 0.86),
   fig(7, "Loss before and after 300 training steps on Wikipedia text. Each line is the mean of 3 seeds."),
   p("The model with both weights zeroed ends at 2.69 on Wikipedia, against 2.65 for an undamaged model trained the same way. The two weights are free to move and they stay at zero. The signal in channel 62 does not come back either, so the model learns to work without it."),
   table([["Training step", "0", "25", "100", "300"], ["Layer-2 weight", "0", MN + "0.00016", MN + "0.00021", MN + "0.00021"], ["Layer-3 weight", "0", MN + "0.00020", MN + "0.00029", MN + "0.00032"], ["Channel-62 signal", "194", "158", "91", "132"]], [0.34, 0.12, 0.18, 0.18, 0.18]),
   tabc(1, "The two zeroed weights and the channel-62 signal during training (mean of 3 seeds). The weights started at " + MN + "0.449 and " + MN + "0.520. The undamaged signal is about 1650.")],
 ],
 () => [
  [title("Finding 5: the repair is narrower than the damage"),
   p("I only trained on Wikipedia text. On the other three domains the damaged model stays further from the undamaged one, and Python code is the worst."),
   img("g_domains.png", "Loss above the undamaged model after training, by domain", 0.9),
   fig(8, "Final loss minus the undamaged model's final loss in each domain."),
   table([["Loss, step 0 " + AR + " 300", "Wikipedia", "General", "Code", "Biomed."], ["Nothing zeroed", "2.95 " + AR + " 2.65", "2.52 " + AR + " 2.71", "0.95 " + AR + " 1.01", "2.17 " + AR + " 2.33"], ["Layer-2 weight", "4.43 " + AR + " 2.67", "4.06 " + AR + " 2.81", "1.80 " + AR + " 1.20", "3.90 " + AR + " 2.41"], ["Both weights", "9.86 " + AR + " 2.69", "9.92 " + AR + " 3.12", "10.02 " + AR + " 3.06", "9.98 " + AR + " 2.62"]], [0.28, 0.18, 0.18, 0.18, 0.18]),
   tabc(2, "Loss before and after training in all four domains (mean of 3 seeds).")],
  [title("Other results"),
   p([L("No shrink helped later training. "), R("I shrank the model each way and then trained for 300 steps. The unshrunk model ended lowest in all 3 seeds. Weight norms did not grow during fine-tuning, so there was nothing for a sleep-like shrink to undo.")]),
   p([L("A shrink is not only a learning-rate change. "), R("Scaling queries up and keys down by the same factor leaves the output unchanged, and it trains just like its learning-rate control. A plain shrink of queries and keys ends 0.02 to 0.05 worse in Qwen2.5.")])],
  [title("Limitations"),
   bl(["I found this pair in one model. Qwen3-1.7B has no such pair. Qwen2.5-1.5B has the same kind of channel, written by layers 1 and 2 with about five weights each, but removing 99% of it costs only +0.09 and the two layers do not combine like this.",
       "I measure and patch channel 62 after layer 3 only. I have not traced which later layers read it.",
       "At learning rate 1e-5 a weight can move about 0.003 in 300 steps, so it could not have grown back. At 1e-4 the zeroed weights still stayed within 0.0013 of zero (1 seed), but that rate made the undamaged model worse, so it is a weak test.",
       "Runs were split across two GPUs. Undamaged runs agree across them within 0.003, but the damaged model moved by up to 0.06 on the untrained domains for the same seed."])],
  [title("Next steps"),
   p("Find which later layers read channel 62. Test regrowth at a learning rate between 1e-5 and 1e-4, where training is still stable. Find out why Qwen2.5-1.5B depends on its channel so much less."),
   p([B("References. "), R("Yu et al. The Super Weight in Large Language Models. arXiv:2411.07191, 2024.  Tononi and Cirelli. Sleep and the price of plasticity. Neuron, 2014.")], { fontSize: 17, color: MUTE })],
 ],
];
const colH = (cards) => cards.reduce((a, c) => a + cardH(c, GAP0), 0) + G * (cards.length - 1);
let built;
for (BODY = 28; BODY >= 19; BODY--) { built = COLS.map(f => f()); const hs = built.map(colH); if (BODY >= 22 && BODY <= 25) console.log(BODY, hs.map(h => (END - Y0 - h).toFixed(2))); if (Math.max(...hs) <= END - Y0) { console.log("BODY", BODY, hs.map(h => (END - Y0 - h).toFixed(2))); break; } }
// header
s.addShape(pres.ShapeType.rect, { x: M, y: M, w: 48 - 2 * M, h: 3.9, fill: { color: NAVY }, line: { color: NAVY, width: 0 } });
s.addText("How a Small Transformer Breaks and Recovers When Critical Weights Are Removed", { x: M + 0.3, y: M + 0.35, w: 48 - 2 * M - 0.6, h: 1.6, fontFace: F, fontSize: 62, bold: true, color: WHITE, align: "center", valign: "middle", margin: 0, isTextBox: true });
s.addText("Sophie Chen", { x: M + 0.5, y: M + 2.05, w: 48 - 2 * M - 1, h: 0.8, fontFace: F, fontSize: 40, color: WHITE, align: "center", valign: "middle", margin: 0, isTextBox: true });
s.addText("Harvard College   ·   CS 2823R, Fall 2026   ·   Mentor: Deqing Sun", { x: M + 0.5, y: M + 2.9, w: 48 - 2 * M - 1, h: 0.6, fontFace: F, fontSize: 28, color: WHITE, align: "center", valign: "middle", margin: 0, isTextBox: true });
built.forEach((cards, ci) => {
  const slack = END - Y0 - colH(cards); const ngap = cards.reduce((a, c) => a + c.length - 1, 0);
  const gap = GAP0 + slack / ngap; let y = Y0;
  for (const c of cards) y = drawCard(ci, y, c, gap) + G;
});
pres.writeFile({ fileName: "poster8.pptx" }).then(() => console.log("ok"));
