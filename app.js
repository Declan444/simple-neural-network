/* =====================================================================
   app.js: EVERYTHING EXCEPT THE NEURAL NETWORK
   Draws the diagram and the error chart, runs the buttons and sliders,
   and powers the step-by-step explainer. It only *calls* the network
   (network.js) and reads the made-up invoices (data.js).
   ===================================================================== */

// ---------- Little helpers ----------
const $ = id => document.getElementById(id);
const SVG_NS = "http://www.w3.org/2000/svg";
const money = n => "€" + n.toLocaleString("en-IE");
const signed = n => (n >= 0 ? "+" : "−") + Math.abs(n).toFixed(2);
const pct = p => Math.round(p * 100) + "%";
const INPUT_NAMES = ["Invoice size", "Days since last order", "Past late payments"];

// ---------- Page state ----------
let training = false;        // is the Train button running?
let errorHistory = [];       // the error after each round, for the chart
let lastChange = null;       // which number moved most in the latest round (for the explainer)
const ROUNDS_PER_FRAME = 2;  // training rounds per screen refresh (about 120 a second)
const ROUNDS_PER_RUN = 5000; // Train stops by itself after this many rounds (the same as ROUNDS in network.py)
let stopAt = null;           // the round number the current Train run will stop at (null = no run under way)

// ---------- Build the network diagram (circles and lines) ----------
const POS = {
  input:  [118, 212, 306].map(y => ({ x: 175, y })),
  hidden: [80, 168, 256, 344].map(y => ({ x: 385, y })),
  output: [{ x: 565, y: 212 }]
};
const svg = $("net");
const el = (tag, attrs, parent = svg) => {
  const e = document.createElementNS(SVG_NS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  parent.appendChild(e);
  return e;
};
[["Inputs", 175], ["Hidden neurons", 385], ["Output", 565]].forEach(([t, x]) =>
  el("text", { x, y: 18, class: "head" }).textContent = t.toUpperCase());

const lineGroup = el("g", {});
const lines = { ih: [], ho: [] };   // ih[j][i]: input i -> hidden j.  ho[j]: hidden j -> output
POS.hidden.forEach((h, j) => {
  lines.ih[j] = POS.input.map((p, i) => {
    const l = el("line", { x1: p.x, y1: p.y, x2: h.x, y2: h.y, class: `w ih to-h${j}`, "stroke-linecap": "round" }, lineGroup);
    l.appendChild(document.createElementNS(SVG_NS, "title"));
    return l;
  });
  const l = el("line", { x1: h.x, y1: h.y, x2: POS.output[0].x, y2: POS.output[0].y, class: `w ho from-h${j}`, "stroke-linecap": "round" }, lineGroup);
  l.appendChild(document.createElementNS(SVG_NS, "title"));
  lines.ho[j] = l;
});

function makeNode(p, r, cls) {
  const g = el("g", { class: "node " + cls });
  const ring = el("circle", { cx: p.x, cy: p.y, r: r + 7, class: "ring" }, g);
  el("circle", { cx: p.x, cy: p.y, r, fill: "#fff" }, g);   // solid backing so lines don't show through
  const c = el("circle", { cx: p.x, cy: p.y, r, stroke: "#fff", "stroke-width": 3 }, g);
  const t = el("text", { x: p.x, y: p.y, class: "val" }, g);
  return { g, c, t, ring };
}
const nodes = {
  input:  POS.input.map((p, i) => makeNode(p, 27, "inp")),
  hidden: POS.hidden.map((p, j) => makeNode(p, 27, "hid h" + j)),
  output: [makeNode(POS.output[0], 33, "out")]
};
POS.input.forEach((p, i) => {
  el("text", { x: p.x - 38, y: p.y - 2, class: "lbl" }).textContent = INPUT_NAMES[i];
  nodes.input[i].sub = el("text", { x: p.x - 38, y: p.y + 16, class: "lbl2" });
});
// H1-H4 labels sit directly above each hidden neuron, where no weight line passes
POS.hidden.forEach((p, j) => el("text", { x: p.x, y: p.y - 40, class: "lbl2", style: "text-anchor:middle;font-weight:600" }).textContent = "H" + (j + 1));
el("text", { x: 565, y: 270, class: "lbl2", style: "text-anchor:middle" }).textContent = "chance of";
el("text", { x: 565, y: 286, class: "lbl2", style: "text-anchor:middle" }).textContent = "late payment";

// Colour and thickness of one weight line
function styleLine(line, w, label) {
  line.setAttribute("stroke", w >= 0 ? "var(--pos)" : "var(--neg)");
  line.setAttribute("stroke-width", Math.min(0.8 + Math.abs(w) * 1.6, 11).toFixed(2));
  line.firstChild.textContent = `${label}: weight ${signed(w)}`;
}
// Fill a neuron circle according to its value (0 = pale, 1 = strong)
function styleNode(n, value, colour, text) {
  n.c.setAttribute("fill", colour);
  n.c.setAttribute("fill-opacity", (0.12 + 0.8 * value).toFixed(2));
  n.t.textContent = text;
  n.t.setAttribute("fill", value > 0.55 ? "#fff" : "var(--ink)");
}

// ---------- The "Try your own invoice" inputs ----------
function currentInvoice() {
  const amount = +$("inSize").value, days = +$("inDays").value, past = +$("inPast").value;
  return { amount, days, past, inputs: [amount / MAX_SIZE, days / MAX_DAYS, past / MAX_PAST] };
}

// ---------- Draw everything ----------
function render() {
  const mine = currentInvoice();
  const { hidden, output } = predict(mine.inputs);

  // Diagram
  POS.hidden.forEach((_, j) => {
    lines.ih[j].forEach((l, i) => styleLine(l, net.hiddenWeights[j][i], `${INPUT_NAMES[i]} → H${j + 1}`));
    styleLine(lines.ho[j], net.outputWeights[j], `H${j + 1} → Output`);
    styleNode(nodes.hidden[j], hidden[j], "var(--accent)", hidden[j].toFixed(2));
  });
  mine.inputs.forEach((x, i) => {
    styleNode(nodes.input[i], x, "#475569", x.toFixed(2));
    nodes.input[i].sub.textContent = [money(mine.amount), mine.days + " days", mine.past + " times"][i];
  });
  styleNode(nodes.output[0], output, "var(--late)", pct(output));

  // Prediction panel
  $("pct").textContent = pct(output);
  $("miniPct").textContent = pct(output);   // the copy next to the sliders, shown on phones
  $("pct").style.color = output > 0.6 ? "var(--late)" : output < 0.4 ? "var(--ontime)" : "var(--ink)";
  $("verdictWord").textContent = output > 0.8 ? "Very likely late" : output > 0.6 ? "Probably late"
    : output >= 0.4 ? "Toss-up" : output >= 0.2 ? "Probably on time" : "Very likely on time";
  $("meterPin").style.left = (output * 100).toFixed(1) + "%";
  $("inSizeVal").textContent = money(mine.amount);
  $("inDaysVal").textContent = mine.days + " days";
  $("inPastVal").textContent = mine.past;
  const err = errorHistory.length ? errorHistory[errorHistory.length - 1] : null;
  $("untrained").style.display = errorHistory.length ? "none" : "";   // gone after the first round; back after Reset

  // Stats: how many it gets right on the invoices it trains on, and on the unseen ones
  const score = set => set.filter(v => (predict(v.inputs).output > 0.5) === (v.late === 1)).length;
  $("statRound").textContent = errorHistory.length.toLocaleString();
  $("statError").textContent = err === null ? "–" : err.toFixed(3);
  $("statCorrect").textContent = score(trainingInvoices) + " / " + trainingInvoices.length;
  $("statTest").textContent = score(testInvoices) + " / " + testInvoices.length;
  document.body.classList.toggle("trained", errorHistory.length > 0);   // hides the "(random guessing)" labels

  drawChart();
  renderStepLive();
  if ($("dataDetails").open) renderTable();
}

// ---------- Error chart ----------
function drawChart() {
  const canvas = $("chart"), ctx = canvas.getContext("2d");
  const dpr = window.devicePixelRatio || 1, W = canvas.clientWidth, H = canvas.clientHeight;
  if (canvas.width !== Math.round(W * dpr)) { canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr); }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);
  const L = 38, R = 10, T = 8, B = 26, pw = W - L - R, ph = H - T - B;
  const maxY = Math.max(0.3, ...errorHistory.slice(0, 50));
  const n = Math.max(errorHistory.length, 100);
  const xOf = i => L + (i / (n - 1)) * pw, yOf = v => T + ph - (v / maxY) * ph;

  // grid lines and labels
  ctx.font = "11px system-ui, sans-serif"; ctx.fillStyle = "#8a90a6"; ctx.strokeStyle = "#eceef4"; ctx.lineWidth = 1;
  for (let v = 0; v <= maxY + 1e-9; v += 0.1) {
    ctx.beginPath(); ctx.moveTo(L, yOf(v)); ctx.lineTo(W - R, yOf(v)); ctx.stroke();
    ctx.textAlign = "right"; ctx.textBaseline = "middle"; ctx.fillText(v.toFixed(1), L - 6, yOf(v));
  }
  ctx.textAlign = "left"; ctx.textBaseline = "top"; ctx.fillText("0", L, H - B + 7);
  ctx.textAlign = "right"; ctx.fillText(n.toLocaleString() + " rounds", W - R, H - B + 7);

  if (!errorHistory.length) {
    ctx.textAlign = "center"; ctx.textBaseline = "middle"; ctx.fillStyle = "#a0a5b8"; ctx.font = "14px system-ui, sans-serif";
    ctx.fillText("Press Train or One step to start", L + pw / 2, T + ph / 2);
    return;
  }
  // the error line (thinned out if there are more points than pixels)
  const every = Math.max(1, Math.floor(errorHistory.length / pw));
  ctx.beginPath();
  for (let i = 0; i < errorHistory.length; i += every) ctx[i ? "lineTo" : "moveTo"](xOf(i), yOf(errorHistory[i]));
  const last = errorHistory.length - 1;
  ctx.lineTo(xOf(last), yOf(errorHistory[last]));
  ctx.strokeStyle = "#4f46e5"; ctx.lineWidth = 2.5; ctx.lineJoin = "round"; ctx.stroke();
  ctx.lineTo(xOf(last), yOf(0)); ctx.lineTo(xOf(0), yOf(0)); ctx.closePath();
  ctx.fillStyle = "rgba(79,70,229,.08)"; ctx.fill();
  ctx.beginPath(); ctx.arc(xOf(last), yOf(errorHistory[last]), 4, 0, 7); ctx.fillStyle = "#4f46e5"; ctx.fill();
}

// ---------- Data table ----------
function renderTable() {
  $("dataBody").innerHTML = invoices.map(v => {
    const p = predict(v.inputs).output, right = (p > 0.5) === (v.late === 1);
    const unseen = testInvoices.includes(v);
    return `<tr class="${unseen ? "unseen" : ""}"><td>${v.id}</td><td>${unseen ? "Unseen test" : "Training"}</td><td>${money(v.amount)}</td><td>${v.days}</td><td>${v.past}</td>
      <td class="${v.late ? "late" : "ontime"}">${v.late ? "Paid late" : "On time"}</td>
      <td>${pct(p)} late ${right ? "✅" : "❌"}</td></tr>`;
  }).join("");
}

// ---------- Training: wraps the network's trainOneRound so the page can show what changed ----------
function learningRate() { return 0.1 * Math.pow(200, $("lr").value / 100); } // slider runs 0.1 to 20
function allNumbers() {
  const list = [];
  net.hiddenWeights.forEach((w, j) => w.forEach((v, i) => list.push([`weight ${INPUT_NAMES[i]} → H${j + 1}`, v])));
  net.hiddenBiases.forEach((v, j) => list.push([`H${j + 1}'s bias`, v]));
  net.outputWeights.forEach((v, j) => list.push([`weight H${j + 1} → Output`, v]));
  list.push(["the output's bias", net.outputBias]);
  return list;
}
function doRound() {
  const before = allNumbers();
  errorHistory.push(trainOneRound(trainingInvoices, learningRate()));   // the 8 test invoices are never used here
  const after = allNumbers();
  let best = 0;
  after.forEach((a, k) => { if (Math.abs(a[1] - before[k][1]) > Math.abs(after[best][1] - before[best][1])) best = k; });
  lastChange = { name: after[best][0], from: before[best][1], to: after[best][1] };
}
function loop() {
  if (!training) return;
  for (let k = 0; k < ROUNDS_PER_FRAME && errorHistory.length < stopAt; k++) doRound();
  render();
  if (errorHistory.length >= stopAt) finishRun();
  else requestAnimationFrame(loop);
}
function setTraining(on) {
  training = on;
  $("btnTrain").disabled = on; $("btnPause").disabled = !on;
  if (on) {
    // A fresh press starts a new 5,000-round run. Pressing Train after Pause carries on to the same finish line.
    if (stopAt === null || errorHistory.length >= stopAt) stopAt = errorHistory.length + ROUNDS_PER_RUN;
    setNote("Training… watch the lines change and the error fall.");
    requestAnimationFrame(loop);
  }
  else setNote(`Paused after ${errorHistory.length.toLocaleString()} rounds. Try your own invoice, or press One step to go slowly.`);
}
function finishRun() {
  training = false; stopAt = null;
  $("btnTrain").disabled = false; $("btnPause").disabled = true;
  setNote(`Finished: ${errorHistory.length.toLocaleString()} rounds. It has learned all it can from these 32 invoices. Now try the quick buttons and sliders.`);
}
function setNote(text) { const n = $("note"); n.textContent = text; n.classList.add("fresh"); }

$("btnTrain").onclick = () => setTraining(true);
$("btnPause").onclick = () => setTraining(false);
$("btnStep").onclick = () => {
  if (training) setTraining(false);
  doRound();
  const before = errorHistory[errorHistory.length - 1];   // error measured during this round, before the nudge
  const after = averageError(trainingInvoices);                  // error after the nudge
  setNote(`Round ${errorHistory.length} done. Every weight got a nudge, and the error went from ${before.toFixed(4)} to ${after.toFixed(4)}. ` +
    (after < before ? "A little less wrong." : "Slightly worse: the nudge overshot. Try a smaller learning rate."));
  render();
};
$("btnReset").onclick = () => {
  setTraining(false);
  randomizeWeights(); errorHistory = []; lastChange = null; stopAt = null;
  setNote("New random weights. The network has forgotten everything and is back to guessing.");
  render();
};
$("lr").oninput = () => { $("lrVal").textContent = learningRate() < 1 ? learningRate().toFixed(2) : learningRate().toFixed(1); };
["inSize", "inDays", "inPast"].forEach(id => $(id).oninput = render);
document.querySelectorAll("[data-preset]").forEach(b => b.onclick = () => {
  const [a, d, p] = b.dataset.preset.split(",");
  $("inSize").value = a; $("inDays").value = d; $("inPast").value = p; render();
});
$("dataDetails").addEventListener("toggle", render);
window.addEventListener("resize", drawChart);

// ---------- The step-by-step explainer ----------
// "worst" = the invoice the network is currently most wrong about (used in steps 3 and 4)
function worstInvoice() {
  let worst = trainingInvoices[0], worstMiss = -1;
  trainingInvoices.forEach(v => { const m = Math.abs(predict(v.inputs).output - v.late); if (m > worstMiss) { worst = v; worstMiss = m; } });
  return worst;
}
const STEPS = [
  { short: "1. A neuron", title: "What a neuron is",
    body: `<p>A neuron is a tiny calculator. It takes some numbers in and multiplies each one by a <b>weight</b>,
      which says how much it cares about that input. It adds those up, adds a <b>bias</b> (its built-in lean), and
      then <b>squashes</b> the total into a number between 0 and 1.</p>
      <p class="term"><b>Squash</b> (the “sigmoid” function): big positive totals become nearly 1, big negative ones nearly 0, and zero becomes 0.5.</p>
      <p>Here's hidden neuron H1 doing its sum for the invoice in “Try your own invoice”:</p>`,
    live: () => {
      const x = currentInvoice().inputs, w = net.hiddenWeights[0], b = net.hiddenBiases[0];
      let total = b;
      const rows = x.map((v, i) => { total += v * w[i];
        return `<tr><td>${INPUT_NAMES[i]} ${v.toFixed(2)} × weight <span class="${w[i] >= 0 ? "pos" : "neg"}">${signed(w[i])}</span></td><td>${signed(v * w[i])}</td></tr>`; }).join("");
      return `<table class="receipt">${rows}<tr><td>plus bias</td><td>${signed(b)}</td></tr>
        <tr class="total"><td>Total ${signed(total)} → squash →</td><td>${sigmoid(total).toFixed(2)}</td></tr></table>`;
    },
    hl: () => { svg.classList.add("dim"); mark(".to-h0, .node.h0, .node.inp"); } },

  { short: "2. Forward pass", title: "The forward pass: making a guess",
    body: `<p>To make a guess, numbers flow <b>left to right</b>. The three facts about the invoice go into all four hidden neurons.
      Each hidden neuron works out its own number, and each one ends up noticing a different pattern, such as
      “risky customer?” or “long gap?”. The output neuron then combines those four into one final answer:
      the chance the invoice is paid late.</p>
      <p>Nobody tells the hidden neurons what to look for. They work it out during training.</p>`,
    live: () => { const { hidden, output } = predict(currentInvoice().inputs);
      return `For your invoice right now: H1–H4 say <b>${hidden.map(h => h.toFixed(2)).join(", ")}</b> → output says <b>${pct(output)}</b> chance of late payment.`; },
    hl: () => mark(".w", "flow-fwd") },

  { short: "3. The error", title: "Measuring the error: how wrong was it?",
    body: `<p>We know what really happened to each of the 32 training invoices: <b>1</b> if it was paid late, <b>0</b> if on time.
      For each one we compare the guess with the truth. The difference is the <b>miss</b>.</p>
      <p>We square each miss, so being wrong in either direction counts and big misses count far more than small ones,
      then average over all 32. That's the number on the error chart.</p>
      <p class="term"><b>Mean squared error</b>: the average of the squared misses. 0 = perfect. Here, 0.25 is about what you'd get by always guessing 50%.</p>`,
    live: () => { const v = worstInvoice(), p = predict(v.inputs).output, miss = p - v.late;
      return `The invoice it's most wrong about right now is <b>#${v.id}</b> (${money(v.amount)}, ${v.days} days, ${v.past} past late payments).
        It was actually <b class="${v.late ? "late" : "ontime"}">${v.late ? "paid late (1)" : "paid on time (0)"}</b>, and the network guessed <b>${p.toFixed(2)}</b>.
        Miss = ${signed(miss)}, squared = <b>${(miss * miss).toFixed(3)}</b>.`; },
    hl: () => { svg.classList.add("dim"); mark(".node.out"); nodes.output[0].ring.classList.add("show"); $("chartCard").classList.add("glow"); } },

  { short: "4. Backpropagation", title: "Backpropagation: who's to blame, and by how much?",
    body: `<p>This is the clever part. Every weight played some part in the mistake, so we work <b>backwards</b> from the output and share out the blame.
      A weight gets more blame if:</p>
      <p>• the miss was big,<br>• the signal passing through it was strong, and<br>• the neuron it feeds was in its sensitive middle range, not already squashed flat near 0 or 1.</p>
      <p>The output neuron's blame is passed back to each hidden neuron in proportion to the weight connecting them, then on to their input weights.</p>
      <p class="term"><b>Backpropagation</b> = “passing the blame backwards”. Under the hood it's the chain rule from school calculus, a way of tracing cause and effect through several steps.</p>`,
    live: () => { const v = worstInvoice(), { hidden, output } = predict(v.inputs);
      const ob = 2 * (output - v.late) * output * (1 - output);
      const hb = hidden.map((h, j) => ob * net.outputWeights[j] * h * (1 - h));
      const max = Math.max(...hb.map(Math.abs), 1e-9);
      return `Blame passed back to each hidden neuron for invoice #${v.id}:` + hb.map((b, j) =>
        `<div class="bar"><b>H${j + 1}</b><div><i style="width:${(Math.abs(b) / max * 100).toFixed(0)}%"></i></div><span>${b > 0 ? "should have been lower" : "should have been higher"}</span></div>`).join(""); },
    hl: () => mark(".w", "flow-back") },

  { short: "5. Nudge", title: "Updating the weights: small nudges to be less wrong",
    body: `<p>Each weight now gets a small nudge in whichever direction would have made the error smaller:</p>
      <p class="term">new weight = old weight − <b>learning rate</b> × blame</p>
      <p>The <b>learning rate</b> (the slider) sets how big the nudges are. Too small and learning crawls. Too big and it can overshoot.
      Check all 32 training invoices, nudge, repeat: that's one training round. After a few hundred rounds the weights hold the pattern.</p>
      <p class="term"><b>Weight decay</b>: a small pull back towards zero each round, so the network doesn't get overconfident.</p>
      <p class="term"><b>Why the “unseen” score matters most:</b> the 8 test invoices are never used for training, so they show whether the network learned the real pattern rather than memorising its examples. That's what counts when your next real invoice arrives.</p>
      <p class="term"><b>Gradient descent</b>: this nudge-downhill method. Picture walking down a hill in fog by feeling which way the ground slopes under your feet. The “gradient” is that slope.</p>`,
    live: () => lastChange
      ? `In the latest round, the number that moved most was <b>${lastChange.name}</b>: ${signed(lastChange.from)} → <b>${signed(lastChange.to)}</b>. Press <b>One step</b> to watch another nudge.`
      : `No training yet. Press <b>One step</b> and this box will show which weight moved the most.`,
    hl: () => { mark(".w", "pulse"); $("lrRow").classList.add("glow"); } }
];
let stepIndex = 0;

// Turn on a highlight style for diagram elements matching a CSS selector
function mark(selector, cls = "on") { svg.querySelectorAll(selector).forEach(e => e.classList.add(cls)); }
function clearHighlights() {
  svg.classList.remove("dim");
  svg.querySelectorAll(".on, .flow-fwd, .flow-back, .pulse, .show").forEach(e => e.classList.remove("on", "flow-fwd", "flow-back", "pulse", "show"));
  $("chartCard").classList.remove("glow"); $("lrRow").classList.remove("glow");
}
function showStep(k) {
  stepIndex = k;
  const s = STEPS[k];
  $("stepsNav").innerHTML = STEPS.map((t, i) => `<button class="${i === k ? "active" : ""}" data-step="${i}">${t.short}</button>`).join("");
  $("stepsNav").querySelectorAll("button").forEach(b => b.onclick = () => showStep(+b.dataset.step));
  $("stepBody").innerHTML = `<h3>${s.title}</h3>${s.body}<div class="live"><span class="tag">Live from the network</span><div id="liveBox"></div></div>`;
  $("prevStep").disabled = k === 0; $("nextStep").disabled = k === STEPS.length - 1;
  applyHighlights(); renderStepLive();
}
// Only light up the diagram while the explainer is on screen, so the diagram looks normal otherwise.
let explainerVisible = false;
function applyHighlights() { clearHighlights(); if (explainerVisible) STEPS[stepIndex].hl(); }
function renderStepLive() { const box = $("liveBox"); if (box) box.innerHTML = STEPS[stepIndex].live(); }
$("prevStep").onclick = () => showStep(Math.max(0, stepIndex - 1));
$("nextStep").onclick = () => showStep(Math.min(STEPS.length - 1, stepIndex + 1));

// Highlights switch on when the explainer is on screen. On a phone, also pin the diagram to the top of the screen while the explainer is on screen
// (Shrinking the diagram moves the page, so we scroll by the same amount to keep your place.)
new IntersectionObserver(([e]) => {
  if (explainerVisible === e.isIntersecting) return;
  explainerVisible = e.isIntersecting;
  applyHighlights();
  const topBefore = $("explainCard").getBoundingClientRect().top;
  document.body.classList.toggle("reading", e.isIntersecting);
  window.scrollBy(0, $("explainCard").getBoundingClientRect().top - topBefore);
}, { threshold: 0.25 }).observe($("explainCard"));

// ---------- Show the network's code at the bottom of the page (comments in green) ----------
// The browser can hand back the text of any function, so this is exactly the code that's running.
$("codeView").innerHTML = ["// From network.js (the full file, with all its notes, is on GitHub: see the links above)",
  ...[sigmoid, randomizeWeights, predict, averageError, trainOneRound].map(f => f.toString())].join("\n\n")
  .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
  .replace(/(\/\/.*)$/gm, '<span class="c">$1</span>');

// ---------- Start ----------
randomizeWeights();
showStep(0);
$("lr").oninput();
render();
