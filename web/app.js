
const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const words = s => (s.trim().match(/\S+/g) || []).length;
const pct = x => x > .99995 ? "≥99.99%" : x < .00005 ? "≤0.01%" : (100*x).toFixed(2)+"%";

fetch("/api/health").then(r => r.json()).then(h => {
  const names = [h.birnn && "BiRNN", h.lstm && "LSTM", h.baseline && "baseline",
    h.improved_svm && (h.subject_holdout_svm ? "subject-held-out char TF-IDF + SVM" : "char TF-IDF + SVM"),
    h.sbert_svm && "SBERT + SVM"].filter(Boolean).join(" + ");
  $("status").textContent = h.model_loaded ? "Ready: " + names : "No model loaded";
  $("status").className = "chip " + (h.model_loaded ? "ok" : "bad");
  $("demo").hidden = !h.demo;
  if (!h.model_loaded) $("result").innerHTML = `<p class="err">No trained model found. Stop the server and run <code>python app.py</code>.</p>`;
  if (!h.recommendations_available) {
    $("similar-results").innerHTML = `<p class="err"></p>`;
    $("similar-results").firstChild.textContent = h.recommendation_error || "Processed news data is unavailable.";
  }
}).catch(() => { $("status").textContent = "Server offline"; $("status").className = "chip bad"; });

fetch("/api/metrics").then(r => r.ok ? r.json() : null).then(m => {
  if (!m) return;
  const cols = [["accuracy", "Accuracy"], ["balanced_accuracy", "Balanced accuracy"], ["macro_f1", "Macro F1"],
    ["precision", "Precision"], ["recall", "Recall"], ["f1", "Fake F1"], ["roc_auc", "ROC-AUC"],
    ["pr_auc", "PR-AUC"], ["brier", "Brier"], ["mcc", "MCC"]];
  const rows = Object.entries(m.models || {}).map(([n, v]) =>
    `<tr><td>${esc(n)}</td>${cols.map(([k]) => `<td>${Number.isFinite(v[k]) ? v[k].toFixed(4) : "—"}</td>`).join("")}</tr>`).join("");
  const current = m.current_model;
  const currentTest = current && current.test;
  const currentTrain = current && current.train;
  const currentValidation = current && current.validation;
  const split = current && current.dataset && current.dataset.splits;
  const lower = current && current.lowercase_test;
  const errors = score => score && score.confusion
    ? score.confusion.reduce((total, row, i) => total + row.reduce((sum, value, j) => sum + (i === j ? 0 : value), 0), 0)
    : 0;
  const testArticles = split && split.test ? split.test.articles : currentTest && currentTest.articles;
  const groupedRates = split
    ? Object.entries(split).map(([name, stats]) => `${esc(name)} ${(stats.fake_ratio * 100).toFixed(1)}% fake`).join(" · ")
    : "";
  const currentMetricsRow = currentTest
    ? `<table><tr><th>Model</th>${cols.map(c => `<th>${c[1]}</th>`).join("")}</tr>
        <tr><td>${esc(current.model)}</td>${cols.map(([k]) => `<td>${Number.isFinite(currentTest[k]) ? currentTest[k].toFixed(4) : "—"}</td>`).join("")}</tr></table>`
    : "";
  const currentSummary = currentTest
    ? `<h3>Current live model · subject-held-out stress test</h3>
      <div class="stats">
        <div class="metric">Final test articles<b>${testArticles}</b>${split.test.fake} fake · ${testArticles - split.test.fake} real</div>
        <div class="metric">Test accuracy<b>${(currentTest.accuracy * 100).toFixed(2)}%</b>${errors(currentTest)} errors · Macro F1 ${(currentTest.macro_f1 * 100).toFixed(2)}%</div>
        <div class="metric">Lowercase stress test<b>${(lower.accuracy * 100).toFixed(2)}%</b>${errors(lower)} errors</div>
      </div>
      ${currentMetricsRow}
      <p class="note">Train Macro F1 ${currentTrain.macro_f1.toFixed(4)} · validation ${currentValidation.macro_f1.toFixed(4)} · test ${currentTest.macro_f1.toFixed(4)}. C was selected on validation; the final test was not used for tuning. Fake-label share by split: ${groupedRates}. Lowercase is a stress test, not a second model.</p>`
    : `<p class="note">The subject-held-out model has not been trained yet. Run <code>python experiments\\retrain_char_svm.py</code>.</p>`;
  const fitRows = Object.entries(m.extra_models || {}).filter(([name, v]) =>
    Number.isFinite(v.train && v.train.macro_f1) && Number.isFinite(v.validation && v.validation.macro_f1) && m.models[name])
    .map(([name, v]) => `<tr><td>${esc(name)}</td><td>${v.train.macro_f1.toFixed(4)}</td>
      <td>${v.validation.macro_f1.toFixed(4)}</td><td>${m.models[name].macro_f1.toFixed(4)}</td><td>${(v.train.macro_f1 - m.models[name].macro_f1).toFixed(4)}</td></tr>`).join("");
  const fitTable = fitRows ? `<h3>Generalization · Macro F1</h3>
    <table><tr><th>Model</th><th>Train*</th><th>Validation</th><th>Test</th><th>Train − test</th></tr>${fitRows}</table>
    <p class="note">*Train scores are in-sample diagnostics, not generalization estimates. Validation is used for model selection and thresholding.</p>` : "";
  $("perfbody").innerHTML = `
    ${currentSummary}
    <h3>Historical multi-model comparison · original split</h3>
    <p class="note">These older model scores use the previous split and are not comparable to the subject-held-out test. The live primary prediction now comes from the subject-held-out SVM.</p>
    <table><tr><th>Model</th>${cols.map(c => `<th>${c[1]}</th>`).join("")}</tr>${rows}</table>
    ${fitTable}
    <p class="note">ISOT labels are dataset categories, not independent fact-checks. The stress test holds out the Fake.csv “News” and True.csv “worldnews” subjects and prevents title overlap. Subjects are not publisher identities, so this still does not prove real-world accuracy or generalization to unseen publishers.</p>`;
  if (currentTest) {
    $("current-test-summary").textContent = `Subject-held-out stress test: ${testArticles} articles, ${(currentTest.accuracy * 100).toFixed(2)}% accuracy, ${errors(currentTest)} errors. This is a dataset result, not a fact check.`;
  }
  $("perf").hidden = false;
});

$("text").addEventListener("input", () => $("count").textContent = words($("text").value) + " words");
let sampleId = null;
let revision = 0;
function invalidate() {
  sampleId = null;
  revision++;
  $("result").innerHTML = '<span class="eyebrow">Model analysis</span><p>Ready for a new analysis.</p>';
  $("sample-status").textContent = "";
  if (window.ProjectChat) window.ProjectChat.clearAnalysis();
}
$("title").addEventListener("input", invalidate);
$("text").addEventListener("input", invalidate);
$("clear").onclick = () => { invalidate(); $("title").value = $("text").value = ""; $("count").textContent = "0 words"; };
$("sample").onclick = async () => {
  const btn = $("sample"), status = $("sample-status");
  btn.disabled = true; btn.textContent = "Loading test article...";
  try {
    const res = await fetch("/api/sample?mode=" + $("mode").value, {cache:"no-store"});
    const d = await res.json();
    if (!res.ok) { status.textContent = d.error; return; }
    $("title").value = d.title;
    $("text").value = d.text;
    $("text").dispatchEvent(new Event("input"));
    sampleId = d.id;
    status.textContent = "Test article #" + d.id + " · Label hidden until analysis.";
  } catch {
    status.textContent = "Could not load a test article. Is the server running?";
  } finally {
    btn.disabled = false; btn.textContent = "Load random test article";
  }
};

const chips = (list, cls) => list.length ? `<div class="chips ${cls}">${list.map(([w]) => `<span>${esc(w)}</span>`).join("")}</div>` : `<p class="note">None</p>`;

$("go").onclick = async () => {
  const out = $("result"), btn = $("go");
  const version = revision;
    btn.disabled = true; btn.textContent = "Analyzing...";
  try {
    const res = await fetch("/api/predict", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ sample_id: sampleId, title: $("title").value, text: $("text").value }) });
    const d = await res.json();
    if (!res.ok) { out.innerHTML = `<p class="err"></p>`; out.firstChild.textContent = d.error; return; }
    if (version !== revision) return;
    if (window.ProjectChat) window.ProjectChat.setLastAnalysis(d);
    if (d.reference) $("sample-status").textContent = "Test article #" + sampleId + " · Label revealed in analysis.";
    const notes = [];
    if (d.words < 20) notes.push("Very short text. The models were trained on articles of 20+ words, so the score is less reliable.");
    if (d.unknown_rate > 0.15) notes.push("Many words are unfamiliar to the model, so the score is less reliable.");
    if (d.truncated) notes.push("Only the first 300 tokens were scored by the LSTM.");
    if (!d.agree) notes.push("The models disagree. Treat this result as uncertain.");
    const rows = Object.entries(d.models).map(([n, m]) => {
      const fakeScore = Math.min(1, Math.max(0, m.p_fake));
      const realScore = 1 - fakeScore;
      const conf = m.label === "fake" ? fakeScore : realScore;
      return `<div class="mrow"><span>${esc(n)}</span><b class="${m.label}">${m.label === "fake" ? "Fake" : "Real"} ${pct(conf)}</b>
        <div class="bar"><i class="r" style="width:${realScore * 100}%"></i><i class="f" style="width:${fakeScore * 100}%"></i></div></div>`;
    }).join("");
    const why = d.top_fake ? `<h3>Words pushing the baseline toward fake</h3>${chips(d.top_fake, "fake")}<h3>Words pushing the baseline toward real</h3>${chips(d.top_real, "real")}` : "";
    const whyImproved = (d.improved_top_fake || d.improved_top_real)
      ? `<h3>Character n-grams (case-sensitive) pushing the improved SVM toward fake</h3>${chips(d.improved_top_fake || [], "fake")}<h3>Character n-grams pushing it toward real</h3>${chips(d.improved_top_real || [], "real")}` : "";
    const fakeScore = Math.min(1, Math.max(0, d.p_fake));
    const realScore = 1 - fakeScore;
    out.innerHTML = `
      <div class="stamp ${d.label}">${d.label === "fake" ? "Likely fake" : "Likely real"}</div>
      <div class="bar" role="img" aria-label="Model score: real ${pct(realScore)}, fake ${pct(fakeScore)}">
        <i class="r" style="width:${realScore * 100}%"></i><i class="f" style="width:${fakeScore * 100}%"></i></div>
      <div class="legend"><span>Real ${pct(realScore)}</span><span>Fake ${pct(fakeScore)}</span></div>
      ${d.reference ? `<div class="notice">Dataset label · <b>${esc(d.reference)}</b> &nbsp; / &nbsp; ${d.label === d.reference ? "Correct prediction" : "Incorrect prediction"}</div>` : ""}
        <p class="note">Model score for this article. It does not measure factual certainty.</p>
        ${d.case_check ? `<div class="${d.case_check.changed ? 'flag' : 'notice'}"><b>${d.case_check.changed ? "Case-sensitive verdict · verify the source" : "Case check · same verdict"}</b><br>Character SVM · Fake score<br>Original ${pct(d.case_check.original)} → lowercase ${pct(d.case_check.lower)}</div>` : ""}
        <p class="eyebrow">Encoder → Decoder · four-phrase demo</p>
      <div>${esc(d.phrase)} · ${esc(d.agreement)}</div>
      <div lang="ar" dir="rtl"><b>${esc(d.translation)}</b></div>
      <details class="heat" open><summary>Translation attention</summary>
        <p class="note">Each row shows how the decoder weighted the English input for one Arabic word. The outline marks the strongest weight in each row. These weights explain translation, not the news verdict.</p>
        <table><thead><tr><th>Output</th>${d.phrase.split(" ").map(w => '<th>'+esc(w)+'</th>').join("")}</tr></thead>
        <tbody>${d.attention.map((row,i) => '<tr><td>'+esc(d.translated_words[i])+'</td>'+row.map(w => '<td class="'+(w===Math.max(...row)?'peak':'')+'" style="background:rgba(26,167,137,'+(w*0.46)+')">'+(100*w).toFixed(1)+'%'+'</td>').join("")+'</tr>').join("")}</tbody></table>
      </details>
      <details open><summary>Input · ${d.original.length} words</summary>
      <p class="tokens">${esc(d.original.join(" "))}</p></details>
      <details open><summary>LSTM input · ${d.cleaned.length} of ${d.tokens} cleaned tokens</summary>
      <p class="tokens">${esc(d.cleaned.join(" "))}</p></details>
      ${rows}<details><summary>Which features influenced the scores?</summary>${why}${whyImproved}</details>
      <dl><dt>Words</dt><dd>${d.words}</dd><dt>Verdict from</dt><dd>${esc(d.primary)}</dd></dl>

      ${notes.map(n => `<p class="note">${esc(n)}</p>`).join("")}`;
  } catch { out.innerHTML = `<p class="err">Could not reach the server. Is python app.py running?</p>`; }
  finally { btn.disabled = false; btn.textContent = "Analyze article"; }
};

const favorites = [];
const tabId = crypto.randomUUID();
$("search-form").onsubmit = async event => {
  event.preventDefault();
  const out = $("ranked");
  out.textContent = "Searching…";
  try {
    const response = await fetch("/api/search?method=" + $("ranking").value + "&q=" + encodeURIComponent($("query").value));
    const items = await response.json();
    out.innerHTML = items.map((item, index) => `
      <article class="recommendation">
        <b>#${index + 1} · ${pct(item.similarity)} match</b>
        <p>${esc(item.snippet)}</p>
        <button class="ghost" data-save="${item.id}">${favorites.includes(item.id) ? "Remove" : "Save"}</button>
      </article>`).join("") || "No results. Try a broader query.";
  } catch {
    out.textContent = "Search unavailable. Try again.";
  }
};
$("ranked").onclick = event => {
  const button = event.target.closest("[data-save]");
  if (!button) return;
  const id = Number(button.dataset.save);
  const position = favorites.indexOf(id);
  if (position === -1) {
    if (favorites.length >= 10) {
      $("saved").textContent = "Remove a saved article before adding another.";
      return;
    }
    favorites.push(id);
    button.textContent = "Remove";
  } else {
    favorites.splice(position, 1);
    button.textContent = "Save";
  }
  $("saved").textContent = favorites.length + " saved in this tab. Click Recommend articles to refresh.";
};
$("recommend").onclick = async () => {
  const out = $("similar-results"), btn = $("recommend");
  btn.disabled = true; btn.textContent = "Finding similar news...";
  try {
    const res = await fetch("/api/recommendations", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session: tabId, favorites, title: $("title").value, text: $("text").value }) });
    const d = await res.json();
    if (!res.ok) {
      out.innerHTML = `<p class="err"></p>`;
      out.firstChild.textContent = d.error;
      return;
    }
    if (!d.results.length) {
      out.innerHTML = `<p class="empty">No similar articles were found in the dataset.</p>`;
      return;
    }
    const header = `<p class="note">Ranking method: ${esc(d.method)}. ${d.warning ? esc(d.warning) : ""}</p>`;
    out.innerHTML = header + d.results.map(item => `
      <article class="recommendation">
        <div class="recommendation-meta">
          <b>#${item.rank}</b>
          <span class="${item.label}">${item.label === "fake" ? "Fake" : "Real"} in dataset</span>
          <span>${(item.similarity * 100).toFixed(1)}% match score</span>
          ${item.semantic_similarity === null ? "" : `<span>SBERT ${item.semantic_similarity.toFixed(3)} · TF-IDF ${item.lexical_similarity.toFixed(3)}</span>`}
        </div>
        <p>${esc(item.snippet)}</p>
      </article>`).join("");
  } catch {
    out.innerHTML = `<p class="err">Could not reach the server. Is python app.py running?</p>`;
  } finally {
    btn.disabled = false; btn.textContent = "Recommend articles";
  }
};


;


(() => {
  const el = id => document.getElementById(id);
  const widget = el("chat-widget"), launcher = el("chat-launcher"), panel = el("chat-panel");
  const teaser = el("chat-teaser"), log = el("chat-messages"), form = el("chat-form");
  const input = el("chat-input"), send = el("chat-send"), clearBtn = el("chat-clear"), closeBtn = el("chat-close");

  const WELCOME = "Hi! I'm the project assistant. Ask me anything about the project — even a simple " +
    "'what is this?' — or about the 2026 paper, the dataset, the models, the lesson concepts, or your " +
    "latest analysis.\nأهلًا! اسألني بالعربية أيضًا.";
  const STARTERS = ["What is this project?", "What is TF-IDF?", "How accurate is the model?"];
  const PLACEHOLDER = "Ask about the project…";
  const ICON_BOT = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="4" y="8" width="16" height="11" rx="4"/><path d="M12 4v4M9 13h.01M15 13h.01M9 16.5h6"/></svg>`;

  let session = { topic: null, turns: 0 };   // tiny session frame
  let lastAnalysis = null;                   // latest /api/predict result
  let busy = false;                          // true while waiting for /api/chat
  let isOpen = false;                        // is the popup visible?

  const scrollDown = () => requestAnimationFrame(() => { log.scrollTop = log.scrollHeight; });
  const reducedMotion = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  function addMessage(role, text, meta) {
    const row = document.createElement("div");
    row.className = "chat-row " + role;
    if (role === "bot") {
      const avatar = document.createElement("span");
      avatar.className = "chat-avatar";
      avatar.setAttribute("aria-hidden", "true");
      avatar.innerHTML = ICON_BOT;
      row.appendChild(avatar);
    }
    const bubble = document.createElement("div");
    bubble.className = "chat-bubble";
    bubble.dir = "auto";                     // Arabic replies right-align, English stays left
    bubble.textContent = text;               // textContent = safe, never runs HTML
    if (meta) bubble.title = meta;
    row.appendChild(bubble);
    log.appendChild(row);
    scrollDown();
    return row;
  }

  function addChips(list) {
    if (!Array.isArray(list) || !list.length) return;
    const box = document.createElement("div");
    box.className = "chat-chips";
    list.slice(0, 4).forEach(text => {
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "chat-chip";
      chip.dir = "auto";
      chip.textContent = text;
      chip.addEventListener("click", () => sendMessage(text));
      box.appendChild(chip);
    });
    log.appendChild(box);
    scrollDown();
  }

  function showTyping() {
    const row = document.createElement("div");
    row.className = "chat-row bot";
    row.setAttribute("aria-hidden", "true");
    row.innerHTML = `<span class="chat-avatar">${ICON_BOT}</span><div class="chat-bubble chat-typing"><i></i><i></i><i></i></div>`;
    log.appendChild(row);
    scrollDown();
    return row;
  }

  function autoGrow() {
    input.style.height = "auto";
    input.style.height = Math.min(input.scrollHeight, 96) + "px";
  }

  function welcome() {
    addMessage("bot", WELCOME);
    addChips(STARTERS);
    scrollDown();
  }

  async function sendMessage(raw) {
    const text = String(raw || "").trim().slice(0, 500);
    if (!text || busy) return;
    busy = true;
    send.disabled = true;
    log.querySelectorAll(".chat-chips").forEach(node => node.remove());  // old suggestions disappear
    addMessage("user", text);
    input.value = "";
    autoGrow();
    const typing = showTyping();
    try {
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: text, context: lastAnalysis, state: session })
      });
      const data = await res.json().catch(() => ({}));
      typing.remove();
      if (!res.ok) {
        addMessage("bot", data.error || "Sorry, something went wrong. Please try again.");
      } else {
        if (data.state && typeof data.state === "object") session = data.state;  // remember the topic
        const meta = `source: ${data.source}${data.intent ? " / " + data.intent : ""}`;
        addMessage("bot", data.reply, meta);
        addChips(data.suggestions);
      }
    } catch {
      typing.remove();
      addMessage("bot", "Could not reach the local server. Is python app.py running?");
    } finally {
      busy = false;
      send.disabled = false;
      if (isOpen && window.matchMedia("(min-width: 601px)").matches) input.focus({ preventScroll: true });
      scrollDown();
    }
  }

  function syncOpenState() {
    widget.classList.toggle("is-open", isOpen);
    panel.setAttribute("aria-hidden", String(!isOpen));
    launcher.setAttribute("aria-expanded", String(isOpen));
    launcher.setAttribute("aria-label", isOpen ? "Close project chat" : "Open project chat");
    launcher.title = isOpen ? "Close project assistant" : "Ask the project assistant";
  }

  function openChat(focusInput) {
    if (!isOpen) {
      isOpen = true;
      syncOpenState();
    }
    scrollDown();
    if (focusInput !== false) {

      setTimeout(() => { if (isOpen) input.focus({ preventScroll: true }); }, reducedMotion() ? 0 : 120);
    }
  }

  function closeChat(returnFocus) {
    if (!isOpen) return;
    isOpen = false;
    syncOpenState();
    if (returnFocus !== false) launcher.focus({ preventScroll: true });
  }

  function resetChat() {
    session = { topic: null, turns: 0 };
    log.innerHTML = "";
    input.value = "";
    input.placeholder = PLACEHOLDER;
    welcome();
    autoGrow();
    input.focus({ preventScroll: true });
  }

  launcher.addEventListener("click", () => { if (isOpen) closeChat(); else openChat(); });
  teaser.addEventListener("click", () => openChat(true));
  closeBtn.addEventListener("click", () => closeChat(true));
  clearBtn.addEventListener("click", resetChat);
  form.addEventListener("submit", event => { event.preventDefault(); sendMessage(input.value); });
  input.addEventListener("input", autoGrow);
  input.addEventListener("keydown", event => {
    if (event.key === "Enter" && !event.shiftKey) { event.preventDefault(); sendMessage(input.value); }
  });
  document.addEventListener("keydown", event => {
    if (event.key === "Escape" && isOpen) { event.preventDefault(); closeChat(true); }
  });

  window.ProjectChat = {
    open: () => openChat(true),
    close: () => closeChat(false),
    focus: () => openChat(true),
    reset: resetChat,
    clearAnalysis() { lastAnalysis = null; teaser.hidden = false; },
    setLastAnalysis(result) {
      if (!result || typeof result !== "object") return;
      const models = {};
      Object.entries(result.models || {}).forEach(([name, m]) => {
        if (m && typeof m === "object") models[name] = { label: m.label, p_fake: m.p_fake };
      });
      lastAnalysis = {
        reference: result.reference, case_changed: result.case_check?.changed,
        translation: result.translation,
        preview: result.original.slice(0, 22).join(" "), count: result.original.length, used: result.cleaned.length,
        label: result.label, primary: result.primary, p_fake: result.p_fake,
        agree: result.agree, models
      };
      const verdict = result.label === "fake" ? "Likely fake" : "Likely real";
      teaser.hidden = true;
      input.placeholder = "Analysis ready — ask me to explain it…";
      addMessage("bot", `Analysis ready: ${verdict}. Ask me to explain it and I'll walk through each model's score.`, "latest analysis saved");
      addChips(["Explain my last analysis", "What did I enter?", "Model scores"]);
    }
  };

  syncOpenState();                              // start closed: round button only
  welcome();                                    // ready the moment the popup opens
  autoGrow();

  if (location.hash === "#chat") openChat(true);
})();
