const API_BASE = "";
const HISTORY_KEY = "spamGuard.vercel.history.v1";
const MODEL_INFO = {
  naive_bayes: {
    name: "Multinomial Naive Bayes",
    text: "Uses Bayes' theorem and learned word-feature likelihoods to estimate the message class."
  },
  logistic_regression: {
    name: "Logistic Regression",
    text: "Learns a weighted linear combination of TF–IDF features and estimates class probabilities."
  },
  mlp: {
    name: "MLP Neural Network",
    text: "A feed-forward neural network with one 32-neuron hidden layer, ReLU activation and Adam optimisation."
  }
};
const samples = {
  normal: "Hey, are we still meeting for lunch today?",
  promo: "Congratulations! You have won a special reward. Claim your free gift card today!",
  phishing: "URGENT! Your bank account will be suspended today. Verify your account immediately using this link: http://example.com"
};

const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
let lastPrediction = null;
let toastTimer = null;
let metricsCache = null;

function showToast(message) {
  const toast = $("#toast");
  toast.textContent = message;
  toast.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => toast.classList.remove("show"), 2600);
}

function selectedModel() {
  return $('input[name="model"]:checked')?.value || "naive_bayes";
}

function updateModelSelection() {
  $$(".model-option").forEach((label) => {
    const input = $("input", label);
    label.classList.toggle("selected", Boolean(input?.checked));
  });
  const model = selectedModel();
  $("#modelDescription").innerHTML = `<span class="description-icon">ⓘ</span><span>${MODEL_INFO[model].text}</span>`;
}

function updateCharacterCount() {
  const message = $("#messageInput").value;
  $("#charCount").textContent = message.length.toLocaleString("en-IN");
  $("#scanButton").disabled = !message.trim() || $("#scanButton").dataset.modelsReady !== "true";
}

async function fetchJson(path, options = {}) {
  const response = await fetch(`${API_BASE}${path}`, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options
  });
  let payload;
  try { payload = await response.json(); }
  catch { payload = {}; }
  if (!response.ok) {
    const detail = typeof payload.detail === "string" ? payload.detail : `Request failed (${response.status})`;
    throw new Error(detail);
  }
  return payload;
}

async function checkHealth() {
  const badge = $("#apiStatus");
  const label = $("#modelReadyText");
  try {
    const health = await fetchJson("/api/health");
    if (health.models_ready) {
      badge.className = "api-status online";
      badge.innerHTML = "<i></i><span>Models online</span>";
      label.textContent = "All three trained models are ready";
      $("#scanButton").dataset.modelsReady = "true";
      updateCharacterCount();
    } else {
      badge.className = "api-status offline";
      badge.innerHTML = "<i></i><span>Models not installed</span>";
      label.textContent = "Add the trained .joblib files to the models folder";
      $("#scanButton").dataset.modelsReady = "false";
      updateCharacterCount();
      showToast("The website is ready; trained model files still need to be installed.");
    }
  } catch (error) {
    badge.className = "api-status offline";
    badge.innerHTML = "<i></i><span>API unavailable</span>";
    label.textContent = "Start the FastAPI backend to enable predictions";
    $("#scanButton").dataset.modelsReady = "false";
    updateCharacterCount();
  }
}

function fmtPercent(value) {
  return `${(Number(value || 0) * 100).toFixed(2)}%`;
}

function safeNumber(value) {
  return Number.isFinite(Number(value)) ? Number(value) : 0;
}

function renderMetricCards(data) {
  const host = $("#modelMetricGrid");
  const models = data.models || {};
  const order = ["naive_bayes", "logistic_regression", "mlp"];
  const colors = { naive_bayes: "symbol-cyan", logistic_regression: "symbol-blue", mlp: "symbol-violet" };
  const initials = { naive_bayes: "NB", logistic_regression: "LR", mlp: "NN" };
  const cards = order.filter((key) => models[key]).map((key) => {
    const m = models[key];
    const acc = safeNumber(m.accuracy);
    return `<article class="model-metric-card">
      <div class="metric-card-header"><span class="model-symbol ${colors[key]}">${initials[key]}</span><h3>${MODEL_INFO[key].name}</h3></div>
      <div class="metric-main"><strong>${fmtPercent(acc)}</strong><span>test accuracy</span></div>
      <div class="metric-bar"><span style="width:${Math.max(0, Math.min(100, acc * 100))}%"></span></div>
      <div class="metric-stats">
        <div><small>Precision</small><b>${fmtPercent(m.spam_precision)}</b></div>
        <div><small>Recall</small><b>${fmtPercent(m.spam_recall)}</b></div>
        <div><small>F1-score</small><b>${fmtPercent(m.spam_f1)}</b></div>
      </div>
    </article>`;
  });
  host.innerHTML = cards.length ? cards.join("") : '<div class="loading-card">No saved model metrics are available. Run classifier.py to generate the evaluation report.</div>';
}

function renderConfusionMatrices(data) {
  const host = $("#confusionGrid");
  const models = data.models || {};
  const order = ["naive_bayes", "logistic_regression", "mlp"];
  const cards = order.filter((key) => models[key]?.confusion_matrix).map((key) => {
    const cm = models[key].confusion_matrix;
    const cells = [
      { label: "Actual ham · Predicted ham", value: cm.actual_ham_predicted_ham, kind: "good", code: "TN" },
      { label: "Actual ham · Predicted spam", value: cm.actual_ham_predicted_spam, kind: "bad", code: "FP" },
      { label: "Actual spam · Predicted ham", value: cm.actual_spam_predicted_ham, kind: "bad", code: "FN" },
      { label: "Actual spam · Predicted spam", value: cm.actual_spam_predicted_spam, kind: "good", code: "TP" }
    ];
    return `<article class="confusion-card"><h4>${MODEL_INFO[key].name}</h4><p>Actual classes in rows · Predicted classes in columns</p><div class="cm-axis-label">HAM / SPAM OUTCOMES</div><div class="cm-grid">${cells.map((cell) => `<div class="cm-cell cm-${cell.kind}"><b>${Number(cell.value || 0).toLocaleString("en-IN")}</b><span>${cell.code} · ${cell.label}</span></div>`).join("")}</div><div class="cm-legend"><span>● Correct: TN + TP</span><span>● Errors: FP + FN</span></div></article>`;
  });
  host.innerHTML = cards.length ? cards.join("") : '<div class="loading-card">Confusion matrices will appear after a training report is generated.</div>';
}

async function loadMetrics() {
  try {
    const data = await fetchJson("/api/metrics");
    metricsCache = data;
    if (!data.available) {
      $("#metricsSource").textContent = "Evaluation report not found";
      return;
    }
    $("#metricsSource").textContent = data.source || "Latest saved evaluation report";
    $("#reportDate").textContent = data.evaluation_date ? `RUN DATE · ${data.evaluation_date}` : "SAVED TEST REPORT";
    const dataset = data.dataset || {};
    if (dataset.total_messages) $("#heroSamples").textContent = Number(dataset.total_messages).toLocaleString("en-IN");
    const ham = safeNumber(dataset.ham_messages);
    const spam = safeNumber(dataset.spam_messages);
    const total = ham + spam;
    if (total > 0) {
      $("#datasetStats").innerHTML = `<div><b>${Number(dataset.total_messages || total).toLocaleString("en-IN")}</b><small>usable messages</small></div><div><b>${(ham / total * 100).toFixed(1)}%</b><small>ham</small></div><div><b>${(spam / total * 100).toFixed(1)}%</b><small>spam</small></div>`;
    }
    renderMetricCards(data);
    renderConfusionMatrices(data);
  } catch (error) {
    $("#metricsSource").textContent = "Could not load evaluation metrics";
    $("#modelMetricGrid").innerHTML = `<div class="loading-card">${error.message}</div>`;
  }
}

function saveHistory(item) {
  const history = getHistory();
  history.unshift(item);
  localStorage.setItem(HISTORY_KEY, JSON.stringify(history.slice(0, 40)));
  renderHistory();
}

function getHistory() {
  try {
    const value = JSON.parse(localStorage.getItem(HISTORY_KEY) || "[]");
    return Array.isArray(value) ? value : [];
  } catch { return []; }
}

function renderHistory() {
  const history = getHistory();
  $("#historyCount").textContent = history.length ? `${history.length} scan${history.length === 1 ? "" : "s"} saved in this browser` : "No saved scans yet";
  $("#downloadHistory").disabled = !history.length;
  $("#clearHistory").disabled = !history.length;
  const body = $("#historyRows");
  if (!history.length) {
    body.innerHTML = '<tr><td colspan="5" class="empty-cell">Your completed scans will appear here.</td></tr>';
    return;
  }
  body.innerHTML = history.map((item) => `<tr>
    <td title="${escapeHtml(item.message)}">${escapeHtml(item.message)}</td>
    <td><span class="table-tag ${item.prediction === "SPAM" ? "spam" : "ham"}">${item.prediction}</span></td>
    <td>${(item.spam_probability * 100).toFixed(2)}%</td>
    <td>${escapeHtml(item.model_name)}</td><td>${escapeHtml(item.time)}</td>
  </tr>`).join("");
}

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, (char) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[char]));
}

function downloadHistory() {
  const history = getHistory();
  if (!history.length) return;
  const rows = [["message", "prediction", "spam_probability", "model", "timestamp"], ...history.map((row) => [row.message, row.prediction, `${(row.spam_probability * 100).toFixed(2)}%`, row.model_name, row.time])];
  const csv = rows.map((row) => row.map((cell) => `"${String(cell).replace(/"/g, '""')}"`).join(",")).join("\r\n");
  const url = URL.createObjectURL(new Blob([csv], { type: "text/csv;charset=utf-8" }));
  const anchor = document.createElement("a");
  anchor.href = url; anchor.download = "spam-guard-browser-history.csv"; anchor.click();
  URL.revokeObjectURL(url);
}

async function runScan() {
  const message = $("#messageInput").value.trim();
  if (!message) { showToast("Enter a message before analysing."); return; }
  const model = selectedModel();
  const button = $("#scanButton");
  button.disabled = true;
  button.innerHTML = '<span class="spinner"></span> Analysing…';
  try {
    const result = await fetchJson("/api/predict", {
      method: "POST",
      body: JSON.stringify({ message, model })
    });
    lastPrediction = { ...result, timestamp: new Date().toISOString() };
    renderResult(result);
    saveHistory({
      message,
      prediction: result.prediction,
      spam_probability: result.spam_probability,
      model_name: result.model_name,
      time: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" })
    });
    $("#resultWrap").scrollIntoView({ behavior: "smooth", block: "start" });
    showToast("Analysis complete. Result added to this browser's history.");
  } catch (error) {
    showToast(error.message || "Prediction failed. Check the API and trained model files.");
  } finally {
    button.innerHTML = '<span class="scan-icon">⌕</span> Analyse message <span class="button-arrow">→</span>';
    updateCharacterCount();
  }
}

function renderResult(result) {
  const isSpam = result.prediction === "SPAM";
  const card = $("#resultCard");
  card.classList.toggle("spam-result", isSpam);
  card.classList.toggle("ham-result", !isSpam);
  $("#resultWrap").hidden = false;
  $("#resultStatus").textContent = isSpam ? "SPAM PATTERN DETECTED" : "LIKELY NORMAL MESSAGE";
  $("#resultModel").textContent = result.model_name;
  $("#resultTitle").textContent = isSpam ? "Treat this message with caution." : "No strong spam pattern detected.";
  $("#resultExplanation").textContent = result.explanation;
  $("#spamProbability").textContent = `${(result.spam_probability * 100).toFixed(2)}%`;
  $("#hamProbability").textContent = `${(result.ham_probability * 100).toFixed(2)}%`;
  $("#messageSize").textContent = `${result.characters} chars · ${result.words} words`;
  $("#scoreLarge").textContent = `${(result.spam_probability * 100).toFixed(2)}%`;
  $("#probabilityFill").style.width = `${Math.max(0, Math.min(100, result.spam_probability * 100))}%`;
  $("#probabilityFill").classList.toggle("spam-fill", isSpam);
}

function initNavigation() {
  const nav = $(".main-nav");
  $("#mobileMenu").addEventListener("click", () => {
    const open = nav.classList.toggle("open");
    $("#mobileMenu").setAttribute("aria-expanded", String(open));
    $("#mobileMenu").textContent = open ? "×" : "☰";
  });
  $$(".nav-link").forEach((link) => link.addEventListener("click", () => {
    nav.classList.remove("open");
    $("#mobileMenu").setAttribute("aria-expanded", "false");
    $("#mobileMenu").textContent = "☰";
    $$(".nav-link").forEach((item) => item.classList.remove("active"));
    link.classList.add("active");
  }));
  const sections = ["home", "classifier", "performance", "about"];
  const observer = new IntersectionObserver((entries) => {
    entries.forEach((entry) => {
      if (entry.isIntersecting) {
        $$(".nav-link").forEach((link) => link.classList.toggle("active", link.dataset.nav === entry.target.id));
      }
    });
  }, { rootMargin: "-35% 0px -55% 0px" });
  sections.forEach((id) => { const node = document.getElementById(id); if (node) observer.observe(node); });
}

function initEvents() {
  $$("input[name='model']").forEach((input) => input.addEventListener("change", updateModelSelection));
  $("#messageInput").addEventListener("input", updateCharacterCount);
  $("#scanButton").addEventListener("click", runScan);
  $$(".sample-chip").forEach((button) => button.addEventListener("click", () => {
    const sample = samples[button.dataset.sample];
    $("#messageInput").value = sample || "";
    updateCharacterCount();
    $("#messageInput").focus();
  }));
  $("#downloadHistory").addEventListener("click", downloadHistory);
  $("#clearHistory").addEventListener("click", () => {
    localStorage.removeItem(HISTORY_KEY); renderHistory(); showToast("Browser history cleared.");
  });
  $("#copyResult").addEventListener("click", async () => {
    if (!lastPrediction) return;
    const summary = `${lastPrediction.model_name}\nPrediction: ${lastPrediction.prediction}\nSpam probability: ${(lastPrediction.spam_probability * 100).toFixed(2)}%\n${lastPrediction.explanation}`;
    try { await navigator.clipboard.writeText(summary); showToast("Result summary copied."); }
    catch { showToast("Clipboard permission was unavailable in this browser."); }
  });
}

window.addEventListener("DOMContentLoaded", () => {
  initNavigation();
  initEvents();
  updateModelSelection();
  updateCharacterCount();
  renderHistory();
  checkHealth();
  loadMetrics();
});
