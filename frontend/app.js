const els = {
  healthStatus: document.getElementById("healthStatus"),
  splitStat: document.getElementById("splitStat"),
  accStat: document.getElementById("accStat"),
  aucStat: document.getElementById("aucStat"),
  dropzone: document.getElementById("dropzone"),
  fileInput: document.getElementById("fileInput"),
  previewCard: document.getElementById("previewCard"),
  previewImg: document.getElementById("previewImg"),
  previewSource: document.getElementById("previewSource"),
  previewDims: document.getElementById("previewDims"),
  previewFilename: document.getElementById("previewFilename"),
  reanalyzeBtn: document.getElementById("reanalyzeBtn"),
  unseenCountText: document.getElementById("unseenCountText"),
  shuffleBtn: document.getElementById("shuffleBtn"),
  stageFilters: document.getElementById("stageFilters"),
  samplesGrid: document.getElementById("samplesGrid"),
  latencyBadge: document.getElementById("latencyBadge"),
  emptyState: document.getElementById("emptyState"),
  loadingState: document.getElementById("loadingState"),
  errorBanner: document.getElementById("errorBanner"),
  resultContent: document.getElementById("resultContent"),
  verdictBanner: document.getElementById("verdictBanner"),
  riskPill: document.getElementById("riskPill"),
  verdictTitle: document.getElementById("verdictTitle"),
  verdictHeadline: document.getElementById("verdictHeadline"),
  ringProgress: document.getElementById("ringProgress"),
  confidencePct: document.getElementById("confidencePct"),
  groundTruthCard: document.getElementById("groundTruthCard"),
  gtActualText: document.getElementById("gtActualText"),
  gtMatchBadge: document.getElementById("gtMatchBadge"),
  probNoDr: document.getElementById("probNoDr"),
  probDr: document.getElementById("probDr"),
  barNoDr: document.getElementById("barNoDr"),
  barDr: document.getElementById("barDr"),
  topStageChip: document.getElementById("topStageChip"),
  stageBars: document.getElementById("stageBars"),
  guidanceSummary: document.getElementById("guidanceSummary"),
  historySection: document.getElementById("historySection"),
  historyStrip: document.getElementById("historyStrip"),
  clearHistoryBtn: document.getElementById("clearHistoryBtn"),
};

const RING_CIRCUMFERENCE = 2 * Math.PI * 42;
let activeStageFilter = "all";
let currentSelection = null; // { type: 'file', file, previewUrl } | { type: 'sample', sample }
const sessionHistory = [];

async function init() {
  await Promise.all([loadHealth(), loadSamples()]);
  wireEvents();
}

async function loadHealth() {
  try {
    const res = await fetch("/api/health");
    if (!res.ok) throw new Error("Backend not ready");
    const data = await res.json();

    els.healthStatus.classList.add("ready");
    els.healthStatus.innerHTML = `<span class="dot"></span><span>Model Ready (${data.device.toUpperCase()})</span>`;
    els.splitStat.textContent = `${data.train_count.toLocaleString()} / ${data.test_count.toLocaleString()}`;
    els.accStat.textContent = `${data.test_accuracy}%`;
    els.aucStat.textContent = `${data.test_roc_auc}`;
    els.unseenCountText.textContent = `${data.test_count} test images never seen during training`;
  } catch (err) {
    els.healthStatus.innerHTML = `<span class="dot"></span><span>Backend Offline</span>`;
    showError(err.message);
  }
}

async function loadSamples() {
  els.samplesGrid.innerHTML = `<div class="samples-loading">Loading unseen 20% test images…</div>`;
  try {
    const res = await fetch(`/api/samples?stage=${encodeURIComponent(activeStageFilter)}&limit=10`);
    const data = await res.json();

    if (!data.items.length) {
      els.samplesGrid.innerHTML = `<div class="samples-loading">No samples found for this filter.</div>`;
      return;
    }

    els.samplesGrid.innerHTML = "";
    data.items.forEach((sample) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "sample-tile";
      btn.dataset.sampleId = String(sample.id);
      btn.title = `${sample.filename} (${sample.actual_stage})`;
      btn.innerHTML = `
        <img src="${sample.image_url}" alt="${sample.actual_stage} eye scan" loading="lazy" />
        <span class="sample-tag">${sample.actual_stage.replace("_", " ")}</span>
      `;
      btn.addEventListener("click", () => selectSample(sample, btn));
      els.samplesGrid.appendChild(btn);
    });
  } catch (err) {
    els.samplesGrid.innerHTML = `<div class="samples-loading">Failed to load test samples.</div>`;
  }
}

function wireEvents() {
  els.dropzone.addEventListener("click", () => els.fileInput.click());
  els.dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      els.fileInput.click();
    }
  });

  els.fileInput.addEventListener("change", (e) => {
    const file = e.target.files?.[0];
    if (file) handleFileSelected(file);
  });

  els.dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    els.dropzone.classList.add("dragover");
  });
  els.dropzone.addEventListener("dragleave", () => els.dropzone.classList.remove("dragover"));
  els.dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    els.dropzone.classList.remove("dragover");
    const file = e.dataTransfer?.files?.[0];
    if (file) handleFileSelected(file);
  });

  els.reanalyzeBtn.addEventListener("click", () => {
    if (!currentSelection) return;
    if (currentSelection.type === "file") {
      analyzeUploadedFile(currentSelection.file, currentSelection.previewUrl);
    } else {
      analyzeSample(currentSelection.sample);
    }
  });

  els.shuffleBtn.addEventListener("click", loadSamples);

  els.stageFilters.querySelectorAll(".filter-pill").forEach((pill) => {
    pill.addEventListener("click", () => {
      els.stageFilters.querySelectorAll(".filter-pill").forEach((p) => p.classList.remove("active"));
      pill.classList.add("active");
      activeStageFilter = pill.dataset.stage || "all";
      loadSamples();
    });
  });

  els.clearHistoryBtn.addEventListener("click", () => {
    sessionHistory.length = 0;
    renderHistory();
  });
}

function handleFileSelected(file) {
  clearSampleHighlight();
  const previewUrl = URL.createObjectURL(file);
  currentSelection = { type: "file", file, previewUrl };
  showPreview(previewUrl, file.name, "Uploaded Photo", "Measuring…");
  analyzeUploadedFile(file, previewUrl);
}

function selectSample(sample, tileEl) {
  clearSampleHighlight();
  tileEl.classList.add("active");
  currentSelection = { type: "sample", sample };
  showPreview(sample.image_url, sample.filename, "Unseen 20% Test Split", "224 × 224 px");
  analyzeSample(sample);
}

function clearSampleHighlight() {
  els.samplesGrid.querySelectorAll(".sample-tile.active").forEach((t) => t.classList.remove("active"));
}

function showPreview(imgUrl, filename, sourceLabel, dimsText) {
  els.previewCard.classList.remove("hidden");
  els.previewImg.src = imgUrl;
  els.previewFilename.textContent = filename;
  els.previewSource.textContent = sourceLabel;
  els.previewDims.textContent = dimsText;
}

function setAnalyzingUI() {
  els.emptyState.classList.add("hidden");
  els.errorBanner.classList.add("hidden");
  els.resultContent.classList.add("hidden");
  els.loadingState.classList.remove("hidden");
}

function showError(msg) {
  els.loadingState.classList.add("hidden");
  els.errorBanner.textContent = msg;
  els.errorBanner.classList.remove("hidden");
}

async function analyzeUploadedFile(file, previewUrl) {
  setAnalyzingUI();
  const form = new FormData();
  form.append("file", file);

  try {
    const res = await fetch("/api/predict", { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Prediction failed");
    renderResult(data, previewUrl);
  } catch (err) {
    showError(err.message);
  }
}

async function analyzeSample(sample) {
  setAnalyzingUI();
  try {
    const res = await fetch(`/api/predict-sample/${sample.id}`, { method: "POST" });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Sample prediction failed");
    renderResult(data, sample.image_url);
  } catch (err) {
    showError(err.message);
  }
}

function renderResult(data, previewUrl, recordHistory = true) {
  els.loadingState.classList.add("hidden");
  els.errorBanner.classList.add("hidden");
  els.resultContent.classList.remove("hidden");

  if (data.image_dimensions) {
    els.previewDims.textContent = `${data.image_dimensions.width} × ${data.image_dimensions.height} px`;
  }

  els.latencyBadge.textContent = `${data.inference_ms} ms`;
  els.latencyBadge.classList.remove("hidden");

  els.verdictBanner.classList.toggle("warn", Boolean(data.has_dr));
  els.riskPill.textContent = data.guidance.risk_level;
  els.verdictTitle.textContent = data.diagnosis;
  els.verdictHeadline.textContent = data.guidance.headline;
  els.confidencePct.textContent = `${data.confidence.toFixed(1)}%`;

  const offset = RING_CIRCUMFERENCE * (1 - Math.min(100, Math.max(0, data.confidence)) / 100);
  els.ringProgress.style.strokeDashoffset = String(offset);

  if (data.source === "unseen_20pct_test_split") {
    els.groundTruthCard.classList.remove("hidden");
    els.gtActualText.textContent = `${data.actual_stage.replace("_", " ")} (${data.actual_binary})`;
    els.gtMatchBadge.textContent = data.matched_actual ? "Prediction Matched ✓" : "Prediction Mismatch ✕";
    els.gtMatchBadge.className = `gt-match-badge ${data.matched_actual ? "hit" : "miss"}`;
  } else {
    els.groundTruthCard.classList.add("hidden");
  }

  const noDrPct = data.binary_probabilities.no_dr;
  const drPct = data.binary_probabilities.dr;
  els.probNoDr.textContent = `${noDrPct.toFixed(2)}%`;
  els.probDr.textContent = `${drPct.toFixed(2)}%`;
  els.barNoDr.style.width = `${noDrPct}%`;
  els.barDr.style.width = `${drPct}%`;

  els.topStageChip.textContent = `Est. Stage: ${data.estimated_stage.replace("_", " ")} (${data.stage_confidence.toFixed(1)}%)`;

  els.stageBars.innerHTML = "";
  Object.entries(data.stage_probabilities).forEach(([stage, pct]) => {
    const isTop = stage === data.estimated_stage;
    const row = document.createElement("div");
    row.className = "bar-row";

    const labelRow = document.createElement("div");
    labelRow.className = "bar-label-row";
    const stageSpan = document.createElement("span");
    stageSpan.textContent = stage.replace("_", " ");
    const pctStrong = document.createElement("strong");
    pctStrong.textContent = `${pct.toFixed(2)}%`;
    labelRow.append(stageSpan, pctStrong);

    const track = document.createElement("div");
    track.className = "bar-track";
    const fill = document.createElement("div");
    fill.className = `bar-fill stage ${isTop ? "top" : ""}`;
    fill.style.width = `${pct}%`;
    track.appendChild(fill);

    row.append(labelRow, track);
    els.stageBars.appendChild(row);
  });

  els.guidanceSummary.textContent = data.guidance.summary;

  if (recordHistory) {
    addToHistory(data, previewUrl);
  }
}

function addToHistory(data, previewUrl) {
  const existingIdx = sessionHistory.findIndex((item) => item.data.filename === data.filename && item.data.source === data.source);
  if (existingIdx !== -1) sessionHistory.splice(existingIdx, 1);

  sessionHistory.unshift({ data, previewUrl });
  if (sessionHistory.length > 8) sessionHistory.pop();
  renderHistory();
}

function renderHistory() {
  if (!sessionHistory.length) {
    els.historySection.classList.add("hidden");
    els.historyStrip.innerHTML = "";
    return;
  }

  els.historySection.classList.remove("hidden");
  els.historyStrip.innerHTML = "";

  sessionHistory.forEach((entry) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "history-chip";

    const img = document.createElement("img");
    img.src = entry.previewUrl;
    img.alt = entry.data.filename;

    const label = document.createElement("span");
    label.textContent = `${entry.data.has_dr ? "DR" : "No DR"} · ${entry.data.confidence.toFixed(0)}%`;

    btn.append(img, label);
    btn.addEventListener("click", () => {
      showPreview(
        entry.previewUrl,
        entry.data.filename,
        entry.data.source === "upload" ? "Uploaded Photo" : "Unseen 20% Test Split",
        entry.data.image_dimensions ? `${entry.data.image_dimensions.width} × ${entry.data.image_dimensions.height} px` : "—"
      );
      renderResult(entry.data, entry.previewUrl, false);
    });
    els.historyStrip.appendChild(btn);
  });
}

init();
