import { apiFetch, DEFAULT_SCAN_OPTS } from "./session_api.js";
import {
  multiStickyFrame,
  setMultiStickyConfig,
  resetMultiStickyDefaults,
  applyMultiStickyPreset,
  resetMultiStickySession,
  stepMultiStickySession,
  stepBackMultiStickySession,
} from "./multi_sticky_module.js";

const DEFAULT_CONFIG = {
  ss_value: 3,
  ss_delay: 0,
  ll_value: 20,
  ll_delay: 12,
  length: null,
  horizon: 10,
  discount_factor: 0.6,
  max_steps: null,
  vision: "long",
};

/** Independent defaults for Hyperbolic Curves. */
const HYPERBOLIC_DEFAULT_CONFIG = {
  ...DEFAULT_CONFIG,
  ss_value: 11,
  ss_delay: 9,
  ll_value: 20,
  ll_delay: 12,
};

const DEFAULT_VISION = DEFAULT_CONFIG.vision;
const DEFAULT_DELAY_MAX = 24;
const DEFAULT_DELAY_STEP = 4;
const DEFAULT_STICKINESS = 0.6;
const DEFAULT_LEARN_STICKINESS = true;
const DEFAULT_PRIOR_ALPHA = 1;
const DEFAULT_PRIOR_BETA = 1;
const DEFAULT_PRIOR_MEAN = 0.5;
const STEPPABLE_DEMOS = new Set([
  "hyperbolic_ss_ll",
  "sticky_step",
  "soph_shared",
]);

function isStickyStepDemo(d) {
  return d === "sticky_step" || d === "soph_shared";
}

let vision = DEFAULT_VISION;
let learnStickiness = !!DEFAULT_LEARN_STICKINESS;
let demo = "hyperbolic_ss_ll";
let stickyClickBound = false;
let scanClickBound = false;
let configTimer = null;
let stickyOptsTimer = null;
let scanTimer = null;
let finished = false;
let lastScanSummary = null;
let lastScanRows = [];
const DEFAULT_SCAN = { ...DEFAULT_SCAN_OPTS };

/** Live parameter bags — hyperbolic is independent of the agent demos. */
const configBags = {
  hyperbolic: structuredClone(HYPERBOLIC_DEFAULT_CONFIG),
  main: structuredClone(DEFAULT_CONFIG),
};

const metaEl = document.getElementById("meta");
const metaGraphEl = document.getElementById("metaGraph");
const metaSailsEl = document.getElementById("metaSails");
const singleViewEl = document.getElementById("singleView");
const stickyStackEl = document.getElementById("stickyStack");
const stickyStepOptsEl = document.getElementById("stickyStepOpts");
const paramsPanelLabel = document.getElementById("paramsPanelLabel");
const ssValueEl = document.getElementById("ssValue");
const ssDelayEl = document.getElementById("ssDelay");
const llValueEl = document.getElementById("llValue");
const llDelayEl = document.getElementById("llDelay");
const lengthEl = document.getElementById("length");
const horizonEl = document.getElementById("horizon");
const discountFactorEl = document.getElementById("discountFactor");
const maxStepsEl = document.getElementById("maxSteps");
const visionShort = document.getElementById("visionShort");
const visionLong = document.getElementById("visionLong");
const learnStickinessOff = document.getElementById("learnStickinessOff");
const learnStickinessOn = document.getElementById("learnStickinessOn");
const stickyStepPriorAlphaEl = document.getElementById("stickyStepPriorAlpha");
const stickyStepPriorBetaEl = document.getElementById("stickyStepPriorBeta");
const stickyStepPriorMeanEl = document.getElementById("stickyStepPriorMean");
const sophDepthEl = document.getElementById("sophDepth");
const sophDepthWrap = document.getElementById("sophDepthWrap");
const scanSophDepthEl = document.getElementById("scanSophDepth");
const scanSophDepthWrap = document.getElementById("scanSophDepthWrap");
const delayMaxEl = document.getElementById("delayMax");
const delayStepEl = document.getElementById("delayStep");
const stickinessEl = document.getElementById("stickiness");
const sailsStickinessEl = document.getElementById("sailsStickiness");
const sailsStickinessValEl = document.getElementById("sailsStickinessVal");
const btnStep = document.getElementById("btnStep");
const btnStepBack = document.getElementById("btnStepBack");
const btnReset = document.getElementById("btnReset");
const btnResetDefaults = document.getElementById("btnResetDefaults");
const stepHint = document.getElementById("stepHint");
const chromeSteppable = document.getElementById("chromeSteppable");
const chromeSticky = document.getElementById("chromeSticky");
const chromeScan = document.getElementById("chromeScan");
const scanAgentTypeEl = document.getElementById("scanAgentType");
const scanNStepsEl = document.getElementById("scanNSteps");
const scanSMinEl = document.getElementById("scanSMin");
const scanSMaxEl = document.getElementById("scanSMax");
const scanSStepEl = document.getElementById("scanSStep");
const scanStrengthMinEl = document.getElementById("scanStrengthMin");
const scanStrengthMaxEl = document.getElementById("scanStrengthMax");
const scanStrengthValEl = document.getElementById("scanStrengthVal");
const btnScanRun = document.getElementById("btnScanRun");
const btnScanSummary = document.getElementById("btnScanSummary");
const btnScanSummaryClose = document.getElementById("btnScanSummaryClose");
const scanSummaryDialog = document.getElementById("scanSummaryDialog");
const scanSummaryBody = document.getElementById("scanSummaryBody");

function optionalToInput(value) {
  return value == null || value === "" ? "" : String(value);
}

function configBagKey(forDemo = demo) {
  return forDemo === "hyperbolic_ss_ll" ? "hyperbolic" : "main";
}

function defaultsForDemo(forDemo = demo) {
  return forDemo === "hyperbolic_ss_ll"
    ? HYPERBOLIC_DEFAULT_CONFIG
    : DEFAULT_CONFIG;
}

function applyConfigObjectToForm(cfg) {
  ssValueEl.value = cfg.ss_value;
  ssDelayEl.value = cfg.ss_delay;
  llValueEl.value = cfg.ll_value;
  llDelayEl.value = cfg.ll_delay;
  lengthEl.value = optionalToInput(cfg.length);
  horizonEl.value = optionalToInput(cfg.horizon);
  discountFactorEl.value = cfg.discount_factor;
  maxStepsEl.value = optionalToInput(cfg.max_steps);
  vision = cfg.vision || DEFAULT_VISION;
  syncVisionButtons();
  clearConfigError();
}

function saveFormToConfigBag(forDemo = demo) {
  Object.assign(configBags[configBagKey(forDemo)], currentConfig());
}

function applyDefaultsToForm() {
  const defaults = defaultsForDemo();
  Object.assign(configBags[configBagKey()], structuredClone(defaults));
  applyConfigObjectToForm(defaults);
  learnStickiness = !!DEFAULT_LEARN_STICKINESS;
  stickyStepPriorAlphaEl.value = String(DEFAULT_PRIOR_ALPHA);
  stickyStepPriorBetaEl.value = String(DEFAULT_PRIOR_BETA);
  if (sophDepthEl) sophDepthEl.value = String(DEFAULT_SCAN.soph_depth ?? 6);
  if (scanSophDepthEl) scanSophDepthEl.value = String(DEFAULT_SCAN.soph_depth ?? 6);
  syncStickyPriorMeanLabel(DEFAULT_PRIOR_MEAN);
  syncLearnStickinessButtons();
}

function syncChrome() {
  const steppable = STEPPABLE_DEMOS.has(demo);
  const sticky = demo === "sticky";
  const scan = demo === "scan";
  const isMs = demo === "multi_sticky";
  document.getElementById("sharedParamsPanel").classList.toggle("hidden", isMs);
  document.getElementById("multiStickyParamsPanel").classList.toggle("hidden", !isMs);
  chromeSteppable.classList.toggle("hidden", !steppable);
  chromeSticky.classList.toggle("hidden", !sticky);
  chromeScan.classList.toggle("hidden", !scan);
  document.getElementById("chromeMultiSticky").classList.toggle("hidden", !isMs);
  stickyStepOptsEl.classList.toggle("hidden", !isStickyStepDemo(demo));
  if (sophDepthWrap) sophDepthWrap.classList.toggle("hidden", demo !== "soph_shared");
  btnStepBack.classList.toggle("hidden", demo !== "hyperbolic_ss_ll");
  if (isStickyStepDemo(demo)) {
    stepHint.textContent =
      "Step advances one decision day; intent is realized and belief updates from stick/switch choices";
  } else if (demo === "hyperbolic_ss_ll") {
    stepHint.textContent = "Step moves the rewards one hour closer";
  } else {
    stepHint.textContent = "";
  }
  paramsPanelLabel.textContent =
    demo === "hyperbolic_ss_ll" ? "Hyperbolic parameters" : "Main parameters";
  document.querySelectorAll(".param-agent").forEach((el) => {
    el.classList.toggle("hidden", demo === "hyperbolic_ss_ll");
  });
}

function syncVisionButtons() {
  visionShort.classList.toggle("active", vision === "short");
  visionLong.classList.toggle("active", vision === "long");
}
syncVisionButtons();

function syncLearnStickinessButtons() {
  learnStickinessOff.classList.toggle("active", !learnStickiness);
  learnStickinessOn.classList.toggle("active", learnStickiness);
}
syncLearnStickinessButtons();

function parseOptionalInt(raw) {
  const s = String(raw).trim();
  if (s === "") return null;
  const n = parseInt(s, 10);
  return Number.isFinite(n) ? n : null;
}

function currentConfig() {
  return {
    ss_value: parseFloat(ssValueEl.value),
    ss_delay: parseInt(ssDelayEl.value, 10),
    ll_value: parseFloat(llValueEl.value),
    ll_delay: parseInt(llDelayEl.value, 10),
    length: parseOptionalInt(lengthEl.value),
    horizon: parseOptionalInt(horizonEl.value),
    discount_factor: parseFloat(discountFactorEl.value),
    max_steps: parseOptionalInt(maxStepsEl.value),
    vision: vision,
  };
}

function clearConfigError() {
  const errEl = document.getElementById("configError");
  errEl.textContent = "";
  errEl.classList.remove("visible");
  [lengthEl, horizonEl, discountFactorEl, maxStepsEl].forEach((el) =>
    el.classList.remove("field-error")
  );
}

function showConfigError(message, fields) {
  const errEl = document.getElementById("configError");
  errEl.textContent = message;
  errEl.classList.add("visible");
  const f = fields || [];
  lengthEl.classList.toggle("field-error", f.includes("length"));
  horizonEl.classList.toggle("field-error", f.includes("horizon"));
  discountFactorEl.classList.toggle("field-error", f.includes("discount_factor"));
  maxStepsEl.classList.toggle("field-error", f.includes("max_steps"));
}

function syncViewPanes() {
  const sticky = demo === "sticky";
  singleViewEl.classList.toggle("hidden", sticky);
  stickyStackEl.classList.toggle("hidden", !sticky);
}

async function setDemo(name) {
  if (name === demo) return;
  if (demo !== "multi_sticky") saveFormToConfigBag(demo);
  demo = name;
  document.querySelectorAll(".tabs button").forEach((b) => {
    b.classList.toggle("active", b.dataset.demo === name);
  });
  if (name === "multi_sticky") {
    syncChrome();
    syncViewPanes();
    loadMultiStickyFrame();
    return;
  }
  applyConfigObjectToForm(configBags[configBagKey(name)]);
  syncChrome();
  syncViewPanes();
  finished = false;
  btnStep.disabled = false;
  try {
    await pushConfig();
    if (isStickyStepDemo(demo)) {
      await apiFetch("/api/steppable/sticky_options", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          demo,
          learn_stickiness: learnStickiness,
          prior_alpha: clampPositive(
            stickyStepPriorAlphaEl.value,
            DEFAULT_PRIOR_ALPHA
          ),
          prior_beta: clampPositive(
            stickyStepPriorBetaEl.value,
            DEFAULT_PRIOR_BETA
          ),
          soph_depth: parseSophDepth(sophDepthEl && sophDepthEl.value),
        }),
      });
      const res = await apiFetch("/api/steppable/reset", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ demo }),
      });
      if (!res.ok) throw new Error("HTTP " + res.status);
      draw(await res.json());
    } else if (demo === "hyperbolic_ss_ll") {
      const res = await apiFetch("/api/steppable/reset", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ demo: "hyperbolic_ss_ll" }),
      });
      if (!res.ok) throw new Error("HTTP " + res.status);
      draw(await res.json());
    } else if (demo === "scan") {
      syncScanSophDepthVisibility();
      await runScan();
    } else {
      await refresh();
    }
  } catch (err) {
    if (!err.configError) {
      metaEl.textContent = "Failed to switch demo: " + err;
    }
  }
}

document.querySelectorAll(".tabs button").forEach((b) => {
  b.addEventListener("click", () => setDemo(b.dataset.demo));
});

visionShort.addEventListener("click", () => {
  vision = "short";
  syncVisionButtons();
  scheduleConfig();
});
visionLong.addEventListener("click", () => {
  vision = "long";
  syncVisionButtons();
  scheduleConfig();
});

learnStickinessOff.addEventListener("click", () => {
  learnStickiness = false;
  syncLearnStickinessButtons();
  scheduleStickyOptions();
});
learnStickinessOn.addEventListener("click", () => {
  learnStickiness = true;
  syncLearnStickinessButtons();
  scheduleStickyOptions();
});

function parseStickinessDraft(raw) {
  // Allow in-progress decimals ("0.", ".", "") without rewriting the input.
  const s = String(raw).trim();
  if (s === "" || s === "." || s === "-." || s.endsWith(".")) return null;
  const n = Number(s);
  if (!Number.isFinite(n)) return null;
  return Math.max(0, Math.min(1, Math.round(n * 100) / 100));
}

function parsePositiveDraft(raw) {
  const s = String(raw).trim();
  if (s === "" || s === "." || s.endsWith(".")) return null;
  const n = Number(s);
  if (!Number.isFinite(n) || n <= 0) return null;
  return n;
}

function clampPositive(raw, fallback) {
  const n = Number(raw);
  if (!Number.isFinite(n) || n <= 0) return fallback;
  return n;
}

function parseSophDepth(raw) {
  const n = Math.trunc(Number(raw));
  if (!Number.isFinite(n) || n < 0) return Math.trunc(DEFAULT_SCAN.soph_depth ?? 6);
  return n;
}

function syncScanSophDepthVisibility() {
  if (!scanSophDepthWrap || !scanAgentTypeEl) return;
  const sophisticated = (scanAgentTypeEl.value || "sticky_step") === "soph_shared";
  scanSophDepthWrap.classList.remove("hidden");
  if (scanSophDepthEl) scanSophDepthEl.disabled = !sophisticated;
}

function syncStickyPriorMeanLabel(mean) {
  const m = Number(mean);
  const text = Number.isFinite(m) ? m.toFixed(3) : "—";
  stickyStepPriorMeanEl.textContent = `fixed s=α/(α+β)=${text}`;
}

async function pushStickyOptions({ normalizeInputs = false } = {}) {
  let prior_alpha = parsePositiveDraft(stickyStepPriorAlphaEl.value);
  let prior_beta = parsePositiveDraft(stickyStepPriorBetaEl.value);
  if (normalizeInputs) {
    prior_alpha = clampPositive(stickyStepPriorAlphaEl.value, DEFAULT_PRIOR_ALPHA);
    prior_beta = clampPositive(stickyStepPriorBetaEl.value, DEFAULT_PRIOR_BETA);
    stickyStepPriorAlphaEl.value = String(prior_alpha);
    stickyStepPriorBetaEl.value = String(prior_beta);
  } else if (prior_alpha == null || prior_beta == null) {
    // Still typing a decimal — wait for a complete value.
    return null;
  }
  syncStickyPriorMeanLabel(prior_alpha / (prior_alpha + prior_beta));
  const res = await apiFetch("/api/steppable/sticky_options", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      demo,
      learn_stickiness: learnStickiness,
      prior_alpha,
      prior_beta,
      soph_depth: parseSophDepth(sophDepthEl && sophDepthEl.value),
    }),
  });
  if (!res.ok) throw new Error("HTTP " + res.status);
  const payload = await res.json();
  if (payload.options && payload.options.perceived_s != null) {
    syncStickyPriorMeanLabel(payload.options.perceived_s);
  }
  draw(payload);
  return payload;
}

function scheduleStickyOptions() {
  if (!isStickyStepDemo(demo)) return;
  clearTimeout(stickyOptsTimer);
  stickyOptsTimer = setTimeout(async () => {
    try {
      await pushStickyOptions();
    } catch (err) {
      metaEl.textContent = "Sticky options failed: " + err;
    }
  }, 40);
}

stickyStepPriorAlphaEl.addEventListener("input", scheduleStickyOptions);
stickyStepPriorBetaEl.addEventListener("input", scheduleStickyOptions);
stickyStepPriorAlphaEl.addEventListener("change", () => {
  pushStickyOptions({ normalizeInputs: true }).catch((err) => {
    metaEl.textContent = "Sticky options failed: " + err;
  });
});
stickyStepPriorBetaEl.addEventListener("change", () => {
  pushStickyOptions({ normalizeInputs: true }).catch((err) => {
    metaEl.textContent = "Sticky options failed: " + err;
  });
});
if (sophDepthEl) {
  sophDepthEl.addEventListener("input", scheduleStickyOptions);
  sophDepthEl.addEventListener("change", () => {
    sophDepthEl.value = String(parseSophDepth(sophDepthEl.value));
    pushStickyOptions({ normalizeInputs: true }).catch((err) => {
      metaEl.textContent = "Sticky options failed: " + err;
    });
  });
}

async function pushConfig() {
  const cfg = currentConfig();
  // Client-side guard so both-none fails immediately with highlighted fields
  if (cfg.length === null && cfg.horizon === null) {
    const msg =
      "Env length and agent horizon cannot both be none — set at least one.";
    showConfigError(msg, ["length", "horizon"]);
    const err = new Error(msg);
    err.configError = true;
    throw err;
  }
  const res = await apiFetch("/api/config", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(cfg),
  });
  const body = await res.json().catch(() => ({}));
  if (!res.ok) {
    const msg = body.error || ("config HTTP " + res.status);
    showConfigError(msg, body.fields || ["length", "horizon"]);
    const err = new Error(msg);
    err.configError = true;
    throw err;
  }
  clearConfigError();
  saveFormToConfigBag();
  finished = false;
  btnStep.disabled = false;
}

function clampStickiness(raw) {
  let s = Number(raw);
  if (!Number.isFinite(s)) s = DEFAULT_STICKINESS;
  s = Math.max(0, Math.min(1, s));
  return Math.round(s * 100) / 100;
}

function syncSailsStickinessLabel(s) {
  if (!sailsStickinessValEl) return;
  sailsStickinessValEl.textContent = Number(s).toFixed(2);
}

function setStickiness(raw) {
  const s = clampStickiness(raw);
  stickinessEl.value = String(s);
  if (sailsStickinessEl) sailsStickinessEl.value = String(s);
  syncSailsStickinessLabel(s);
}

function plotOpts() {
  return {
    responsive: true,
    displayModeBar: true,
    displaylogo: false,
    scrollZoom: false,
    modeBarButtonsToRemove: ["lasso2d", "select2d"],
  };
}

function baseLayout(payload, uirevision) {
  const layout = Object.assign(
    {
      font: {
        family: "Iowan Old Style, Palatino Linotype, Georgia, serif",
        size: Math.round(13 * UI_SCALE),
      },
      paper_bgcolor: "#fff",
      plot_bgcolor: "#fafbfc",
    },
    payload.layout || {}
  );
  if (!layout.uirevision) {
    layout.uirevision = uirevision;
  }
  // Match ~80% UI scale without CSS zoom (keeps Plotly clicks working).
  if (typeof layout.height === "number") {
    layout.height = Math.round(layout.height * UI_SCALE);
  }
  return layout;
}

function fillMeta(el, payload) {
  const m = payload.meta || {};
  if (payload.kind === "sticky") {
    el.textContent =
      `delays = [${(m.delays || []).join(", ")}]h · LL = ${m.reward_LL} · ` +
      `horizon = ${m.horizon} · discount_factor = ${m.discount_factor}`;
  } else if (payload.kind === "sticky_scan") {
    const nLo = m.filter_strength_min ?? m.strength_min;
    const nHi = m.filter_strength_max ?? m.strength_max;
    let priorBit = " · click a row for prior Beta(α, β)";
    if (m.selected_alpha != null && m.selected_beta != null) {
      priorBit =
        ` · selected prior α=${m.selected_alpha} β=${m.selected_beta}` +
        ` N=${m.selected_n ?? "—"}` +
        ` mean s=${Number(m.selected_s).toFixed(4)}`;
    }
    const agentLabels = {
      sticky_step: "Sticky Step (Naive)",
      soph_shared: "Sophisticated Stickiness",
    };
    const agentLabel = agentLabels[m.agent_type] || "Sticky Step (Naive)";
    const depthBit =
      m.agent_type === "soph_shared" && m.soph_depth != null
        ? `depth=${m.soph_depth} · `
        : "";
    el.textContent =
      `Scan (${agentLabel}) · steps=${m.n_steps ?? "—"} · points=${m.n_points ?? "—"} · ` +
      depthBit +
      `s ∈ [${Number(m.s_min).toFixed(3)}, ${Number(m.s_max).toFixed(3)}] · ` +
      `view N=α+β ∈ [${nLo ?? "—"}, ${nHi ?? "—"}]` +
      priorBit;
  } else if (payload.kind === "soph_sticky_step") {
    const av = m.action_values || {};
    const dayBit = m.day != null ? `Day ${m.day} · ` : "";
    const learnBit = m.learn_stickiness ? "Learning: On" : "Learning: Off";
    const perc =
      m.perceived_s != null ? Number(m.perceived_s).toFixed(3) : "—";
    const priorMean =
      m.prior_mean != null ? Number(m.prior_mean).toFixed(3) : "—";
    const vsPriorBit = m.vs_prior ? ` (${m.vs_prior})` : "";
    let lastBit = "";
    if (m.last_realized != null) {
      const stuckBit =
        m.last_stuck == null ? "" : m.last_stuck ? " (stick)" : " (switch)";
      lastBit = ` · Last action: ${m.last_realized}${stuckBit}`;
    }
    const ant = m.anticipated || {};
    const steps = ant.steps || [];
    const antParts = [];
    if (steps.length >= 1) {
      const s1 = steps[0];
      antParts.push(
        `Anticipated tomorrow: <span class="choice">${s1.preference} (${s1.transition})</span>` +
          ` · Anticipated stickiness tomorrow = ${Number(s1.anticipated_stickiness_before).toFixed(3)}`
      );
    }
    if (steps.length >= 2) {
      const s2 = steps[1];
      antParts.push(
        `Anticipated in 2 days: <span class="choice">${s2.preference} (${s2.transition})</span>` +
          ` · Anticipated stickiness in 2 days = ${Number(s2.anticipated_stickiness_before).toFixed(3)}`
      );
    }
    if (ant.s_tail != null) {
      antParts.push(
        `Anticipated tail stickiness = ${Number(ant.s_tail).toFixed(3)}`
      );
    }
    const doneBit = m.finished ? " · Finished" : "";
    const modLabel = m.label || `Sophisticated ${m.depth ?? 1}`;
    el.innerHTML =
      `${modLabel} · ` +
      dayBit +
      `${learnBit} · Perceived stickiness = ${perc} · Prior mean = ${priorMean} · ` +
      `alpha = ${Number(m.alpha).toFixed(1)}, beta = ${Number(m.beta).toFixed(1)} · ` +
      `<span class="choice">Today's preference: ${m.choice}${vsPriorBit}</span>` +
      ` · Dessert value = ${Number(av.dessert).toFixed(4)} · Resist value = ${Number(av.resist).toFixed(4)}` +
      lastBit +
      doneBit +
      (antParts.length ? "<br>" + antParts.join(" · ") : "");
  } else if (payload.kind === "sticky_step") {
    const av = m.action_values || {};
    const dayBit = m.day != null ? `Day ${m.day} · ` : "";
    const learnBit = m.learn_stickiness ? "learn On" : "learn Off";
    const sHat =
      m.s_hat != null ? Number(m.s_hat).toFixed(3) : "—";
    const perc =
      m.perceived_s != null ? Number(m.perceived_s).toFixed(3) : "—";
    const priorMean =
      m.prior_mean != null ? Number(m.prior_mean).toFixed(3) : "—";
    let intentStickBit = "";
    if (m.intent_stick == null) {
      intentStickBit =
        ' · intent <span style="font-weight:600;">free</span>';
    } else if (m.intent_stick) {
      intentStickBit =
        ' · intent <span style="color:#2e7d32;font-weight:600;">stick</span>';
    } else {
      intentStickBit =
        ' · intent <span style="color:#c62828;font-weight:600;">switch</span>';
    }
    let rollBit = "";
    if (m.last_realized != null) {
      const stuckLabel =
        m.last_stuck == null ? "free" : m.last_stuck ? "stick" : "switch";
      rollBit = ` · last choice=${m.last_realized} (${stuckLabel})`;
    }
    const doneBit = m.finished ? " · finished" : "";
    el.innerHTML =
      dayBit +
      `${learnBit} · foresight s=${perc} · ŝ=${sHat} · prior mean=${priorMean} · ` +
      `α=${Number(m.alpha).toFixed(1)} β=${Number(m.beta).toFixed(1)} · ` +
      `<span class="choice">would choose ${m.choice}</span>` +
      intentStickBit +
      ` · dessert = ${Number(av.dessert).toFixed(4)} · resist = ${Number(av.resist).toFixed(4)}` +
      rollBit +
      doneBit;
  } else if (m.action_values) {
    const av = m.action_values;
    const dayBit = m.day != null ? `Day ${m.day} · ` : "";
    const stickyBit =
      m.perceived_s != null
        ? `Perceived Stickiness (s) = ${Number(m.perceived_s).toFixed(2)} · `
        : "";
    const doneBit = m.finished ? " · finished" : "";
    el.innerHTML =
      dayBit +
      stickyBit +
      `<span class="choice">Agent chooses ${m.choice}</span>` +
      ` · dessert = ${av.dessert.toFixed(4)} · resist = ${av.resist.toFixed(4)}` +
      doneBit;
  } else if (payload.kind === "hyperbolic_curve") {
    const doneBit = m.finished ? " · finished" : "";
    el.innerHTML =
      `elapsed = ${m.elapsed}h · remaining = ${m.remaining}h · ` +
      `<span class="choice">V(day 0) = ${m.perceived.toFixed(4)}</span>` +
      ` · k = ${m.discount_factor}` +
      doneBit;
  } else if (payload.kind === "hyperbolic_ss_ll") {
    const doneBit = m.finished ? " · finished" : "";
    const pref =
      m.preference === "indifferent"
        ? "indifferent"
        : m.preference === "none"
          ? "both delivered"
          : "prefers " + m.preference;
    const vss =
      m.v_ss == null ? "delivered" : Number(m.v_ss).toFixed(4);
    const vll =
      m.v_ll == null ? "delivered" : Number(m.v_ll).toFixed(4);
    el.innerHTML =
      `elapsed = ${m.elapsed}h · SS rem = ${m.remaining_ss}h · LL rem = ${m.remaining_ll}h · ` +
      `<span class="choice">${pref}</span>` +
      ` · V_SS = ${vss} · V_LL = ${vll}` +
      ` k=${m.discount_factor}` +
      doneBit;
  } else if (m.perceived != null) {
    el.textContent = `perceived at t=0 = ${m.perceived.toFixed(4)}`;
  } else {
    el.textContent = "";
  }
  if (m.finished != null) {
    finished = !!m.finished;
    btnStep.disabled = finished;
  }
  if (payload.kind === "hyperbolic_ss_ll") {
    btnStepBack.disabled = !(m.elapsed > 0);
  }
}

const UI_SCALE =
  Number.parseFloat(
    getComputedStyle(document.documentElement).getPropertyValue("--ui-scale")
  ) || 0.72;

function onStickyGraphClick(ev) {
  if (demo !== "sticky") return;
  const pt = ev.points && ev.points[0];
  if (!pt || pt.x == null || !Number.isFinite(Number(pt.x))) return;
  const data = pt.fullData || pt.data || {};
  const meta = data.meta;
  const cd = pt.customdata;
  const isCurrent =
    cd === "current" ||
    (Array.isArray(cd) && cd[0] === "current") ||
    (meta && (meta.is_current === true || meta.is_current === 1)) ||
    String(data.name || "").includes("(current)") ||
    String((data.line && data.line.color) || "").toLowerCase() === "#000000";
  if (!isCurrent) return;
  setStickiness(pt.x);
  refreshStickySailsOnly();
}

function ensureStickyClickHandler() {
  const chart = document.getElementById("chartGraph");
  if (!chart) return;
  // Re-bind after every plot: newPlot can drop listeners.
  if (stickyClickBound) {
    if (typeof chart.removeListener === "function") {
      try {
        chart.removeListener("plotly_click", onStickyGraphClick);
      } catch (_err) {
        /* ignore */
      }
    }
    chart.removeEventListener("plotly_click", onStickyGraphClick);
  }
  if (typeof chart.on === "function") {
    chart.on("plotly_click", onStickyGraphClick);
  }
  chart.addEventListener("plotly_click", onStickyGraphClick);
  stickyClickBound = true;
}

const plotReady = { chart: false, chartGraph: false, chartSails: false };

function drawInto(divId, payload) {
  if (typeof Plotly === "undefined") {
    throw new Error("Plotly failed to load (CDN blocked?). Refresh or check network.");
  }
  let demoKey = demo;
  if (demo === "sticky") {
    demoKey =
      divId === "chartSails"
        ? "sticky-sails|" + stickinessEl.value
        : "sticky-graph|" + delayMaxEl.value + "|" + delayStepEl.value;
  } else if (demo === "scan") {
    demoKey = "scan|" + JSON.stringify(currentScanOpts());
  }
  const uirevision =
    divId + "|" + JSON.stringify(currentConfig()) + "|" + demoKey;
  const layout = baseLayout(payload, uirevision);
  const opts = plotOpts();
  const done = !plotReady[divId]
    ? Plotly.newPlot(divId, payload.traces, layout, opts)
    : Plotly.react(divId, payload.traces, layout, opts);
  plotReady[divId] = true;
  return done;
}

function draw(payload) {
  try {
    drawInto("chart", payload);
    fillMeta(metaEl, payload);
  } catch (err) {
    metaEl.textContent = String(err.message || err);
  }
}

function drawStickyPair(graphPayload, sailsPayload) {
  try {
    Promise.all([
      drawInto("chartGraph", graphPayload),
      drawInto("chartSails", sailsPayload),
    ])
      .then(() => {
        ensureStickyClickHandler();
        fillMeta(metaGraphEl, graphPayload);
        fillMeta(metaSailsEl, sailsPayload);
      })
      .catch((err) => {
        metaGraphEl.textContent = String(err.message || err);
      });
  } catch (err) {
    metaGraphEl.textContent = String(err.message || err);
  }
}

async function fetchJson(url) {
  const res = await apiFetch(url);
  if (!res.ok) throw new Error("HTTP " + res.status);
  return res.json();
}

async function refreshStickySailsOnly() {
  try {
    const s = parseStickinessDraft(stickinessEl.value);
    if (s == null) return;
    const sails = await fetchJson(
      "/api/demo/visualise_sticky_sails?stickiness=" + encodeURIComponent(s)
    );
    drawInto("chartSails", sails);
    fillMeta(metaSailsEl, sails);
  } catch (err) {
    metaSailsEl.textContent = "Failed to load sails: " + err;
  }
}

function syncScanStrengthLabel() {
  let lo = parseInt(scanStrengthMinEl.value, 10);
  let hi = parseInt(scanStrengthMaxEl.value, 10);
  if (!Number.isFinite(lo)) lo = DEFAULT_SCAN.strength_min;
  if (!Number.isFinite(hi)) hi = DEFAULT_SCAN.strength_max;
  if (lo > hi) {
    const t = lo;
    lo = hi;
    hi = t;
    scanStrengthMinEl.value = String(lo);
    scanStrengthMaxEl.value = String(hi);
  }
  scanStrengthValEl.textContent = `${lo}–${hi}`;
}

function syncScanStrengthSliderBounds(payload) {
  const span = (payload.meta && payload.meta.n_span) || null;
  if (!span || span.length < 2) return;
  const lo = Math.max(2, Number(span[0]) || 2);
  const hi = Math.max(lo, Number(span[1]) || lo);
  scanStrengthMinEl.min = String(lo);
  scanStrengthMaxEl.min = String(lo);
  scanStrengthMinEl.max = String(hi);
  scanStrengthMaxEl.max = String(hi);
  let curLo = parseInt(scanStrengthMinEl.value, 10);
  let curHi = parseInt(scanStrengthMaxEl.value, 10);
  if (!Number.isFinite(curLo) || curLo < lo) curLo = lo;
  if (!Number.isFinite(curHi) || curHi > hi) curHi = hi;
  if (curLo > curHi) {
    curLo = lo;
    curHi = hi;
  }
  scanStrengthMinEl.value = String(curLo);
  scanStrengthMaxEl.value = String(curHi);
  syncScanStrengthLabel();
}

function currentScanOpts() {
  syncScanStrengthLabel();
  return {
    agent_type: scanAgentTypeEl.value || "sticky_step",
    n_steps: parseInt(scanNStepsEl.value, 10),
    s_min: parseFloat(scanSMinEl.value),
    s_max: parseFloat(scanSMaxEl.value),
    s_step: parseFloat(scanSStepEl.value),
    strength_min: parseInt(scanStrengthMinEl.value, 10),
    strength_max: parseInt(scanStrengthMaxEl.value, 10),
    soph_depth: parseSophDepth(
      scanSophDepthEl ? scanSophDepthEl.value : DEFAULT_SCAN.soph_depth
    ),
  };
}

async function runScan({ viewOnly = false, selectedS = undefined } = {}) {
  metaEl.textContent = viewOnly
    ? selectedS != null
      ? "Loading prior…"
      : "Updating view filter…"
    : "Scanning…";
  const body = currentScanOpts();
  if (viewOnly) body.view_only = true;
  if (selectedS !== undefined) body.selected_s = selectedS;
  const res = await apiFetch("/api/scan", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const payload = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(payload.error || ("HTTP " + res.status));
  }
  if (!viewOnly) syncScanStrengthSliderBounds(payload);
  if (payload.summary) {
    lastScanSummary = payload.summary;
    scanSummaryBody.textContent = payload.summary.text || "";
  }
  lastScanRows = (payload.meta && payload.meta.rows) || [];
  draw(payload);
  ensureScanClickHandler();
  return payload;
}

function ensureScanClickHandler() {
  if (scanClickBound) return;
  const chart = document.getElementById("chart");
  chart.on("plotly_click", (ev) => {
    if (demo !== "scan") return;
    const pt = ev.points && ev.points[0];
    if (!pt) return;
    let rowIndex = null;
    const cd = pt.customdata;
    if (Array.isArray(cd) && cd.length >= 5 && Number.isFinite(Number(cd[4]))) {
      rowIndex = Number(cd[4]);
    } else if (Array.isArray(pt.pointIndex)) {
      rowIndex = pt.pointIndex[0];
    } else if (Number.isFinite(Number(pt.y))) {
      rowIndex = Math.round(Number(pt.y));
    }
    if (rowIndex == null || !lastScanRows[rowIndex]) return;
    const row = lastScanRows[rowIndex];
    runScan({ viewOnly: true, selectedS: row.s }).catch((err) => {
      metaEl.textContent = "Prior panel failed: " + err;
    });
  });
  scanClickBound = true;
}

function scheduleScan() {
  if (demo !== "scan") return;
  clearTimeout(scanTimer);
  scanTimer = setTimeout(() => {
    runScan().catch((err) => {
      metaEl.textContent = "Scan failed: " + err;
    });
  }, 80);
}

function scheduleScanViewFilter() {
  if (demo !== "scan") return;
  syncScanStrengthLabel();
  clearTimeout(scanTimer);
  scanTimer = setTimeout(() => {
    runScan({ viewOnly: true }).catch((err) => {
      metaEl.textContent = "Scan filter failed: " + err;
    });
  }, 40);
}

async function refresh() {
  try {
    if (demo === "multi_sticky") {
      loadMultiStickyFrame();
      return;
    }
    if (demo === "scan") {
      await runScan();
      return;
    }
    if (demo === "sticky") {
      const draft = parseStickinessDraft(stickinessEl.value);
      const s = draft != null ? draft : clampStickiness(stickinessEl.value);
      const [graph, sails] = await Promise.all([
        fetchJson(
          `/api/sticky?delay_max=${delayMaxEl.value}` +
            `&delay_step=${delayStepEl.value}`
        ),
        fetchJson(
          "/api/demo/visualise_sticky_sails?stickiness=" + encodeURIComponent(s)
        ),
      ]);
      drawStickyPair(graph, sails);
      return;
    }
    let url;
    if (STEPPABLE_DEMOS.has(demo)) {
      url = "/api/steppable/frame?demo=" + encodeURIComponent(demo);
    } else {
      url = "/api/demo/" + demo;
    }
    draw(await fetchJson(url));
  } catch (err) {
    const el = demo === "sticky" ? metaGraphEl : metaEl;
    el.textContent = "Failed to load: " + err;
  }
}

async function applyConfigAndRefresh() {
  try {
    await pushConfig();
    if (isStickyStepDemo(demo)) {
      // Keep sticky step session in sync with reward/agent params.
      const res = await apiFetch("/api/steppable/reset", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ demo }),
      });
      if (!res.ok) throw new Error("HTTP " + res.status);
      draw(await res.json());
    } else if (demo === "hyperbolic_ss_ll") {
      const res = await apiFetch("/api/steppable/reset", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ demo: "hyperbolic_ss_ll" }),
      });
      if (!res.ok) throw new Error("HTTP " + res.status);
      draw(await res.json());
    } else {
      await refresh();
    }
  } catch (err) {
    if (!err.configError) {
      metaEl.textContent = "Config failed: " + err;
    } else {
      metaEl.textContent = "";
    }
  }
}

function scheduleConfig() {
  clearTimeout(configTimer);
  configTimer = setTimeout(applyConfigAndRefresh, 40);
}

[ssValueEl, ssDelayEl, llValueEl, llDelayEl, lengthEl, horizonEl, discountFactorEl, maxStepsEl].forEach((el) => {
  el.addEventListener("input", scheduleConfig);
});

scanAgentTypeEl.addEventListener("change", () => {
  syncScanSophDepthVisibility();
  if (demo !== "scan") return;
  runScan().catch((err) => {
    metaEl.textContent = "Scan failed: " + err;
  });
});
if (scanSophDepthEl) {
  scanSophDepthEl.addEventListener("change", () => {
    scanSophDepthEl.value = String(parseSophDepth(scanSophDepthEl.value));
    if (demo !== "scan") return;
    runScan().catch((err) => {
      metaEl.textContent = "Scan failed: " + err;
    });
  });
}
syncScanSophDepthVisibility();

[scanNStepsEl, scanSMinEl, scanSMaxEl, scanSStepEl].forEach((el) => {
  el.addEventListener("change", scheduleScan);
  el.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter") {
      ev.preventDefault();
      scheduleScan();
    }
  });
});
scanStrengthMinEl.addEventListener("input", scheduleScanViewFilter);
scanStrengthMaxEl.addEventListener("input", scheduleScanViewFilter);
btnScanRun.addEventListener("click", () => {
  runScan().catch((err) => {
    metaEl.textContent = "Scan failed: " + err;
  });
});
syncScanStrengthLabel();
btnScanSummary.addEventListener("click", () => {
  if (lastScanSummary && lastScanSummary.text) {
    scanSummaryBody.textContent = lastScanSummary.text;
  } else {
    scanSummaryBody.textContent = "Run a scan first.";
  }
  if (typeof scanSummaryDialog.showModal === "function") {
    scanSummaryDialog.showModal();
  } else {
    scanSummaryDialog.setAttribute("open", "");
  }
});
btnScanSummaryClose.addEventListener("click", () => {
  if (typeof scanSummaryDialog.close === "function") {
    scanSummaryDialog.close();
  } else {
    scanSummaryDialog.removeAttribute("open");
  }
});

function syncStickyLabels() {
  document.getElementById("delayMaxVal").textContent = delayMaxEl.value + "h";
  document.getElementById("delayStepVal").textContent = delayStepEl.value + "h";
}
delayMaxEl.addEventListener("input", () => {
  syncStickyLabels();
  if (demo === "sticky") {
    clearTimeout(configTimer);
    configTimer = setTimeout(refresh, 40);
  }
});
delayStepEl.addEventListener("input", () => {
  syncStickyLabels();
  if (demo === "sticky") {
    clearTimeout(configTimer);
    configTimer = setTimeout(refresh, 40);
  }
});
stickinessEl.addEventListener("input", () => {
  const draft = parseStickinessDraft(stickinessEl.value);
  if (draft != null) {
    if (sailsStickinessEl) sailsStickinessEl.value = String(draft);
    syncSailsStickinessLabel(draft);
  }
  if (demo === "sticky") {
    clearTimeout(configTimer);
    configTimer = setTimeout(refreshStickySailsOnly, 40);
  }
});
stickinessEl.addEventListener("change", () => {
  // Normalize only on commit (blur/Enter), not while typing decimals.
  setStickiness(stickinessEl.value);
  if (demo === "sticky") refreshStickySailsOnly();
});
if (sailsStickinessEl) {
  sailsStickinessEl.addEventListener("input", () => {
    setStickiness(sailsStickinessEl.value);
    if (demo === "sticky") {
      clearTimeout(configTimer);
      configTimer = setTimeout(refreshStickySailsOnly, 40);
    }
  });
}
setStickiness(stickinessEl.value);
syncStickyLabels();
applyConfigObjectToForm(configBags.hyperbolic);
syncChrome();
syncViewPanes();

btnReset.addEventListener("click", async () => {
  try {
    await pushConfig();
    const res = await apiFetch("/api/steppable/reset", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ demo }),
    });
    if (!res.ok) throw new Error("HTTP " + res.status);
    draw(await res.json());
    finished = false;
    btnStep.disabled = false;
  } catch (err) {
    if (!err.configError) metaEl.textContent = "Reset failed: " + err;
  }
});

btnResetDefaults.addEventListener("click", async () => {
  clearTimeout(configTimer);
  clearTimeout(stickyOptsTimer);
  applyDefaultsToForm();
  if (demo !== "hyperbolic_ss_ll") {
    setStickiness(DEFAULT_STICKINESS);
  }
  try {
    await pushConfig();
    if (isStickyStepDemo(demo)) {
      await pushStickyOptions();
    } else if (demo === "scan") {
      scanAgentTypeEl.value = String(DEFAULT_SCAN.agent_type || "sticky_step");
      if (scanSophDepthEl) scanSophDepthEl.value = String(DEFAULT_SCAN.soph_depth ?? 6);
      syncScanSophDepthVisibility();
      scanNStepsEl.value = String(DEFAULT_SCAN.n_steps);
      scanSMinEl.value = String(DEFAULT_SCAN.s_min);
      scanSMaxEl.value = String(DEFAULT_SCAN.s_max);
      scanSStepEl.value = String(DEFAULT_SCAN.s_step);
      scanStrengthMinEl.min = "2";
      scanStrengthMaxEl.min = "2";
      scanStrengthMinEl.max = "500";
      scanStrengthMaxEl.max = "500";
      scanStrengthMinEl.value = String(DEFAULT_SCAN.strength_min);
      scanStrengthMaxEl.value = String(DEFAULT_SCAN.strength_max);
      syncScanStrengthLabel();
      await runScan();
    } else if (STEPPABLE_DEMOS.has(demo)) {
      const res = await apiFetch("/api/steppable/reset", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ demo }),
      });
      if (!res.ok) throw new Error("HTTP " + res.status);
      draw(await res.json());
    } else {
      await refresh();
    }
  } catch (err) {
    if (!err.configError) metaEl.textContent = "Reset defaults failed: " + err;
  }
});

btnStep.addEventListener("click", async () => {
  try {
    const res = await apiFetch("/api/steppable/step", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ demo }),
    });
    if (!res.ok) throw new Error("HTTP " + res.status);
    draw(await res.json());
  } catch (err) {
    metaEl.textContent = "Step failed: " + err;
  }
});

btnStepBack.addEventListener("click", async () => {
  try {
    const res = await apiFetch("/api/steppable/step_back", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ demo }),
    });
    if (!res.ok) throw new Error("HTTP " + res.status);
    draw(await res.json());
  } catch (err) {
    metaEl.textContent = "Step back failed: " + err;
  }
});

// === Multi-Sticky module controller ===
let msInitialized = false;
let msVision = "long";
let msLearn = true;
let msFinished = false;
let msConfigTimer = null;

const msDiscountEl = document.getElementById("msDiscountFactor");
const msHorizonEl = document.getElementById("msHorizon");
const msMaxStepsEl = document.getElementById("msMaxSteps");
const msVisionShortBtn = document.getElementById("msVisionShort");
const msVisionLongBtn = document.getElementById("msVisionLong");
const msLearnOffBtn = document.getElementById("msLearnOff");
const msLearnOnBtn = document.getElementById("msLearnOn");
const msPriorAlphaEl = document.getElementById("msPriorAlpha");
const msPriorBetaEl = document.getElementById("msPriorBeta");
const msPriorMeanEl = document.getElementById("msPriorMean");
const msDecisionsBody = document.getElementById("msDecisionsBody");
const msConfigErrorEl = document.getElementById("msConfigError");
const btnMsAddDecision = document.getElementById("btnMsAddDecision");
const btnMsResetDefaults = document.getElementById("btnMsResetDefaults");
const btnMsReset = document.getElementById("btnMsReset");
const btnMsStepBack = document.getElementById("btnMsStepBack");
const btnMsStep = document.getElementById("btnMsStep");

function showMsError(msg) {
  if (msg) {
    msConfigErrorEl.textContent = msg;
    msConfigErrorEl.classList.add("show");
  } else {
    msConfigErrorEl.textContent = "";
    msConfigErrorEl.classList.remove("show");
  }
}

function updateMsPriorMeanLabel() {
  const a = parseFloat(msPriorAlphaEl.value);
  const b = parseFloat(msPriorBetaEl.value);
  if (Number.isFinite(a) && Number.isFinite(b) && a > 0 && b > 0) {
    msPriorMeanEl.textContent = `prior ŝ=${(a / (a + b)).toFixed(3)}`;
  } else {
    msPriorMeanEl.textContent = "prior ŝ=—";
  }
}

function renderMsDecisionsTable(decisions) {
  msDecisionsBody.innerHTML = "";
  decisions.forEach((d) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td><input type="text" class="ms-d-id" value="${String(d.id).replace(/"/g, "&quot;")}"/></td>
      <td><input type="number" class="ms-d-ss" value="${d.ss_value}" min="0" step="0.5"/></td>
      <td><input type="number" class="ms-d-ll" value="${d.ll_value}" min="0" step="0.5"/></td>
      <td><input type="number" class="ms-d-delay" value="${d.ll_delay}" min="0" step="1"/></td>
      <td><button type="button" class="ms-btn-remove" ${decisions.length <= 1 ? "disabled" : ""}>Remove</button></td>
    `;
    tr.querySelectorAll("input").forEach((inp) => {
      inp.addEventListener("input", scheduleMsConfig);
    });
    tr.querySelector(".ms-btn-remove").addEventListener("click", () => {
      tr.remove();
      scheduleMsConfig();
    });
    msDecisionsBody.appendChild(tr);
  });
}

function applyMsConfigToForm(cfg) {
  msDiscountEl.value = cfg.discount_factor;
  msHorizonEl.value = cfg.horizon == null ? "" : cfg.horizon;
  msMaxStepsEl.value = cfg.max_steps == null ? "" : cfg.max_steps;
  msVision = cfg.vision || "long";
  msVisionShortBtn.classList.toggle("active", msVision === "short");
  msVisionLongBtn.classList.toggle("active", msVision === "long");
  msLearn = !!cfg.learn_stickiness;
  msLearnOffBtn.classList.toggle("active", !msLearn);
  msLearnOnBtn.classList.toggle("active", msLearn);
  msPriorAlphaEl.value = cfg.prior_alpha;
  msPriorBetaEl.value = cfg.prior_beta;
  updateMsPriorMeanLabel();
  renderMsDecisionsTable(cfg.decisions || []);
}

function readMsConfigFromForm() {
  const rows = Array.from(msDecisionsBody.querySelectorAll("tr"));
  const decisions = rows.map((tr) => ({
    id: tr.querySelector(".ms-d-id").value.trim(),
    ss_value: parseFloat(tr.querySelector(".ms-d-ss").value),
    ll_value: parseFloat(tr.querySelector(".ms-d-ll").value),
    ll_delay: parseInt(tr.querySelector(".ms-d-delay").value, 10),
  }));
  return {
    discount_factor: parseFloat(msDiscountEl.value),
    horizon: msHorizonEl.value.trim() === "" ? null : parseInt(msHorizonEl.value, 10),
    max_steps: msMaxStepsEl.value.trim() === "" ? null : parseInt(msMaxStepsEl.value, 10),
    vision: msVision,
    learn_stickiness: msLearn,
    prior_alpha: parseFloat(msPriorAlphaEl.value),
    prior_beta: parseFloat(msPriorBetaEl.value),
    decisions,
  };
}

function drawMultiSticky(payload) {
  msFinished = !!payload.finished;
  btnMsStep.disabled = msFinished;
  btnMsStepBack.disabled = (payload.day || 0) <= 0;
  metaEl.textContent = payload.meta || "";
  Plotly.react(
    "chart",
    payload.traces,
    payload.layout,
    { responsive: true, displaylogo: false }
  );
}

function loadMultiStickyFrame() {
  const payload = multiStickyFrame();
  if (!msInitialized && payload.config) {
    applyMsConfigToForm(payload.config);
    msInitialized = true;
  }
  drawMultiSticky(payload);
}

function pushMsConfig() {
  updateMsPriorMeanLabel();
  const payload = setMultiStickyConfig(readMsConfigFromForm());
  if (payload.error) {
    showMsError(payload.error);
    return;
  }
  showMsError("");
  drawMultiSticky(payload);
}

function scheduleMsConfig() {
  clearTimeout(msConfigTimer);
  msConfigTimer = setTimeout(pushMsConfig, 60);
}

[msDiscountEl, msHorizonEl, msMaxStepsEl, msPriorAlphaEl, msPriorBetaEl].forEach((el) => {
  el.addEventListener("input", scheduleMsConfig);
});

msVisionShortBtn.addEventListener("click", () => {
  msVision = "short";
  msVisionShortBtn.classList.add("active");
  msVisionLongBtn.classList.remove("active");
  pushMsConfig();
});
msVisionLongBtn.addEventListener("click", () => {
  msVision = "long";
  msVisionLongBtn.classList.add("active");
  msVisionShortBtn.classList.remove("active");
  pushMsConfig();
});
msLearnOffBtn.addEventListener("click", () => {
  msLearn = false;
  msLearnOffBtn.classList.add("active");
  msLearnOnBtn.classList.remove("active");
  pushMsConfig();
});
msLearnOnBtn.addEventListener("click", () => {
  msLearn = true;
  msLearnOnBtn.classList.add("active");
  msLearnOffBtn.classList.remove("active");
  pushMsConfig();
});

btnMsAddDecision.addEventListener("click", () => {
  const cur = readMsConfigFromForm();
  const nextNum = cur.decisions.length + 1;
  cur.decisions.push({
    id: `Choice ${nextNum}`,
    ss_value: 2,
    ll_value: 20,
    ll_delay: 12,
  });
  renderMsDecisionsTable(cur.decisions);
  pushMsConfig();
});

const msPresetSelect = document.getElementById("msPresetSelect");

msPresetSelect.addEventListener("change", () => {
  const payload = applyMultiStickyPreset(msPresetSelect.value);
  if (payload.error) {
    showMsError(payload.error);
    return;
  }
  showMsError("");
  if (payload.config) applyMsConfigToForm(payload.config);
  drawMultiSticky(payload);
});

btnMsResetDefaults.addEventListener("click", () => {
  const payload = resetMultiStickyDefaults();
  msPresetSelect.value = "easy_good_habits";
  showMsError("");
  if (payload.config) applyMsConfigToForm(payload.config);
  drawMultiSticky(payload);
});

btnMsReset.addEventListener("click", () => {
  drawMultiSticky(resetMultiStickySession());
});

btnMsStepBack.addEventListener("click", () => {
  drawMultiSticky(stepBackMultiStickySession());
});

btnMsStep.addEventListener("click", () => {
  if (msFinished) return;
  drawMultiSticky(stepMultiStickySession());
});

(async function boot() {
  try {
    await pushConfig();
    const res = await apiFetch("/api/steppable/reset", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ demo: "hyperbolic_ss_ll" }),
    });
    if (!res.ok) throw new Error("HTTP " + res.status);
    draw(await res.json());
  } catch (err) {
    if (!err.configError) metaEl.textContent = "Failed to load: " + err;
  }
})();
