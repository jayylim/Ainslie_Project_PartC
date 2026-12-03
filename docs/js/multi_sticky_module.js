/**
 * Separate client-side module for Multiple Sticky Decisions.
 * Owns its own default config, session state, validation, and Plotly figure builder.
 */

import { StickyHypAgent } from "./sticky_agent.js";
import { MultiStickyTimelineEnvironment } from "./multi_sticky_timeline.js";

const COLORS = {
  cheat: "#c44e52",
  resist: "#4c72b0",
  belief: "#2ca02c",
  mean: "#ff7f0e",
};

const BASE_MULTI_STICKY_PARAMS = {
  discount_factor: 0.6,
  vision: "long",
  horizon: 10,
  max_steps: null,
  decision_interval: 24,
  learn_stickiness: true,
  prior_alpha: 1.0,
  prior_beta: 1.0,
};

export const MULTI_STICKY_PRESETS = {
  easy_good_habits: {
    label: "Preset 1: Easy good habits",
    config: {
      ...BASE_MULTI_STICKY_PARAMS,
      decisions: [
        { id: "Dessert", ss_value: 3.0, ll_value: 20.0, ll_delay: 12 },
        { id: "Snack", ss_value: 2.0, ll_value: 18.0, ll_delay: 6 },
        { id: "SleepLate", ss_value: 2.0, ll_value: 30.0, ll_delay: 18 },
      ],
    },
  },
  evidential_bad_habits: {
    label: "Preset 2: Evidential bad habits",
    config: {
      ...BASE_MULTI_STICKY_PARAMS,
      decisions: [
        { id: "Smoking", ss_value: 5.0, ll_value: 35.0, ll_delay: 14 },
        { id: "Dessert", ss_value: 3.0, ll_value: 20.0, ll_delay: 12 },
        { id: "ScrollPhone", ss_value: 4.0, ll_value: 30.0, ll_delay: 12 },
      ],
    },
  },
};

export const DEFAULT_MULTI_STICKY_CONFIG = MULTI_STICKY_PRESETS.easy_good_habits.config;

let _config = structuredClone(DEFAULT_MULTI_STICKY_CONFIG);
const _session = {
  environment: null,
  agent: null,
  state: null,
  day: 0,
  finished: false,
  history: {},
  s_history: [],
};

function parseOptionalInt(value) {
  if (value == null || value === "") return null;
  const n = Number(value);
  if (!Number.isFinite(n)) return NaN;
  return Math.trunc(n);
}

export function validateMultiStickyConfig(cfg) {
  const k = Number(cfg.discount_factor);
  if (!Number.isFinite(k) || k < 0) {
    return "Discount factor (k) must be a number ≥ 0.";
  }
  if (cfg.vision !== "short" && cfg.vision !== "long") {
    return "Vision must be 'short' or 'long'.";
  }
  const horizon = parseOptionalInt(cfg.horizon);
  if (Number.isNaN(horizon)) return "Agent horizon must be an integer or blank.";
  if (cfg.vision === "long" && (horizon == null || horizon < 1)) {
    return "Long vision requires Agent horizon ≥ 1.";
  }
  if (horizon != null && horizon < 1) {
    return "Agent horizon must be ≥ 1.";
  }
  const maxSteps = parseOptionalInt(cfg.max_steps);
  if (Number.isNaN(maxSteps)) return "Max steps must be an integer or blank.";
  if (maxSteps != null && maxSteps < 1) {
    return "Max steps must be ≥ 1 (or blank for none).";
  }
  const alpha = Number(cfg.prior_alpha);
  const beta = Number(cfg.prior_beta);
  if (!Number.isFinite(alpha) || !Number.isFinite(beta) || alpha <= 0 || beta <= 0) {
    return "Prior α and β must be positive numbers.";
  }
  if (!Array.isArray(cfg.decisions) || cfg.decisions.length === 0) {
    return "At least one decision is required.";
  }
  const seen = new Set();
  for (let i = 0; i < cfg.decisions.length; i++) {
    const d = cfg.decisions[i];
    const did = String(d.id ?? "").trim();
    if (!did) return `Decision #${i + 1} must have a non-empty name.`;
    if (seen.has(did)) return `Duplicate decision name: "${did}".`;
    seen.add(did);
    const ss_v = Number(d.ss_value);
    const ll_v = Number(d.ll_value);
    const ll_d = Number(d.ll_delay);
    if (!Number.isFinite(ss_v) || !Number.isFinite(ll_v) || !Number.isFinite(ll_d)) {
      return `Decision "${did}" has invalid numeric values.`;
    }
    if (ss_v < 0 || ll_v < 0 || ll_d < 0) {
      return `Decision "${did}" values and delay must be ≥ 0.`;
    }
  }
  return null;
}

function normalizeConfig(raw) {
  return {
    discount_factor: Number(raw.discount_factor),
    vision: raw.vision,
    horizon: parseOptionalInt(raw.horizon),
    max_steps: parseOptionalInt(raw.max_steps),
    decision_interval: Math.trunc(Number(raw.decision_interval ?? 24)),
    learn_stickiness: Boolean(raw.learn_stickiness),
    prior_alpha: Number(raw.prior_alpha),
    prior_beta: Number(raw.prior_beta),
    decisions: raw.decisions.map((d) => ({
      id: String(d.id).trim(),
      ss_value: Number(d.ss_value),
      ll_value: Number(d.ll_value),
      ll_delay: Math.trunc(Number(d.ll_delay)),
    })),
  };
}

function buildEnvAndAgent(cfg) {
  const decisionsMap = {};
  for (const d of cfg.decisions) {
    decisionsMap[d.id] = {
      SS: { value: d.ss_value, delay: 0 },
      LL: { value: d.ll_value, delay: d.ll_delay },
    };
  }
  const env = new MultiStickyTimelineEnvironment({
    decisions: decisionsMap,
    length: null,
    start: 0,
    decision_interval: cfg.decision_interval,
    prior_alpha: cfg.prior_alpha,
    prior_beta: cfg.prior_beta,
  });
  const priorMean = cfg.prior_alpha / (cfg.prior_alpha + cfg.prior_beta);
  const agent = new StickyHypAgent({
    discount_factor: cfg.discount_factor,
    vision: cfg.vision,
    horizon: cfg.horizon,
    perceived_s: priorMean,
    learn_stickiness: cfg.learn_stickiness,
  });
  return [env, agent];
}

function resetSession() {
  const [env, agent] = buildEnvAndAgent(_config);
  const state = env.reset();
  _session.environment = env;
  _session.agent = agent;
  _session.state = state;
  _session.day = 0;
  _session.finished = false;
  _session.history = {};
  for (const did of env.decision_ids) {
    _session.history[did] = { actions: [], stuck: [] };
  }
  _session.s_history = [env.perceived_s()];
}

function ensureSession() {
  if (_session.environment == null) resetSession();
}

function stepOnce() {
  ensureSession();
  if (_session.finished) return;
  const env = _session.environment;
  const agent = _session.agent;
  const [intents] = agent.choose_all_actions(_session.state, env);
  const [nextState, envFinished, info] = env.step(intents);
  for (const did of env.decision_ids) {
    const dinfo = info.per_decision[did];
    _session.history[did].actions.push(dinfo.realized);
    _session.history[did].stuck.push(dinfo.stuck);
  }
  _session.s_history.push(info.perceived_s);
  _session.state = nextState;
  _session.day += 1;
  _session.finished = Boolean(
    envFinished || (_config.max_steps != null && _session.day >= _config.max_steps)
  );
}

function stuckLabel(env, decisionId, intent) {
  const last = env.last_action[decisionId];
  if (last == null) return "free";
  return intent === last ? "stick" : "switch";
}

export function multiStickyFrame() {
  ensureSession();
  const env = _session.environment;
  const agent = _session.agent;
  const state = _session.state;
  const ids = env.decision_ids;
  const n = ids.length;
  const [intents, values] = agent.choose_all_actions(state, env);
  const perceived_s = agent.perceived_stickiness(env);
  const beta_belief = env.beta_belief;

  const traces = [];
  const annotations = [];
  const shapes = [];

  const leftSpan = 0.72;
  const gap = n > 1 ? 0.03 : 0.0;
  const colW = (leftSpan - gap * (n - 1)) / n;

  const layout = {
    height: 680,
    margin: { l: 120, r: 24, t: 48, b: 48 },
    paper_bgcolor: "#ffffff",
    plot_bgcolor: "#ffffff",
    showlegend: false,
    hovermode: "closest",
  };

  for (let i = 0; i < n; i++) {
    const did = ids[i];
    const axIdx = i + 1;
    const xName = axIdx === 1 ? "x" : `x${axIdx}`;
    const yName = axIdx === 1 ? "y" : `y${axIdx}`;
    const xaxisKey = axIdx === 1 ? "xaxis" : `xaxis${axIdx}`;
    const yaxisKey = axIdx === 1 ? "yaxis" : `yaxis${axIdx}`;

    const x0 = i * (colW + gap);
    const x1 = x0 + colW;
    const ssVal = values[did].cheat;
    const llVal = values[did].resist;
    const intent = intents[did];
    const lbl = stuckLabel(env, did, intent);
    const yMax = Math.max(ssVal, llVal, 1.0);

    traces.push({
      type: "scatter",
      mode: "markers+text",
      x: [0],
      y: [ssVal],
      text: [`  SS ${ssVal.toFixed(2)}`],
      textposition: "middle right",
      textfont: {
        color: COLORS.cheat,
        size: 12,
        weight: intent === "cheat" ? "bold" : "normal",
      },
      marker: { color: COLORS.cheat, size: 12 },
      name: `${did} SS`,
      hovertemplate: `${did} SS (cheat): ${ssVal.toFixed(3)}<extra></extra>`,
      xaxis: xName,
      yaxis: yName,
    });
    traces.push({
      type: "scatter",
      mode: "markers+text",
      x: [0],
      y: [llVal],
      text: [`  LL ${llVal.toFixed(2)}`],
      textposition: "middle right",
      textfont: {
        color: COLORS.resist,
        size: 12,
        weight: intent === "resist" ? "bold" : "normal",
      },
      marker: { color: COLORS.resist, size: 12 },
      name: `${did} LL`,
      hovertemplate: `${did} LL (resist): ${llVal.toFixed(3)}<extra></extra>`,
      xaxis: xName,
      yaxis: yName,
    });

    layout[xaxisKey] = {
      domain: [x0, x1],
      range: [-0.35, 1.1],
      showticklabels: false,
      showgrid: true,
      zeroline: false,
      anchor: yName,
    };
    layout[yaxisKey] = {
      domain: [0.58, 0.94],
      range: [0, yMax * 1.25],
      showgrid: true,
      zeroline: true,
      anchor: xName,
    };
    annotations.push({
      text: `<b>${did}</b> | ${intent} (${lbl})`,
      xref: "paper",
      yref: "paper",
      x: (x0 + x1) / 2,
      y: 0.98,
      xanchor: "center",
      yanchor: "top",
      showarrow: false,
      font: { size: 12, color: "#1a1d23" },
    });
  }

  // Top-right: Beta belief PDF
  const beliefIdx = n + 1;
  const bx = `x${beliefIdx}`;
  const by = `y${beliefIdx}`;
  const [xs, dens] = beta_belief.pdf_grid(201);
  const yTop = dens.length ? Math.max(...dens) : 1.0;

  traces.push({
    type: "scatter",
    mode: "lines",
    x: xs,
    y: dens,
    fill: "tozeroy",
    fillcolor: "rgba(44, 160, 44, 0.18)",
    line: { color: COLORS.belief, width: 2.2 },
    name: "Beta PDF",
    hovertemplate: "s=%{x:.3f}<br>density=%{y:.3f}<extra></extra>",
    xaxis: bx,
    yaxis: by,
  });
  shapes.push({
    type: "line",
    xref: bx,
    yref: by,
    x0: perceived_s,
    x1: perceived_s,
    y0: 0,
    y1: (yTop || 1.0) * 1.15,
    line: { color: COLORS.mean, width: 2 },
  });
  layout[`xaxis${beliefIdx}`] = {
    domain: [0.78, 1.0],
    range: [0.0, 1.0],
    title: { text: "s", font: { size: 11 } },
    anchor: by,
  };
  layout[`yaxis${beliefIdx}`] = {
    domain: [0.58, 0.94],
    range: [0.0, (yTop || 1.0) * 1.15],
    anchor: bx,
  };
  annotations.push({
    text: `<b>Beta</b> α=${beta_belief.alpha.toFixed(1)}, β=${beta_belief.beta.toFixed(1)} · ŝ=${perceived_s.toFixed(3)}`,
    xref: "paper",
    yref: "paper",
    x: 0.89,
    y: 0.98,
    xanchor: "center",
    yanchor: "top",
    showarrow: false,
    font: { size: 12, color: "#1a1d23" },
  });

  // Bottom-left: History grid
  const gridIdx = n + 2;
  const gx = `x${gridIdx}`;
  const gy = `y${gridIdx}`;
  const yticks = [];
  const ylabels = [];
  const ssX = [], ssY = [], llX = [], llY = [];
  const stickX = [], stickY = [], switchX = [], switchY = [];

  for (let i = 0; i < n; i++) {
    const did = ids[i];
    const yAction = 2 * (n - 1 - i) + 0.5;
    const yStick = 2 * (n - 1 - i);
    yticks.push(yAction, yStick);
    ylabels.push(`${did} Choice`, `${did} Stick/Switch`);
    const actions = _session.history[did].actions;
    const stucks = _session.history[did].stuck;
    for (let stepI = 0; stepI < actions.length; stepI++) {
      const x = stepI + 1;
      if (actions[stepI] === "cheat") {
        ssX.push(x);
        ssY.push(yAction);
      } else {
        llX.push(x);
        llY.push(yAction);
      }
      if (stucks[stepI] === 1) {
        stickX.push(x);
        stickY.push(yStick);
      } else if (stucks[stepI] === 0) {
        switchX.push(x);
        switchY.push(yStick);
      }
    }
  }

  traces.push(
    {
      type: "scatter",
      mode: "markers",
      x: ssX,
      y: ssY,
      marker: { color: COLORS.cheat, size: 9 },
      name: "SS (cheat)",
      hovertemplate: "Day %{x}: SS (cheat)<extra></extra>",
      xaxis: gx,
      yaxis: gy,
    },
    {
      type: "scatter",
      mode: "markers",
      x: llX,
      y: llY,
      marker: { color: COLORS.resist, size: 9 },
      name: "LL (resist)",
      hovertemplate: "Day %{x}: LL (resist)<extra></extra>",
      xaxis: gx,
      yaxis: gy,
    },
    {
      type: "scatter",
      mode: "markers",
      x: stickX,
      y: stickY,
      marker: { symbol: "circle-open", color: "#1a1d23", size: 9, line: { width: 1.6 } },
      name: "Stick",
      hovertemplate: "Day %{x}: stick<extra></extra>",
      xaxis: gx,
      yaxis: gy,
    },
    {
      type: "scatter",
      mode: "markers",
      x: switchX,
      y: switchY,
      marker: { symbol: "x", color: "#1a1d23", size: 9 },
      name: "Switch",
      hovertemplate: "Day %{x}: switch<extra></extra>",
      xaxis: gx,
      yaxis: gy,
    }
  );

  const xHorizon = Math.max(_config.max_steps || 20, _session.day + 2, 10);
  layout[`xaxis${gridIdx}`] = {
    domain: [0.0, leftSpan],
    range: [0.5, xHorizon + 0.5],
    title: { text: "Day", font: { size: 11 } },
    showgrid: true,
    anchor: gy,
  };
  layout[`yaxis${gridIdx}`] = {
    domain: [0.06, 0.44],
    range: [-0.5, 2 * n - 0.5],
    tickmode: "array",
    tickvals: yticks,
    ticktext: ylabels,
    showgrid: false,
    anchor: gx,
  };
  annotations.push({
    text: "<b>Record of Decisions & Stick/Switch</b> · SS (red) / LL (blue) · stick ○ / switch ×",
    xref: "paper",
    yref: "paper",
    x: leftSpan / 2,
    y: 0.48,
    xanchor: "center",
    yanchor: "top",
    showarrow: false,
    font: { size: 12, color: "#1a1d23" },
  });

  // Bottom-right: Stickiness over time
  const sIdx = n + 3;
  const sx = `x${sIdx}`;
  const sy = `y${sIdx}`;
  const sXs = _session.s_history.map((_, idx) => idx);
  traces.push({
    type: "scatter",
    mode: "lines+markers",
    x: sXs,
    y: _session.s_history,
    line: { color: COLORS.belief, width: 2 },
    marker: { color: COLORS.belief, size: 5 },
    name: "ŝ over time",
    hovertemplate: "Day %{x}: ŝ=%{y:.3f}<extra></extra>",
    xaxis: sx,
    yaxis: sy,
  });
  layout[`xaxis${sIdx}`] = {
    domain: [0.78, 1.0],
    range: [0, Math.max(_session.s_history.length, 10)],
    title: { text: "Day", font: { size: 11 } },
    showgrid: true,
    anchor: sy,
  };
  layout[`yaxis${sIdx}`] = {
    domain: [0.06, 0.44],
    range: [0.0, 1.05],
    title: { text: "ŝ", font: { size: 11 } },
    showgrid: true,
    anchor: sx,
  };
  annotations.push({
    text: `<b>Stickiness over time</b> · now=${_session.s_history[_session.s_history.length - 1].toFixed(3)}`,
    xref: "paper",
    yref: "paper",
    x: 0.89,
    y: 0.48,
    xanchor: "center",
    yanchor: "top",
    showarrow: false,
    font: { size: 12, color: "#1a1d23" },
  });

  layout.annotations = annotations;
  layout.shapes = shapes;

  const modeStr = agent.learn_stickiness
    ? "learning On"
    : "learning Off (fixed prior mean)";
  const status = _session.finished ? " · finished" : "";
  const meta =
    `Day ${_session.day} · ${n} parallel decisions · ŝ=${perceived_s.toFixed(3)} (${modeStr})` +
    ` · Beta(${beta_belief.alpha.toFixed(1)}, ${beta_belief.beta.toFixed(1)})${status}`;

  return {
    traces,
    layout,
    meta,
    day: _session.day,
    finished: _session.finished,
    config: structuredClone(_config),
  };
}

export function getMultiStickyConfig() {
  return structuredClone(_config);
}

export function setMultiStickyConfig(raw) {
  const err = validateMultiStickyConfig(raw);
  if (err) return { error: err };
  _config = normalizeConfig(raw);
  resetSession();
  return multiStickyFrame();
}

export function resetMultiStickyDefaults() {
  _config = structuredClone(DEFAULT_MULTI_STICKY_CONFIG);
  resetSession();
  return multiStickyFrame();
}

export function applyMultiStickyPreset(presetKey) {
  const preset = MULTI_STICKY_PRESETS[presetKey];
  if (!preset) return { error: `Unknown preset: "${presetKey}".` };
  _config = structuredClone(preset.config);
  resetSession();
  return multiStickyFrame();
}

export function resetMultiStickySession() {
  resetSession();
  return multiStickyFrame();
}

export function stepMultiStickySession() {
  stepOnce();
  return multiStickyFrame();
}

export function stepBackMultiStickySession() {
  ensureSession();
  const targetDay = Math.max(0, _session.day - 1);
  resetSession();
  for (let i = 0; i < targetDay; i++) stepOnce();
  return multiStickyFrame();
}
