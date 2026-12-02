"""
Separate web-app module for Multiple Sticky Decisions (MultiStickyTimelineEnvironment).

Owns its own parameter set, session state, Plotly figure builder, and Flask routes
so it can live in its own tab with an independent parameter panel.
"""

from __future__ import annotations

import copy
from flask import jsonify, request

from agents.agent_configs import sticky_params
from agents.sticky_agent import StickyHypAgent
from environments.multi_sticky_timeline import MultiStickyTimelineEnvironment

COLORS = {
    "cheat": "#c44e52",
    "resist": "#4c72b0",
    "belief": "#2ca02c",
    "mean": "#ff7f0e",
}

DEFAULT_MULTI_STICKY_CONFIG = {
    "discount_factor": float(sticky_params["discount_factor"]),
    "vision": sticky_params["vision"],
    "horizon": sticky_params["horizon"],
    "max_steps": 50,
    "decision_interval": 24,
    "learn_stickiness": bool(sticky_params["learn_stickiness"]),
    "prior_alpha": 1.0,
    "prior_beta": 1.0,
    "decisions": [
        {"id": "Dessert", "ss_value": 3.0, "ll_value": 20.0, "ll_delay": 12},
        {"id": "Chips", "ss_value": 2.0, "ll_value": 18.0, "ll_delay": 6},
        {"id": "Soda", "ss_value": 2.0, "ll_value": 30.0, "ll_delay": 18},
    ],
}

_config = copy.deepcopy(DEFAULT_MULTI_STICKY_CONFIG)
_session = {
    "environment": None,
    "agent": None,
    "state": None,
    "day": 0,
    "finished": False,
    "history": {},
    "s_history": [],
}


def _parse_optional_int(value):
    if value is None or value == "":
        return None
    return int(value)


def validate_multi_sticky_config(cfg):
    try:
        k = float(cfg.get("discount_factor", 0.6))
        if k < 0:
            return "Discount factor (k) must be ≥ 0."
    except (TypeError, ValueError):
        return "Discount factor (k) must be a number."

    vision = cfg.get("vision", "long")
    if vision not in ("short", "long"):
        return "Vision must be 'short' or 'long'."

    try:
        horizon = _parse_optional_int(cfg.get("horizon"))
    except (TypeError, ValueError):
        return "Agent horizon must be an integer or blank."
    if vision == "long" and (horizon is None or horizon < 1):
        return "Long vision requires Agent horizon ≥ 1."
    if horizon is not None and horizon < 1:
        return "Agent horizon must be ≥ 1."

    try:
        max_steps = _parse_optional_int(cfg.get("max_steps"))
    except (TypeError, ValueError):
        return "Max steps must be an integer or blank."
    if max_steps is not None and max_steps < 1:
        return "Max steps must be ≥ 1 (or blank for none)."

    try:
        alpha = float(cfg.get("prior_alpha", 1.0))
        beta = float(cfg.get("prior_beta", 1.0))
        if alpha <= 0 or beta <= 0:
            return "Prior α and β must be positive."
    except (TypeError, ValueError):
        return "Prior α and β must be numbers."

    decisions = cfg.get("decisions")
    if not isinstance(decisions, list) or len(decisions) == 0:
        return "At least one decision is required."

    seen = set()
    for i, d in enumerate(decisions):
        if not isinstance(d, dict):
            return f"Decision #{i + 1} is invalid."
        did = str(d.get("id", "")).strip()
        if not did:
            return f"Decision #{i + 1} must have a non-empty name."
        if did in seen:
            return f"Duplicate decision name: {did!r}."
        seen.add(did)
        try:
            ss_v = float(d.get("ss_value"))
            ll_v = float(d.get("ll_value"))
            ll_d = int(d.get("ll_delay"))
        except (TypeError, ValueError):
            return f"Decision {did!r} has invalid numeric values."
        if ss_v < 0 or ll_v < 0 or ll_d < 0:
            return f"Decision {did!r} values and delay must be ≥ 0."

    return None


def _normalize_config(raw):
    decisions = []
    for d in raw["decisions"]:
        decisions.append(
            {
                "id": str(d["id"]).strip(),
                "ss_value": float(d["ss_value"]),
                "ll_value": float(d["ll_value"]),
                "ll_delay": int(d["ll_delay"]),
            }
        )
    return {
        "discount_factor": float(raw["discount_factor"]),
        "vision": raw["vision"],
        "horizon": _parse_optional_int(raw.get("horizon")),
        "max_steps": _parse_optional_int(raw.get("max_steps")),
        "decision_interval": int(raw.get("decision_interval", 24)),
        "learn_stickiness": bool(raw.get("learn_stickiness", True)),
        "prior_alpha": float(raw["prior_alpha"]),
        "prior_beta": float(raw["prior_beta"]),
        "decisions": decisions,
    }


def _build_env_and_agent(cfg):
    decisions_map = {
        d["id"]: {
            "SS": {"value": d["ss_value"], "delay": 0},
            "LL": {"value": d["ll_value"], "delay": d["ll_delay"]},
        }
        for d in cfg["decisions"]
    }
    env = MultiStickyTimelineEnvironment(
        decisions=decisions_map,
        length=None,
        start=0,
        decision_interval=cfg["decision_interval"],
        prior_alpha=cfg["prior_alpha"],
        prior_beta=cfg["prior_beta"],
    )
    prior_mean = cfg["prior_alpha"] / (cfg["prior_alpha"] + cfg["prior_beta"])
    agent = StickyHypAgent(
        discount_factor=cfg["discount_factor"],
        vision=cfg["vision"],
        horizon=cfg["horizon"],
        perceived_s=prior_mean,
        learn_stickiness=cfg["learn_stickiness"],
    )
    return env, agent


def _reset_session():
    env, agent = _build_env_and_agent(_config)
    state = env.reset()
    _session["environment"] = env
    _session["agent"] = agent
    _session["state"] = state
    _session["day"] = 0
    _session["finished"] = False
    _session["history"] = {
        did: {"actions": [], "stuck": []} for did in env.decision_ids
    }
    _session["s_history"] = [env.perceived_s()]


def _ensure_session():
    if _session["environment"] is None:
        _reset_session()


def _step_once():
    _ensure_session()
    if _session["finished"]:
        return
    env = _session["environment"]
    agent = _session["agent"]
    state = _session["state"]

    intents, _ = agent.choose_all_actions(state, env)
    next_state, env_finished, info = env.step(intents)
    for did in env.decision_ids:
        dinfo = info["per_decision"][did]
        _session["history"][did]["actions"].append(dinfo["realized"])
        _session["history"][did]["stuck"].append(dinfo["stuck"])
    _session["s_history"].append(info["perceived_s"])
    _session["state"] = next_state
    _session["day"] += 1

    max_steps = _config["max_steps"]
    _session["finished"] = bool(
        env_finished or (max_steps is not None and _session["day"] >= max_steps)
    )


def _step_back():
    _ensure_session()
    target_day = max(0, _session["day"] - 1)
    _reset_session()
    for _ in range(target_day):
        _step_once()


def _stuck_label(env, decision_id, intent):
    last = env.last_action.get(decision_id)
    if last is None:
        return "free"
    return "stick" if intent == last else "switch"


def multi_sticky_frame(
    agent,
    environment,
    state,
    *,
    day=0,
    history=None,
    s_history=None,
    max_steps=None,
    finished=False,
):
    """Build Plotly traces/layout/meta mirroring visual_demos/multi_sticky_step.py."""
    ids = environment.decision_ids
    n = len(ids)
    history = history or {did: {"actions": [], "stuck": []} for did in ids}
    s_history = s_history or [environment.perceived_s()]

    intents, values = agent.choose_all_actions(state, environment)
    perceived_s = agent.perceived_stickiness(environment)
    beta_belief = environment.beta_belief

    traces = []
    annotations = []
    shapes = []

    # Layout domains:
    # Top row y: [0.58, 0.94] -> n decision panels across [0.0, 0.72] + Beta belief [0.78, 1.0]
    # Bottom row y: [0.06, 0.44] -> History grid [0.0, 0.72] + Stickiness over time [0.78, 1.0]
    left_span = 0.72
    gap = 0.03 if n > 1 else 0.0
    col_w = (left_span - gap * (n - 1)) / n

    layout = {
        "height": 680,
        "margin": {"l": 120, "r": 24, "t": 48, "b": 48},
        "paper_bgcolor": "#ffffff",
        "plot_bgcolor": "#ffffff",
        "showlegend": False,
        "hovermode": "closest",
    }

    # --- Top-left: n aggregate decision panels ---
    for i, did in enumerate(ids):
        ax_idx = i + 1
        x_name = "x" if ax_idx == 1 else f"x{ax_idx}"
        y_name = "y" if ax_idx == 1 else f"y{ax_idx}"
        xaxis_key = "xaxis" if ax_idx == 1 else f"xaxis{ax_idx}"
        yaxis_key = "yaxis" if ax_idx == 1 else f"yaxis{ax_idx}"

        x0 = i * (col_w + gap)
        x1 = x0 + col_w

        ss_val = values[did]["cheat"]
        ll_val = values[did]["resist"]
        intent = intents[did]
        lbl = _stuck_label(environment, did, intent)
        y_max = max(ss_val, ll_val, 1.0)

        traces.append(
            {
                "type": "scatter",
                "mode": "markers+text",
                "x": [0],
                "y": [ss_val],
                "text": [f"  SS {ss_val:.2f}"],
                "textposition": "middle right",
                "textfont": {
                    "color": COLORS["cheat"],
                    "size": 12,
                    "weight": "bold" if intent == "cheat" else "normal",
                },
                "marker": {"color": COLORS["cheat"], "size": 12},
                "name": f"{did} SS",
                "hovertemplate": f"{did} SS (cheat): {ss_val:.3f}<extra></extra>",
                "xaxis": x_name,
                "yaxis": y_name,
            }
        )
        traces.append(
            {
                "type": "scatter",
                "mode": "markers+text",
                "x": [0],
                "y": [ll_val],
                "text": [f"  LL {ll_val:.2f}"],
                "textposition": "middle right",
                "textfont": {
                    "color": COLORS["resist"],
                    "size": 12,
                    "weight": "bold" if intent == "resist" else "normal",
                },
                "marker": {"color": COLORS["resist"], "size": 12},
                "name": f"{did} LL",
                "hovertemplate": f"{did} LL (resist): {ll_val:.3f}<extra></extra>",
                "xaxis": x_name,
                "yaxis": y_name,
            }
        )

        layout[xaxis_key] = {
            "domain": [x0, x1],
            "range": [-0.35, 1.1],
            "showticklabels": False,
            "showgrid": True,
            "zeroline": False,
            "anchor": y_name,
        }
        layout[yaxis_key] = {
            "domain": [0.58, 0.94],
            "range": [0, y_max * 1.25],
            "showgrid": True,
            "zeroline": True,
            "anchor": x_name,
        }
        annotations.append(
            {
                "text": f"<b>{did}</b> | {intent} ({lbl})",
                "xref": "paper",
                "yref": "paper",
                "x": (x0 + x1) / 2,
                "y": 0.98,
                "xanchor": "center",
                "yanchor": "top",
                "showarrow": False,
                "font": {"size": 12, "color": "#1a1d23"},
            }
        )

    # --- Top-right: Beta belief PDF ---
    belief_idx = n + 1
    bx = f"x{belief_idx}"
    by = f"y{belief_idx}"
    xs, dens = beta_belief.pdf_grid(n=201)
    y_top = max(dens) if dens else 1.0

    traces.append(
        {
            "type": "scatter",
            "mode": "lines",
            "x": xs,
            "y": dens,
            "fill": "tozeroy",
            "fillcolor": "rgba(44, 160, 44, 0.18)",
            "line": {"color": COLORS["belief"], "width": 2.2},
            "name": "Beta PDF",
            "hovertemplate": "s=%{x:.3f}<br>density=%{y:.3f}<extra></extra>",
            "xaxis": bx,
            "yaxis": by,
        }
    )
    shapes.append(
        {
            "type": "line",
            "xref": bx,
            "yref": by,
            "x0": perceived_s,
            "x1": perceived_s,
            "y0": 0,
            "y1": y_top * 1.15,
            "line": {"color": COLORS["mean"], "width": 2},
        }
    )
    layout[f"xaxis{belief_idx}"] = {
        "domain": [0.78, 1.0],
        "range": [0.0, 1.0],
        "title": {"text": "s", "font": {"size": 11}},
        "anchor": by,
    }
    layout[f"yaxis{belief_idx}"] = {
        "domain": [0.58, 0.94],
        "range": [0.0, y_top * 1.15 if y_top else 1.0],
        "anchor": bx,
    }
    annotations.append(
        {
            "text": (
                f"<b>Beta</b> α={beta_belief.alpha:.1f}, β={beta_belief.beta:.1f}"
                f" · ŝ={perceived_s:.3f}"
            ),
            "xref": "paper",
            "yref": "paper",
            "x": 0.89,
            "y": 0.98,
            "xanchor": "center",
            "yanchor": "top",
            "showarrow": False,
            "font": {"size": 12, "color": "#1a1d23"},
        }
    )

    # --- Bottom-left: History grid ---
    grid_idx = n + 2
    gx = f"x{grid_idx}"
    gy = f"y{grid_idx}"

    yticks = []
    ylabels = []
    ss_x, ss_y = [], []
    ll_x, ll_y = [], []
    stick_x, stick_y = [], []
    switch_x, switch_y = [], []

    for i, did in enumerate(ids):
        y_action = 2 * (n - 1 - i) + 0.5
        y_stick = 2 * (n - 1 - i)
        yticks.extend([y_action, y_stick])
        ylabels.extend([f"{did} Choice", f"{did} Stick/Switch"])

        actions = history[did]["actions"]
        stucks = history[did]["stuck"]
        for step_i, act in enumerate(actions):
            x = step_i + 1
            if act == "cheat":
                ss_x.append(x)
                ss_y.append(y_action)
            else:
                ll_x.append(x)
                ll_y.append(y_action)
            st = stucks[step_i]
            if st == 1:
                stick_x.append(x)
                stick_y.append(y_stick)
            elif st == 0:
                switch_x.append(x)
                switch_y.append(y_stick)

    traces.extend(
        [
            {
                "type": "scatter",
                "mode": "markers",
                "x": ss_x,
                "y": ss_y,
                "marker": {"color": COLORS["cheat"], "size": 9},
                "name": "SS (cheat)",
                "hovertemplate": "Day %{x}: SS (cheat)<extra></extra>",
                "xaxis": gx,
                "yaxis": gy,
            },
            {
                "type": "scatter",
                "mode": "markers",
                "x": ll_x,
                "y": ll_y,
                "marker": {"color": COLORS["resist"], "size": 9},
                "name": "LL (resist)",
                "hovertemplate": "Day %{x}: LL (resist)<extra></extra>",
                "xaxis": gx,
                "yaxis": gy,
            },
            {
                "type": "scatter",
                "mode": "markers",
                "x": stick_x,
                "y": stick_y,
                "marker": {
                    "symbol": "circle-open",
                    "color": "#1a1d23",
                    "size": 9,
                    "line": {"width": 1.6},
                },
                "name": "Stick",
                "hovertemplate": "Day %{x}: stick<extra></extra>",
                "xaxis": gx,
                "yaxis": gy,
            },
            {
                "type": "scatter",
                "mode": "markers",
                "x": switch_x,
                "y": switch_y,
                "marker": {
                    "symbol": "x",
                    "color": "#1a1d23",
                    "size": 9,
                },
                "name": "Switch",
                "hovertemplate": "Day %{x}: switch<extra></extra>",
                "xaxis": gx,
                "yaxis": gy,
            },
        ]
    )

    x_horizon = max(max_steps or 20, day + 2, 10)
    layout[f"xaxis{grid_idx}"] = {
        "domain": [0.0, left_span],
        "range": [0.5, x_horizon + 0.5],
        "title": {"text": "Day", "font": {"size": 11}},
        "showgrid": True,
        "anchor": gy,
    }
    layout[f"yaxis{grid_idx}"] = {
        "domain": [0.06, 0.44],
        "range": [-0.5, 2 * n - 0.5],
        "tickmode": "array",
        "tickvals": yticks,
        "ticktext": ylabels,
        "showgrid": False,
        "anchor": gx,
    }
    annotations.append(
        {
            "text": "<b>Record of Decisions & Stick/Switch</b> · SS (red) / LL (blue) · stick ○ / switch ×",
            "xref": "paper",
            "yref": "paper",
            "x": left_span / 2,
            "y": 0.48,
            "xanchor": "center",
            "yanchor": "top",
            "showarrow": False,
            "font": {"size": 12, "color": "#1a1d23"},
        }
    )

    # --- Bottom-right: Stickiness over time ---
    s_idx = n + 3
    sx = f"x{s_idx}"
    sy = f"y{s_idx}"
    s_xs = list(range(len(s_history)))
    traces.append(
        {
            "type": "scatter",
            "mode": "lines+markers",
            "x": s_xs,
            "y": s_history,
            "line": {"color": COLORS["belief"], "width": 2},
            "marker": {"color": COLORS["belief"], "size": 5},
            "name": "ŝ over time",
            "hovertemplate": "Day %{x}: ŝ=%{y:.3f}<extra></extra>",
            "xaxis": sx,
            "yaxis": sy,
        }
    )
    layout[f"xaxis{s_idx}"] = {
        "domain": [0.78, 1.0],
        "range": [0, max(len(s_history), 10)],
        "title": {"text": "Day", "font": {"size": 11}},
        "showgrid": True,
        "anchor": sy,
    }
    layout[f"yaxis{s_idx}"] = {
        "domain": [0.06, 0.44],
        "range": [0.0, 1.05],
        "title": {"text": "ŝ", "font": {"size": 11}},
        "showgrid": True,
        "anchor": sx,
    }
    annotations.append(
        {
            "text": f"<b>Stickiness over time</b> · now={s_history[-1]:.3f}",
            "xref": "paper",
            "yref": "paper",
            "x": 0.89,
            "y": 0.48,
            "xanchor": "center",
            "yanchor": "top",
            "showarrow": False,
            "font": {"size": 12, "color": "#1a1d23"},
        }
    )

    layout["annotations"] = annotations
    layout["shapes"] = shapes

    mode_str = "learning On" if agent.learn_stickiness else "learning Off (fixed prior mean)"
    status = " · finished" if finished else ""
    meta = (
        f"Day {day} · {n} parallel decisions · ŝ={perceived_s:.3f} ({mode_str})"
        f" · Beta({beta_belief.alpha:.1f}, {beta_belief.beta:.1f}){status}"
    )
    return {"traces": traces, "layout": layout, "meta": meta}


def _current_payload():
    _ensure_session()
    frame = multi_sticky_frame(
        _session["agent"],
        _session["environment"],
        _session["state"],
        day=_session["day"],
        history=_session["history"],
        s_history=_session["s_history"],
        max_steps=_config["max_steps"],
        finished=_session["finished"],
    )
    return {
        **frame,
        "day": _session["day"],
        "finished": _session["finished"],
        "config": copy.deepcopy(_config),
    }


def register_multi_sticky_routes(app):
    """Attach /api/multi_sticky/* routes to the Flask app."""

    @app.route("/api/multi_sticky/config", methods=["GET", "POST"])
    def api_multi_sticky_config():
        global _config
        if request.method == "GET":
            return jsonify(
                {
                    "config": copy.deepcopy(_config),
                    "defaults": copy.deepcopy(DEFAULT_MULTI_STICKY_CONFIG),
                }
            )
        data = request.get_json(force=True) or {}
        if data.get("reset_defaults"):
            _config = copy.deepcopy(DEFAULT_MULTI_STICKY_CONFIG)
            _reset_session()
            return jsonify(_current_payload())

        err = validate_multi_sticky_config(data)
        if err:
            return jsonify({"error": err}), 400
        _config = _normalize_config(data)
        _reset_session()
        return jsonify(_current_payload())

    @app.route("/api/multi_sticky/reset", methods=["POST"])
    def api_multi_sticky_reset():
        _reset_session()
        return jsonify(_current_payload())

    @app.route("/api/multi_sticky/step", methods=["POST"])
    def api_multi_sticky_step():
        _step_once()
        return jsonify(_current_payload())

    @app.route("/api/multi_sticky/step_back", methods=["POST"])
    def api_multi_sticky_step_back():
        _step_back()
        return jsonify(_current_payload())

    @app.route("/api/multi_sticky/frame")
    def api_multi_sticky_frame():
        return jsonify(_current_payload())
