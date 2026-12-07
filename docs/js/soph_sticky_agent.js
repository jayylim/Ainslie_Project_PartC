/**
 * Port of agents/soph_sticky_agent.py.
 *
 * SophStickyAgent:
 *   Anticipates tomorrow's choice before valuing today's candidate action.
 */

import { StickyHypAgent } from "./sticky_agent.js";

function argmaxEntry(values) {
  let bestKey = null;
  let bestVal = -Infinity;
  for (const [k, v] of Object.entries(values)) {
    if (v > bestVal) {
      bestVal = v;
      bestKey = k;
    }
  }
  return bestKey;
}

export class SophStickyAgent extends StickyHypAgent {
  static _last_action(environment) {
    if (!environment || !("last_action" in environment)) {
      throw new Error(
        "SophStickyAgent requires environment.last_action " +
          "(not available on single-decision views of multi-decision envs)"
      );
    }
    return environment.last_action;
  }

  static _observe(alpha, beta, last, action) {
    if (last == null) return [alpha, beta];
    const stuck = action === last ? 1 : 0;
    return [alpha + stuck, beta + (1 - stuck)];
  }

  static anticipated_weights(horizon, s) {
    const q = [1.0];
    for (let t = 1; t < horizon; t++) {
      const prev = q[q.length - 1];
      q.push(prev * s + (1 - prev) * (1 - s));
    }
    return q;
  }

  anticipated_stickiness(environment, action) {
    const s1 = this.perceived_stickiness(environment);
    if (!this.learn_stickiness) return s1;
    const last = SophStickyAgent._last_action(environment);
    const belief = environment.beta_belief;
    const [alpha, beta] = SophStickyAgent._observe(
      belief.alpha,
      belief.beta,
      last,
      action
    );
    return alpha / (alpha + beta);
  }

  _chain_values(state, environment, alpha, beta, last, horizon) {
    const values = {};
    for (const action of environment.get_actions(state)) {
      const other = this._other_action(action, environment, state);
      const [a_alpha, a_beta] = SophStickyAgent._observe(
        alpha,
        beta,
        last,
        action
      );
      const s2 = a_alpha / (a_alpha + a_beta);
      const q = SophStickyAgent.anticipated_weights(horizon, s2);
      let total = 0.0;
      for (let t = 0; t < horizon; t++) {
        total +=
          q[t] * this.day_value(state, action, environment, t) +
          (1 - q[t]) * this.day_value(state, other, environment, t);
      }
      values[action] = total;
    }
    return values;
  }

  simulate_tomorrow(state, action, environment) {
    const belief = environment.beta_belief;
    const last = SophStickyAgent._last_action(environment);
    const horizon = this.get_horizon(state, environment);
    const interval = environment.decision_interval ?? 1;

    const [alpha_1, beta_1] = SophStickyAgent._observe(
      belief.alpha,
      belief.beta,
      last,
      action
    );
    const s_tomorrow = alpha_1 / (alpha_1 + beta_1);

    const values = this._chain_values(
      state + interval,
      environment,
      alpha_1,
      beta_1,
      action,
      Math.max(horizon - 1, 1)
    );
    const tomorrow_action = argmaxEntry(values);

    const [alpha_2, beta_2] = SophStickyAgent._observe(
      alpha_1,
      beta_1,
      action,
      tomorrow_action
    );
    const s_tail = alpha_2 / (alpha_2 + beta_2);

    return [tomorrow_action, s_tomorrow, s_tail];
  }

  anticipated_trajectory(state, action, environment) {
    const interval = environment.decision_interval ?? 1;
    let tomorrow_action;
    let s_tomorrow;
    let s_tail;

    if (this.learn_stickiness) {
      [tomorrow_action, s_tomorrow, s_tail] = this.simulate_tomorrow(
        state,
        action,
        environment
      );
    } else {
      const s_fixed = this.perceived_stickiness(environment);
      s_tomorrow = s_fixed;
      s_tail = s_fixed;
      [tomorrow_action] = this.choose_action(state + interval, environment);
    }

    const transition = tomorrow_action === action ? "stick" : "switch";
    return {
      depth: 1,
      s_tomorrow: Number(s_tomorrow),
      s_tail: Number(s_tail),
      steps: [
        {
          day_offset: 1,
          preference: tomorrow_action,
          transition,
          anticipated_stickiness_before: Number(s_tomorrow),
          anticipated_stickiness_after: Number(s_tail),
        },
      ],
    };
  }

  choice_horizon(state, action, environment) {
    const horizon = this.get_horizon(state, environment);
    if (!this.learn_stickiness || horizon <= 1) {
      return super.choice_horizon(state, action, environment);
    }

    const [tomorrow_action, , s_tail] = this.simulate_tomorrow(
      state,
      action,
      environment
    );
    const other_tomorrow = this._other_action(
      tomorrow_action,
      environment,
      state
    );

    const events = [
      [0, this.day_value(state, action, environment, 0)],
      [1, this.day_value(state, tomorrow_action, environment, 1)],
    ];
    for (let t = 2; t < horizon; t++) {
      const p = 0.5 * (1 + (2 * s_tail - 1) ** (t - 1));
      const expected =
        p * this.day_value(state, tomorrow_action, environment, t) +
        (1 - p) * this.day_value(state, other_tomorrow, environment, t);
      events.push([t, expected]);
    }
    return events;
  }
}
