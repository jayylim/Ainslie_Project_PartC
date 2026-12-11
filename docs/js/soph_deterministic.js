/**
 * Port of agents/soph_deterministic.py ("Sophisticated Stickiness").
 *
 * Tunable sophistication depth (`soph_depth`):
 *   0 → naive sticky
 *   1 → simulate Day 2; s_tail for Day 3+
 *   d → simulate Days 2..d+1; certain through t=0..d; sticky mix from t=d+1
 */

import { StickyHypAgent } from "./sticky_agent.js";

export class SophDeterministicAgent extends StickyHypAgent {
  constructor({
    discount_factor = 0.8,
    vision = "short",
    horizon = null,
    perceived_s = 1.0,
    learn_stickiness = false,
    soph_depth = 1,
  } = {}) {
    super({
      discount_factor,
      vision,
      horizon,
      perceived_s,
      learn_stickiness,
    });
    this.soph_depth = Math.trunc(soph_depth);
  }

  static _last_action(environment) {
    if (!environment || !("last_action" in environment)) {
      throw new Error(
        "SophDeterministicAgent requires environment.last_action " +
          "(not available on single-decision views of multi-decision envs)"
      );
    }
    return environment.last_action;
  }

  static _obs(alpha, beta, last, action) {
    if (last == null) return [alpha, beta];
    const stuck = action === last ? 1 : 0;
    return [alpha + stuck, beta + (1 - stuck)];
  }

  _s_sequence(alpha, beta, last, chain) {
    const s_list = [];
    let a = alpha;
    let b = beta;
    let prev = last;
    for (const action of chain) {
      [a, b] = SophDeterministicAgent._obs(a, b, prev, action);
      s_list.push(a / (a + b));
      prev = action;
    }
    return s_list;
  }

  _value_at(state, action, alpha, beta, last, depth, environment) {
    const horizon = this.get_horizon(state, environment);
    const other_to = this._other_action(action, environment, state);

    if (depth <= 0 || horizon <= 1) {
      const s = alpha / (alpha + beta);
      let total = 0.0;
      for (let t = 0; t < horizon; t++) {
        const p = 0.5 * (1 + (2 * s - 1) ** t);
        total +=
          p * this.day_value(state, action, environment, t) +
          (1 - p) * this.day_value(state, other_to, environment, t);
      }
      return total;
    }

    const [a2, b2] = SophDeterministicAgent._obs(alpha, beta, last, action);
    const interval = environment.decision_interval ?? 1;
    const [sub_chain] = this._simulate_choices(
      state + interval,
      a2,
      b2,
      action,
      depth - 1,
      environment
    );
    const chain = [action, ...sub_chain];
    const s_tail = this._s_sequence(alpha, beta, last, chain).at(-1);

    let total = 0.0;
    for (let k = 0; k < chain.length; k++) {
      if (k < horizon) {
        total += this.day_value(state, chain[k], environment, k);
      }
    }

    const anchor = chain[chain.length - 1];
    const other = this._other_action(anchor, environment, state);
    const d = chain.length - 1;
    for (let t = chain.length; t < horizon; t++) {
      const p = 0.5 * (1 + (2 * s_tail - 1) ** (t - d));
      total +=
        p * this.day_value(state, anchor, environment, t) +
        (1 - p) * this.day_value(state, other, environment, t);
    }
    return total;
  }

  _choose_at(state, alpha, beta, last, depth, environment) {
    let best_action = null;
    let best_value = -Infinity;
    const values = {};
    for (const action of environment.get_actions(state)) {
      const value = this._value_at(
        state,
        action,
        alpha,
        beta,
        last,
        depth,
        environment
      );
      values[action] = Number(value);
      if (value > best_value) {
        best_value = value;
        best_action = action;
      }
    }
    return [best_action, values];
  }

  _simulate_choices(state, alpha, beta, last, depth, environment) {
    const [chosen, values] = this._choose_at(
      state,
      alpha,
      beta,
      last,
      depth,
      environment
    );
    if (depth <= 0) return [[chosen], [values]];

    const [a2, b2] = SophDeterministicAgent._obs(alpha, beta, last, chosen);
    const interval = environment.decision_interval ?? 1;
    const [sub_chain, sub_values] = this._simulate_choices(
      state + interval,
      a2,
      b2,
      chosen,
      depth - 1,
      environment
    );
    return [[chosen, ...sub_chain], [values, ...sub_values]];
  }

  choice_horizon(state, action, environment) {
    const horizon = this.get_horizon(state, environment);
    if (!this.learn_stickiness || this.soph_depth <= 0 || horizon <= 1) {
      return super.choice_horizon(state, action, environment);
    }

    const belief = environment.beta_belief;
    const last = SophDeterministicAgent._last_action(environment);
    const alpha = belief.alpha;
    const beta = belief.beta;
    const interval = environment.decision_interval ?? 1;

    const [a2, b2] = SophDeterministicAgent._obs(alpha, beta, last, action);
    const [sub_chain] = this._simulate_choices(
      state + interval,
      a2,
      b2,
      action,
      this.soph_depth - 1,
      environment
    );
    const chain = [action, ...sub_chain];
    const s_tail = this._s_sequence(alpha, beta, last, chain).at(-1);

    const events = [];
    for (let k = 0; k < chain.length; k++) {
      if (k < horizon) {
        events.push([k, this.day_value(state, chain[k], environment, k)]);
      }
    }

    const anchor = chain[chain.length - 1];
    const other = this._other_action(anchor, environment, state);
    const d = chain.length - 1;
    for (let t = chain.length; t < horizon; t++) {
      const p = 0.5 * (1 + (2 * s_tail - 1) ** (t - d));
      const expected =
        p * this.day_value(state, anchor, environment, t) +
        (1 - p) * this.day_value(state, other, environment, t);
      events.push([t, expected]);
    }
    return events;
  }

  decision_trace(state, environment) {
    const [intent, day1_values] = this.choose_action(state, environment);
    const horizon = this.get_horizon(state, environment);

    if (!this.learn_stickiness || this.soph_depth <= 0 || horizon <= 1) {
      const mean = this.learn_stickiness
        ? environment.beta_belief.mean()
        : this.perceived_stickiness(environment);
      return {
        depth: this.soph_depth,
        learn: this.learn_stickiness,
        intent,
        days: [
          {
            day: 1,
            values: day1_values,
            chosen: intent,
            s_after: Number(mean),
          },
        ],
        s_values: [Number(mean)],
      };
    }

    const belief = environment.beta_belief;
    const last = SophDeterministicAgent._last_action(environment);
    const alpha = belief.alpha;
    const beta = belief.beta;
    const interval = environment.decision_interval ?? 1;

    const [a2, b2] = SophDeterministicAgent._obs(alpha, beta, last, intent);
    const [sub_chain, sub_values] = this._simulate_choices(
      state + interval,
      a2,
      b2,
      intent,
      this.soph_depth - 1,
      environment
    );
    const chain = [intent, ...sub_chain];
    const values_per_day = [day1_values, ...sub_values];
    const s_values = this._s_sequence(alpha, beta, last, chain);

    const days = chain.map((act, k) => ({
      day: k + 1,
      values: values_per_day[k],
      chosen: act,
      s_after: Number(s_values[k]),
    }));

    return {
      depth: this.soph_depth,
      learn: this.learn_stickiness,
      intent,
      days,
      s_values: s_values.map((s) => Number(s)),
    };
  }

  simulate_tomorrow(state, action, environment) {
    const belief = environment.beta_belief;
    const last = SophDeterministicAgent._last_action(environment);

    let alpha_tom;
    let beta_tom;
    if (last == null) {
      alpha_tom = belief.alpha;
      beta_tom = belief.beta;
    } else {
      const stuck_today = action === last ? 1 : 0;
      alpha_tom = belief.alpha + stuck_today;
      beta_tom = belief.beta + (1 - stuck_today);
    }

    const s_tomorrow = alpha_tom / (alpha_tom + beta_tom);

    const tomorrow_state = state + (environment.decision_interval ?? 1);
    const tomorrow_agent = new StickyHypAgent({
      discount_factor: this.discount_factor,
      vision: this.vision,
      horizon: this.horizon,
      perceived_s: s_tomorrow,
      learn_stickiness: false,
    });
    const [tomorrow_action] = tomorrow_agent.choose_action(
      tomorrow_state,
      environment
    );

    const stuck_tomorrow = tomorrow_action === action ? 1 : 0;
    const alpha_tail = alpha_tom + stuck_tomorrow;
    const beta_tail = beta_tom + (1 - stuck_tomorrow);
    const s_tail = alpha_tail / (alpha_tail + beta_tail);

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
      depth: this.soph_depth,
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
}
