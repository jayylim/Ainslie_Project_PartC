/**
 * Port of agents/soph_deterministic.py ("Sophisticated Shared").
 *
 * Deterministic 1-day lookahead using a naive StickyHypAgent with fixed
 * perceived_s = s_tomorrow for tomorrow's choice.
 */

import { StickyHypAgent } from "./sticky_agent.js";

export class SophDeterministicAgent extends StickyHypAgent {
  static _last_action(environment) {
    if (!environment || !("last_action" in environment)) {
      throw new Error(
        "SophDeterministicAgent requires environment.last_action " +
          "(not available on single-decision views of multi-decision envs)"
      );
    }
    return environment.last_action;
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
