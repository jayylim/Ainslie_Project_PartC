/**
 * Port of environments/multi_sticky_timeline.py
 *
 * Parallel independent SS/LL choices sharing one BayesianStickinessBelief.
 * SS delay must be 0 for every decision.
 */

import { BayesianStickinessBelief } from "./bayesian_stickiness.js";

export const ACTION_MAP = {
  cheat: "SS",
  resist: "LL",
};

class _DecisionView {
  constructor(parent, decision_id) {
    this._parent = parent;
    this.decision_id = decision_id;
    this.length = parent.length;
    this.start = parent.start;
    this.decision_interval = parent.decision_interval;
    this.beta_belief = parent.beta_belief;
    this.action_map = ACTION_MAP;
    this.rewards = parent.decisions[decision_id];
  }

  get time_step() {
    return this._parent.time_step;
  }

  get_actions(_state = null) {
    return ["cheat", "resist"];
  }

  simulate(state, action) {
    return this._parent.simulate(state, action, this.decision_id);
  }

  perceived_s() {
    return this._parent.perceived_s();
  }
}

export class MultiStickyTimelineEnvironment {
  constructor({
    decisions,
    length = null,
    start = 0,
    decision_interval = 24,
    prior_alpha = 1.0,
    prior_beta = 1.0,
    beta_belief = null,
  } = {}) {
    this.decisions = {};
    this.decision_ids = [];
    for (const [decision_id, spec] of Object.entries(decisions || {})) {
      if (!spec || !spec.SS || !spec.LL) {
        throw new Error(`decision ${decision_id} must have SS and LL reward entries`);
      }
      if ((spec.SS.delay ?? 0) !== 0) {
        throw new Error(`decision ${decision_id}: SS delay must be 0`);
      }
      this.decision_ids.push(decision_id);
      this.decisions[decision_id] = {
        SS: { ...spec.SS },
        LL: { ...spec.LL },
      };
    }

    this.length = length;
    this.start = start;
    this.time_step = start;
    this.decision_interval = decision_interval;
    this.action_map = ACTION_MAP;

    this.prior_alpha = Number(prior_alpha ?? 1.0);
    this.prior_beta = Number(prior_beta ?? 1.0);
    this.beta_belief =
      beta_belief != null
        ? beta_belief
        : new BayesianStickinessBelief(this.prior_alpha, this.prior_beta);

    this.last_action = {};
    for (const did of this.decision_ids) this.last_action[did] = null;
    this.stick_history = [];
    this.intent_history = [];
    this.action_history = [];
  }

  perceived_s() {
    return this.beta_belief ? this.beta_belief.mean() : null;
  }

  decision_view(decision_id) {
    if (!(decision_id in this.decisions)) {
      throw new Error(`Unknown decision_id ${decision_id}`);
    }
    return new _DecisionView(this, decision_id);
  }

  get_actions(_state = null, decision_id = null) {
    if (decision_id == null || !(decision_id in this.decisions)) {
      throw new Error(`Unknown decision_id ${decision_id}`);
    }
    return ["cheat", "resist"];
  }

  get_reward(action, decision_id) {
    if (!(decision_id in this.decisions)) {
      throw new Error(`Unknown decision_id ${decision_id}`);
    }
    if (!(action in ACTION_MAP)) {
      throw new Error(`Unknown action ${action}`);
    }
    const reward_type = ACTION_MAP[action];
    return [reward_type, this.decisions[decision_id][reward_type]];
  }

  simulate(state, action, decision_id) {
    const next_state = state + this.decision_interval;
    const [reward_type, reward_info] = this.get_reward(action, decision_id);
    const outcomes = {
      [reward_type]: [reward_info.value, reward_info.delay],
    };
    return [next_state, outcomes];
  }

  reset() {
    this.time_step = this.start;
    this.last_action = {};
    for (const did of this.decision_ids) this.last_action[did] = null;
    this.stick_history = [];
    this.intent_history = [];
    this.action_history = [];
    if (this.beta_belief) this.beta_belief.reset();
    return this.time_step;
  }

  step(intents) {
    const per_decision = {};
    const realized_period = {};
    for (const decision_id of this.decision_ids) {
      const intent = intents[decision_id];
      if (!(intent in ACTION_MAP)) {
        throw new Error(`Unknown intent ${intent} for decision ${decision_id}`);
      }
      const realized = intent;
      const last = this.last_action[decision_id];
      const stuck = last == null ? null : intent === last ? 1 : 0;

      if (stuck != null) {
        this.stick_history.push([decision_id, stuck]);
        if (this.beta_belief) this.beta_belief.update(stuck);
      }

      this.last_action[decision_id] = realized;
      realized_period[decision_id] = realized;
      per_decision[decision_id] = {
        intent,
        realized,
        stuck,
        aligned: true,
      };
    }

    this.intent_history.push({ ...intents });
    this.action_history.push(realized_period);
    this.time_step += this.decision_interval;

    const finished =
      this.length == null ? false : this.time_step >= this.length;
    const info = {
      per_decision,
      perceived_s: this.perceived_s(),
      period_hours: this.decision_interval,
    };
    return [this.time_step, finished, info];
  }
}
