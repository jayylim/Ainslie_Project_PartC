"""
Sophisticated sticky agent (deterministic forward lookahead, tunable depth).

Subclass of StickyHypAgent. `soph_depth` controls how many future decisions the
agent simulates inside today's valuation (and therefore how many hypothetical
belief updates it carries):

    soph_depth = 0  -> naive sticky (no simulated future choice; == StickyHypAgent)
    soph_depth = 1  -> simulate Day 2; s_tail governs Day 3+   (original behaviour)
    soph_depth = d  -> simulate Days 2..d+1; certain through t = 0..d;
                       sticky mix from t = d+1 under s_tail.

When evaluating a candidate action `action` today (with depth d):

1. Hypothetically update the Beta belief with `action` (relative to `last_action`)
   to get Day 2's stickiness. The real belief is never mutated.
2. Simulate Day 2's choice. If Day 2 still has lookahead (d >= 2) it is itself a
   sophisticated agent with depth d-1 (per-candidate hypothetical update + further
   lookahead). The innermost simulated day (depth 0) is a naive StickyHypAgent that
   values both options under one shared stickiness (no per-candidate update).
3. Each simulated choice along the realised chain produces one more hypothetical
   belief update; the update after the last simulated day gives `s_tail`.
4. Value `action` over the horizon:
     t = 0..d:  V_hyp(chain[t], t)                     (certain, along simulated chain)
     t  > d:    p_{t-d} * V_hyp(anchor, t)
              + (1 - p_{t-d}) * V_hyp(other(anchor), t)
                where p_{t-d} = 1/2 * (1 + (2 * s_tail - 1)^(t - d))
                and anchor = chain[-1] (the last simulated choice).

When `learn_stickiness` is Off, `soph_depth <= 0`, or horizon <= 1, delegates to
StickyHypAgent. Short vision has no stickiness, so it delegates unchanged.
"""

from agents.sticky_agent import StickyHypAgent


class SophDeterministicAgent(StickyHypAgent):
    def __init__(self, *args, soph_depth=1, **kwargs):
        super().__init__(*args, **kwargs)
        self.soph_depth = int(soph_depth)

    @staticmethod
    def _last_action(environment):
        if not hasattr(environment, "last_action"):
            raise ValueError(
                "SophDeterministicAgent requires environment.last_action "
                "(not available on single-decision views of multi-decision envs)"
            )
        return environment.last_action

    # ---- hypothetical belief bookkeeping (never mutates environment.beta_belief) ----
    @staticmethod
    def _obs(alpha, beta, last, action):
        """Hypothetical Beta update for observing transition `last -> action`."""
        if last is None:
            return alpha, beta
        stuck = 1 if action == last else 0
        return alpha + stuck, beta + (1 - stuck)

    def _s_sequence(self, alpha, beta, last, chain):
        """Posterior-mean stickiness after each choice along `chain`.

        Returns one s per action in `chain`: s[0] is the belief Day 2 starts with
        (s_tomorrow), s[-1] is s_tail. The real belief is never touched.
        """
        s_list = []
        a, b, prev = alpha, beta, last
        for action in chain:
            a, b = self._obs(a, b, prev, action)
            s_list.append(a / (a + b))
            prev = action
        return s_list

    # ---- recursive forward planning over an explicit, carried belief state ----
    def _value_at(self, state, action, alpha, beta, last, depth, environment):
        """Sophisticated value of choosing `action` at `state`.

        Belief is the carried `(alpha, beta)` with previous action `last`; `depth`
        is this day's remaining lookahead. Reads nothing from environment.beta_belief.
        """
        horizon = self.get_horizon(state, environment)
        other_to = self._other_action(action, environment, state)

        if depth <= 0 or horizon <= 1:
            # Naive leaf: both options share one stickiness (no per-candidate update).
            s = alpha / (alpha + beta)
            total = 0.0
            for t in range(horizon):
                p = 0.5 * (1 + (2 * s - 1) ** t)
                total += (
                    p * self.day_value(state, action, environment, t)
                    + (1 - p) * self.day_value(state, other_to, environment, t)
                )
            return total

        # Per-candidate hypothetical update, then look ahead.
        a2, b2 = self._obs(alpha, beta, last, action)
        interval = getattr(environment, "decision_interval", 1)
        sub_chain, _ = self._simulate_choices(
            state + interval, a2, b2, action, depth - 1, environment
        )
        chain = [action] + sub_chain
        s_tail = self._s_sequence(alpha, beta, last, chain)[-1]

        total = 0.0
        for k, act in enumerate(chain):
            if k < horizon:
                total += self.day_value(state, act, environment, k)

        anchor = chain[-1]
        other = self._other_action(anchor, environment, state)
        d = len(chain) - 1
        for t in range(len(chain), horizon):
            p = 0.5 * (1 + (2 * s_tail - 1) ** (t - d))
            total += (
                p * self.day_value(state, anchor, environment, t)
                + (1 - p) * self.day_value(state, other, environment, t)
            )
        return total

    def _choose_at(self, state, alpha, beta, last, depth, environment):
        """Greedy choice at `state` under carried belief, with `depth` lookahead.

        Returns (chosen_action, {action: value}). Tie-break matches
        StickyHypAgent.choose_action (first action in get_actions wins).
        """
        best_action = None
        best_value = float("-inf")
        values = {}
        for action in environment.get_actions(state):
            value = self._value_at(state, action, alpha, beta, last, depth, environment)
            values[action] = float(value)
            if value > best_value:
                best_value = value
                best_action = action
        return best_action, values

    def _simulate_choices(self, state, alpha, beta, last, depth, environment):
        """Realised forward chain of choices from `state` down `depth` levels.

        Returns (chain, values_per_day):
          chain          = [chosen here, chosen next, ...]        (length depth + 1)
          values_per_day = parallel list of {action: value} dicts used to choose each day
        """
        chosen, values = self._choose_at(state, alpha, beta, last, depth, environment)
        if depth <= 0:
            return [chosen], [values]

        a2, b2 = self._obs(alpha, beta, last, chosen)
        interval = getattr(environment, "decision_interval", 1)
        sub_chain, sub_values = self._simulate_choices(
            state + interval, a2, b2, chosen, depth - 1, environment
        )
        return [chosen] + sub_chain, [values] + sub_values

    # ---- public planning surface ----
    def choice_horizon(self, state, action, environment):
        """(t, expected_day_value) pairs: certain Days 1..depth, sticky tail under s_tail."""
        horizon = self.get_horizon(state, environment)
        if not self.learn_stickiness or self.soph_depth <= 0 or horizon <= 1:
            return super().choice_horizon(state, action, environment)

        belief = environment.beta_belief
        last = self._last_action(environment)
        alpha, beta = belief.alpha, belief.beta
        interval = getattr(environment, "decision_interval", 1)

        a2, b2 = self._obs(alpha, beta, last, action)
        sub_chain, _ = self._simulate_choices(
            state + interval, a2, b2, action, self.soph_depth - 1, environment
        )
        chain = [action] + sub_chain
        s_tail = self._s_sequence(alpha, beta, last, chain)[-1]

        events = []
        for k, act in enumerate(chain):
            if k < horizon:
                events.append((k, self.day_value(state, act, environment, k)))

        anchor = chain[-1]
        other = self._other_action(anchor, environment, state)
        d = len(chain) - 1
        for t in range(len(chain), horizon):
            p = 0.5 * (1 + (2 * s_tail - 1) ** (t - d))
            expected = (
                p * self.day_value(state, anchor, environment, t)
                + (1 - p) * self.day_value(state, other, environment, t)
            )
            events.append((t, expected))

        return events

    def decision_trace(self, state, environment):
        """Full computation trace for today's actual choice (drives the demo readout).

        Returns a dict with:
          depth      : self.soph_depth
          learn      : self.learn_stickiness
          days       : list of {day, values, chosen, s_after}, Day 1 first.
                       `values` are the option values that decided that day;
                       `s_after` is the posterior mean after that day's choice.
          s_values   : stickiness after each day's choice (s_values[0] == s_tomorrow,
                       s_values[-1] == s_tail).
        """
        intent, day1_values = self.choose_action(state, environment)
        horizon = self.get_horizon(state, environment)

        if not self.learn_stickiness or self.soph_depth <= 0 or horizon <= 1:
            mean = environment.beta_belief.mean() if self.learn_stickiness else self.perceived_stickiness(environment)
            return {
                "depth": self.soph_depth,
                "learn": self.learn_stickiness,
                "intent": intent,
                "days": [
                    {"day": 1, "values": day1_values, "chosen": intent, "s_after": float(mean)}
                ],
                "s_values": [float(mean)],
            }

        belief = environment.beta_belief
        last = self._last_action(environment)
        alpha, beta = belief.alpha, belief.beta
        interval = getattr(environment, "decision_interval", 1)

        a2, b2 = self._obs(alpha, beta, last, intent)
        sub_chain, sub_values = self._simulate_choices(
            state + interval, a2, b2, intent, self.soph_depth - 1, environment
        )
        chain = [intent] + sub_chain
        values_per_day = [day1_values] + sub_values
        s_values = self._s_sequence(alpha, beta, last, chain)

        days = [
            {
                "day": k + 1,
                "values": vals,
                "chosen": act,
                "s_after": float(s),
            }
            for k, (act, vals, s) in enumerate(zip(chain, values_per_day, s_values))
        ]

        return {
            "depth": self.soph_depth,
            "learn": self.learn_stickiness,
            "intent": intent,
            "days": days,
            "s_values": [float(s) for s in s_values],
        }

    # ---- 1-step preview helpers (unchanged: used for "anticipated next step") ----
    def simulate_tomorrow(self, state, action, environment):
        """Return (tomorrow_action, s_tomorrow, s_tail) for choosing `action` today.

        One-step preview (depth-1 semantics); reads the belief only.
        """
        belief = environment.beta_belief
        last = self._last_action(environment)

        if last is None:
            alpha_tom, beta_tom = belief.alpha, belief.beta
        else:
            stuck_today = 1 if action == last else 0
            alpha_tom = belief.alpha + stuck_today
            beta_tom = belief.beta + (1 - stuck_today)

        s_tomorrow = alpha_tom / (alpha_tom + beta_tom)

        tomorrow_state = state + getattr(environment, "decision_interval", 1)
        tomorrow_agent = StickyHypAgent(
            discount_factor=self.discount_factor,
            vision=self.vision,
            horizon=self.horizon,
            perceived_s=s_tomorrow,
            learn_stickiness=False,
        )
        tomorrow_action, _ = tomorrow_agent.choose_action(tomorrow_state, environment)

        stuck_tomorrow = 1 if tomorrow_action == action else 0
        alpha_tail = alpha_tom + stuck_tomorrow
        beta_tail = beta_tom + (1 - stuck_tomorrow)
        s_tail = alpha_tail / (alpha_tail + beta_tail)

        return tomorrow_action, s_tomorrow, s_tail

    def anticipated_trajectory(self, state, action, environment):
        """Anticipated tomorrow preference and stickiness values for choosing `action` today."""
        interval = getattr(environment, "decision_interval", 1)
        if self.learn_stickiness:
            tomorrow_action, s_tomorrow, s_tail = self.simulate_tomorrow(
                state, action, environment
            )
        else:
            s_fixed = self.perceived_stickiness(environment)
            s_tomorrow = s_fixed
            s_tail = s_fixed
            tomorrow_action, _ = self.choose_action(state + interval, environment)

        transition = "stick" if tomorrow_action == action else "switch"
        return {
            "depth": self.soph_depth,
            "s_tomorrow": float(s_tomorrow),
            "s_tail": float(s_tail),
            "steps": [
                {
                    "day_offset": 1,
                    "preference": tomorrow_action,
                    "transition": transition,
                    "anticipated_stickiness_before": float(s_tomorrow),
                    "anticipated_stickiness_after": float(s_tail),
                }
            ],
        }
