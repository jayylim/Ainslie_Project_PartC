"""
A sophisticated sticky agent that anticipates tomorrow's choice before valuing today's.

Subclass of StickyHypAgent. When valuing an option `a` today:

1. Record `a` in a hypothetical copy of the Beta belief (stick if a == last_action,
   switch otherwise). This gives tomorrow's stickiness s_tomorrow(a).
2. Predict tomorrow's choice c(a) from tomorrow's seat. Tomorrow values each option
   with a 1-step chain valuation under the belief after `a`, with last_action = a,
   and takes the argmax. Tomorrow's choice is not simulated any further.
3. Record c(a) in the hypothetical belief (stick if c == a, switch otherwise).
   This gives s_tail(a), the stickiness for day 2 onward.
4. Value `a` over the horizon:
       t = 0:  V_hyp(a, 0)                                  (today's candidate, certain)
       t = 1:  V_hyp(c, 1)                                  (tomorrow's predicted choice, certain)
       t >= 2: p_t * V_hyp(c, t) + (1 - p_t) * V_hyp(other(c), t)
               where p_t = 1/2 * (1 + (2 * s_tail - 1)^(t - 1)).
5. Greedy choice: argmax_a V(a) (inherited from StickyHypAgent).

Anticipation depth: two stickiness updates (today's and tomorrow's observation)
but only one simulated decision (tomorrow's). The real belief is never mutated.
When learn_stickiness is Off, delegates to StickyHypAgent.
Short vision has no stickiness, so it delegates to the parent unchanged.
"""

from agents.sticky_agent import StickyHypAgent


class SophStickyAgent(StickyHypAgent):
    # ----- helpers -----

    @staticmethod
    def _last_action(environment):
        if not hasattr(environment, "last_action"):
            raise ValueError(
                "SophStickyAgent requires environment.last_action "
                "(not available on single-decision views of multi-decision envs)"
            )
        return environment.last_action

    @staticmethod
    def _observe(alpha, beta, last, action):
        """Beta counts after one stick/switch observation of `action` relative to `last`.

        With no previous action there is no label, so the counts are unchanged.
        """
        if last is None:
            return alpha, beta
        stuck = 1 if action == last else 0
        return alpha + stuck, beta + (1 - stuck)

    @staticmethod
    def anticipated_weights(horizon, s):
        """q_t for t = 0..horizon-1 with stickiness `s` on every transition."""
        q = [1.0]
        for _ in range(1, horizon):
            q.append(q[-1] * s + (1 - q[-1]) * (1 - s))
        return q

    # ----- anticipation -----

    def anticipated_stickiness(self, environment, action):
        """s2(action): posterior mean after one hypothetical observation of `action`.

        Reads the belief only; never calls beta_belief.update().
        """
        s1 = self.perceived_stickiness(environment)
        if not self.learn_stickiness:
            return s1

        last = self._last_action(environment)
        belief = environment.beta_belief
        alpha, beta = self._observe(belief.alpha, belief.beta, last, action)
        return alpha / (alpha + beta)

    def _chain_values(self, state, environment, alpha, beta, last, horizon):
        """1-step chain valuation of each option at `state` under the given belief.

        Each option uses its own s2 (belief after that option vs `last`).
        Tomorrow's choice is not simulated here, so this does not recurse.
        """
        values = {}
        for action in environment.get_actions(state):
            other = self._other_action(action, environment, state)
            a_alpha, a_beta = self._observe(alpha, beta, last, action)
            s2 = a_alpha / (a_alpha + a_beta)
            q = self.anticipated_weights(horizon, s2)
            values[action] = sum(
                q[t] * self.day_value(state, action, environment, t)
                + (1 - q[t]) * self.day_value(state, other, environment, t)
                for t in range(horizon)
            )
        return values

    def simulate_tomorrow(self, state, action, environment):
        """(tomorrow_action, s_tomorrow, s_tail) for choosing `action` today.

        Reads the belief only; never mutates environment.beta_belief.
        """
        belief = environment.beta_belief
        last = self._last_action(environment)
        horizon = self.get_horizon(state, environment)
        interval = getattr(environment, "decision_interval", 1)

        # Step 1: today's candidate is recorded -> tomorrow's stickiness.
        alpha_1, beta_1 = self._observe(belief.alpha, belief.beta, last, action)
        s_tomorrow = alpha_1 / (alpha_1 + beta_1)

        # Step 2: tomorrow's choice from tomorrow's seat (last action = action).
        values = self._chain_values(
            state + interval, environment, alpha_1, beta_1, action, max(horizon - 1, 1)
        )
        tomorrow_action = max(values, key=values.get)

        # Step 3: tomorrow's predicted choice is recorded -> stickiness for day 2 onward.
        alpha_2, beta_2 = self._observe(alpha_1, beta_1, action, tomorrow_action)
        s_tail = alpha_2 / (alpha_2 + beta_2)

        return tomorrow_action, s_tomorrow, s_tail

    def anticipated_trajectory(self, state, action, environment):
        """Anticipated future preference(s) and stickiness values for choosing `action` today."""
        belief = environment.beta_belief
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
            "depth": 1,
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

    # ----- valuation -----

    def choice_horizon(self, state, action, environment):
        """(t, expected_day_value) pairs for `action` under the one-day procedure."""
        horizon = self.get_horizon(state, environment)
        if not self.learn_stickiness or horizon <= 1:
            return super().choice_horizon(state, action, environment)

        tomorrow_action, _, s_tail = self.simulate_tomorrow(state, action, environment)
        other_tomorrow = self._other_action(tomorrow_action, environment, state)

        events = [
            (0, self.day_value(state, action, environment, 0)),
            (1, self.day_value(state, tomorrow_action, environment, 1)),
        ]
        for t in range(2, horizon):
            p = 0.5 * (1 + (2 * s_tail - 1) ** (t - 1))
            expected = (
                p * self.day_value(state, tomorrow_action, environment, t)
                + (1 - p) * self.day_value(state, other_tomorrow, environment, t)
            )
            events.append((t, expected))
        return events
