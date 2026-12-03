"""
Sophisticated sticky agent (Option 1: deterministic 1-day lookahead).

Subclass of StickyHypAgent. When evaluating a candidate action `action` today:

1. Hypothetically update the Beta belief with `action` (relative to `last_action`)
   to get tomorrow's stickiness `s_tomorrow`. The real belief is never mutated.
2. Simulate tomorrow's greedy choice `tomorrow_action` under `s_tomorrow`
   (using a naive StickyHypAgent with fixed perceived_s = s_tomorrow).
3. Hypothetically update the Beta belief once more using whether
   `tomorrow_action == action` to get `s_tail` for day 2 onward.
4. Value `action` over the horizon:
     t = 0:  V_hyp(action, 0)                      (today's candidate, certain)
     t = 1:  V_hyp(tomorrow_action, 1)             (tomorrow's simulated choice, certain)
     t >= 2: p_{t-1} * V_hyp(tomorrow_action, t)
           + (1 - p_{t-1}) * V_hyp(other(tomorrow_action), t)
             where p_{t-1} = 1/2 * (1 + (2 * s_tail - 1)^(t - 1)).

When `learn_stickiness` is Off (or horizon <= 1), delegates to StickyHypAgent.
Short vision has no stickiness, so it delegates to StickyHypAgent unchanged.
"""

from agents.sticky_agent import StickyHypAgent


class SophDeterministicAgent(StickyHypAgent):
    @staticmethod
    def _last_action(environment):
        if not hasattr(environment, "last_action"):
            raise ValueError(
                "SophDeterministicAgent requires environment.last_action "
                "(not available on single-decision views of multi-decision envs)"
            )
        return environment.last_action

    def simulate_tomorrow(self, state, action, environment):
        """Return (tomorrow_action, s_tomorrow, s_tail) for choosing `action` today.

        Reads the belief only; never mutates environment.beta_belief.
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

    def choice_horizon(self, state, action, environment):
        """(t, expected_day_value) pairs with deterministic Day 1 and sticky Day 2+."""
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
