"""
Sophisticated sticky agent with a fixed-depth recursive lookahead.

Subclass of SophStickyAgent. `depth` sets how many future choices today's agent
simulates after valuing its candidate action `a`:

  depth = 1  -> identical to SophStickyAgent (tomorrow is the only simulated choice,
                and it is picked by the 1-step chain valuation `_chain_values`).
  depth = d  -> simulate c_1..c_d. Each simulated self picks its action by valuing
                every option with its own deeper lookahead, down to depth 1, where
                the last simulated choice is picked by `_chain_values`.

Rollout after candidate `a` (seq = [a, c_1, ..., c_d]):
  - Each observation updates the hypothetical Beta belief (stick / switch vs last).
  - s_tomorrow = posterior mean after observing `a` vs last_action.
  - s_tail     = posterior mean after observing every simulated choice.

Valuation of `a` over today's horizon t = 0..H-1:
  - t <= d:  certain, value seq[t]   (V_hyp(a, 0), V_hyp(c_1, 1), ..., V_hyp(c_d, d))
  - t >  d:  p_t * V_hyp(c_d, t) + (1 - p_t) * V_hyp(other(c_d), t)
             where p_t = 1/2 * (1 + (2 * s_tail - 1)^(t - d)).

Greedy choice: argmax_a V(a) (inherited from StickyHypAgent).
The real belief is never mutated. When learn_stickiness is Off, or the horizon is
<= 1, delegates to the parent unchanged.
"""

from agents.soph_sticky_agent import SophStickyAgent


class SophDepthStickyAgent(SophStickyAgent):
    def __init__(self, *args, depth=1, **kwargs):
        super().__init__(*args, **kwargs)
        if depth < 1:
            raise ValueError(f"depth must be >= 1, got {depth}")
        self.depth = int(depth)

    # ----- recursive rollout -----

    def _rollout(self, state, action, environment, alpha, beta, last, horizon, levels):
        """Simulate `levels` future choices after `action` at `state`.

        Returns (seq, s_tomorrow, s_tail) with seq = [action, c_1, ..., c_levels].
        Reads the belief only; the (alpha, beta) passed in are never mutated.
        """
        interval = getattr(environment, "decision_interval", 1)

        # Today's candidate is recorded -> tomorrow's stickiness.
        alpha, beta = self._observe(alpha, beta, last, action)
        s_tomorrow = alpha / (alpha + beta)

        seq = [action]
        cur_state, cur_last = state, action
        leaf_horizon = max(horizon - 1, 1)
        for remaining in range(levels, 0, -1):
            next_state = cur_state + interval
            if remaining == 1:
                # Last simulated choice: naive 1-step chain valuation (no recursion).
                values = self._chain_values(
                    next_state, environment, alpha, beta, cur_last, leaf_horizon
                )
            else:
                # Earlier choice: each option valued by its own deeper lookahead.
                values = {
                    cand: sum(
                        ev
                        for _, ev in self._events(
                            next_state, cand, environment, alpha, beta,
                            cur_last, leaf_horizon, remaining - 1,
                        )
                    )
                    for cand in environment.get_actions(next_state)
                }
            next_action = max(values, key=values.get)
            # Predicted choice is recorded -> stickiness for later days.
            alpha, beta = self._observe(alpha, beta, cur_last, next_action)
            seq.append(next_action)
            cur_state, cur_last = next_state, next_action

        s_tail = alpha / (alpha + beta)
        return seq, s_tomorrow, s_tail

    def _events(self, state, action, environment, alpha, beta, last, horizon, levels):
        """(t, expected_day_value) pairs for `action` at `state` after `levels` simulated choices."""
        seq, _, s_tail = self._rollout(
            state, action, environment, alpha, beta, last, horizon, levels
        )
        events = [
            (t, self.day_value(state, seq[t], environment, t))
            for t in range(min(len(seq), horizon))
        ]

        anchor = seq[-1]
        other = self._other_action(anchor, environment, state)
        k = len(seq) - 1  # index of the last simulated choice
        for t in range(len(seq), horizon):
            p = 0.5 * (1 + (2 * s_tail - 1) ** (t - k))
            expected = (
                p * self.day_value(state, anchor, environment, t)
                + (1 - p) * self.day_value(state, other, environment, t)
            )
            events.append((t, expected))
        return events

    # ----- public interface (matches SophStickyAgent) -----

    def simulate_tomorrow(self, state, action, environment):
        """(tomorrow_action, s_tomorrow, s_tail) for choosing `action` today.

        Reads the belief only; never mutates environment.beta_belief.
        """
        belief = environment.beta_belief
        last = self._last_action(environment)
        horizon = self.get_horizon(state, environment)
        seq, s_tomorrow, s_tail = self._rollout(
            state, action, environment, belief.alpha, belief.beta, last, horizon, self.depth
        )
        return seq[1], s_tomorrow, s_tail

    def anticipated_trajectory(self, state, action, environment):
        """Anticipated future preferences and stickiness values over `self.depth` days."""
        belief = environment.beta_belief
        last = self._last_action(environment)
        horizon = self.get_horizon(state, environment)
        interval = getattr(environment, "decision_interval", 1)

        if self.learn_stickiness:
            seq, s_tomorrow, s_tail = self._rollout(
                state, action, environment, belief.alpha, belief.beta, last, horizon, self.depth
            )
            alpha, beta = self._observe(belief.alpha, belief.beta, last, action)
            steps = []
            prev_action = action
            for k in range(1, len(seq)):
                s_before = alpha / (alpha + beta)
                pref = seq[k]
                transition = "stick" if pref == prev_action else "switch"
                alpha, beta = self._observe(alpha, beta, prev_action, pref)
                s_after = alpha / (alpha + beta)
                steps.append(
                    {
                        "day_offset": k,
                        "preference": pref,
                        "transition": transition,
                        "anticipated_stickiness_before": float(s_before),
                        "anticipated_stickiness_after": float(s_after),
                    }
                )
                prev_action = pref
        else:
            s_fixed = self.perceived_stickiness(environment)
            s_tomorrow = s_fixed
            s_tail = s_fixed
            steps = []
            prev_action = action
            for k in range(1, self.depth + 1):
                pref, _ = self.choose_action(state + k * interval, environment)
                transition = "stick" if pref == prev_action else "switch"
                steps.append(
                    {
                        "day_offset": k,
                        "preference": pref,
                        "transition": transition,
                        "anticipated_stickiness_before": float(s_fixed),
                        "anticipated_stickiness_after": float(s_fixed),
                    }
                )
                prev_action = pref

        return {
            "depth": self.depth,
            "s_tomorrow": float(s_tomorrow),
            "s_tail": float(s_tail),
            "steps": steps,
        }

    def choice_horizon(self, state, action, environment):
        """(t, expected_day_value) pairs for `action` under the depth-`self.depth` procedure."""
        horizon = self.get_horizon(state, environment)
        if not self.learn_stickiness or horizon <= 1:
            return super().choice_horizon(state, action, environment)

        belief = environment.beta_belief
        last = self._last_action(environment)
        return self._events(
            state, action, environment, belief.alpha, belief.beta, last, horizon, self.depth
        )
