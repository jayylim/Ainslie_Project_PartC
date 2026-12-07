# Sophisticated Deterministic Sticky Agent — Computation Flow

## 1. Base sticky agent (`StickyHypAgent`)

`StickyHypAgent` is a hyperbolic discounter with sticky foresight. It does **not** simulate tomorrow's decision.

When `learn_stickiness=False`, use perceived_s (the specified value for believed stickiness)
When `learn_stickiness=True` set _s_ to be the current posterior mean of the beta distribution:
\(\alpha / (\alpha + \beta)\)

\(s\) is used for the **entire** planning horizon. Each choice updates the belief for subsequent days (when learning is on), but when valuing today's candidates the agent treats foresight stickiness as fixed.

### Valuation of a candidate action \(a\)

For each day offset \(t = 0, \ldots, H-1\):

\[
p_t = \tfrac{1}{2}\big(1 + (2s - 1)^t\big)
\]

\[
EV_t(a) = p_t \cdot V_{\mathrm{hyp}}(a, t) + (1 - p_t) \cdot V_{\mathrm{hyp}}(\bar a, t)
\]

\[
V(a) = \sum_{t=0}^{H-1} EV_t(a)
\]

Then choose \(a^* = \arg\max_a V(a)\).

### What this represents

- \(p_t\) is the probability of still being on today's action after \(t\) sticky transitions.
- Belief learning (if on) only happens after a real step; it does not enter as a hypothetical update inside today's valuation.

---

## 2. Sophisticated deterministic agent (`SophDeterministicAgent`)

`SophDeterministicAgent` subclasses `StickyHypAgent` and overrides `choice_horizon`. Before valuing today's candidate \(a\), it **anticipates tomorrow's choice** under the stickiness that today's choice would produce.

### Design rule: stickiness updates are cut off after the moment of update

A change in stickiness is applied at a specific moment and then held fixed until the next explicit update:

1. **Day 1 choice \(a\)** updates stickiness → \(s_{\mathrm{tomorrow}}\) (the belief Day 2 starts with).
2. **Day 2** values **each** option with that same shared \(s_{\mathrm{tomorrow}}\) (naive sticky valuation; no further recursion).
3. **Day 2 decision \(c\)** is the argmax of those values.
4. **Day 2 choice \(c\)** updates stickiness again → \(s_{\mathrm{tail}}\).
5. **Day 3 onward** uses \(s_{\mathrm{tail}}\) only. No further simulated decision and no further stickiness update inside today's plan.

So foresight is: *two hypothetical stickiness updates, one simulated decision.

The real `environment.beta_belief` is never mutated during planning.

---

### ++Step-by-step computation for one candidate \(a\) today++

Notation:

- \(L\) = `last_action` (previous day's realized action)
- \((\alpha, \beta)\) = current Beta counts
- \(H\) = planning horizon (number of decision nodes from today)
- \(\mathrm{obs}((\alpha,\beta), x \to y)\): if \(y = x\), \(\alpha \leftarrow \alpha+1\) (stick); else \(\beta \leftarrow \beta+1\) (switch)

### Step A — Record the effect of today's candidate (the change in stickiness from Day 1 to Day 2)

```text
(α_tom, β_tom) = obs((α, β), L → a)
s_tomorrow(a) = α_tom / (α_tom + β_tom)
```

This is the stickiness **after** Day 1's choice; the belief Day 2 holds at the start of its decision.

### Step B — From Day 2's perspective, value each option \(b\) with the believed stickiness \(s_{\mathrm{tomorrow}}\)

Tomorrow is simulated as a **naive** `StickyHypAgent` with:

- `perceived_s = s_tomorrow(a)`
- `learn_stickiness = False`

So every option \(b\) is valued with the **same** stickiness \(s_{\mathrm{tomorrow}}\). Day 2 does not re-update the belief for each candidate before valuing it.

For each \(b\), over tomorrow's remaining horizon (same sticky closed form as the base agent):

\[
q_t = \tfrac{1}{2}\big(1 + (2 s_{\mathrm{tomorrow}} - 1)^t\big)
\]

\[
V_{\mathrm{tom}}(b) =
\sum_{t}
\Big[
  q_t V_{\mathrm{hyp}}(b, t)
  + (1 - q_t) V_{\mathrm{hyp}}(\bar b, t)
\Big]
\]

Today's stick/switch is already priced in: if Day 1 switched, \(s_{\mathrm{tomorrow}}\) is lower, and that lower value is used for **both** Day 2 options.

### Step C — Day 2 preference

\[
c(a) = \arg\max_b V_{\mathrm{tom}}(b)
\]

This is the only simulated future decision (`tomorrow_agent.choose_action`).

### Step D — Record Day 2's choice (Day 3 onward stickiness)

```text
(α_tail, β_tail) = obs((α_tom, β_tom), a → c(a))
s_tail(a) = α_tail / (α_tail + β_tail)
```

Stickiness change from Day 2 is cut off here: \(s_{\mathrm{tail}}\) governs Day 3 onward. No further choice is simulated to update it again.

### Step E — Value today's candidate \(a\)

\[
\begin{aligned}
t = 0:&\quad V_{\mathrm{hyp}}(a, 0)
&&\text{(Day 1 certain)} \\
t = 1:&\quad V_{\mathrm{hyp}}(c(a), 1)
&&\text{(Day 2 predicted choice, certain)} \\
t \ge 2:&\quad
p_t V_{\mathrm{hyp}}(c(a), t) + (1-p_t) V_{\mathrm{hyp}}(\overline{c(a)}, t)
&&\text{(Day 3+ under } s_{\mathrm{tail}}\text{)}
\end{aligned}
\]

with

\[
p_t = \tfrac{1}{2}\big(1 + (2 s_{\mathrm{tail}} - 1)^{t-1}\big).
\]

\[
V(a) = V_{\mathrm{hyp}}(a,0) + V_{\mathrm{hyp}}(c(a),1)
+ \sum_{t=2}^{H-1}
\Big[
  p_t V_{\mathrm{hyp}}(c(a), t)
  + (1-p_t) V_{\mathrm{hyp}}(\overline{c(a)}, t)
\Big]
\]

### Step F — Choose today

\[
a^* = \arg\max_a V(a)
\]

(inherited greedy policy from `StickyHypAgent.choose_action`).

---

## 4. Stickiness timeline (shared path)

| Moment | What happens to stickiness | What it governs |
|---|---|---|
| Before Day 1 | Current belief \(s = \alpha/(\alpha+\beta)\) | Starting counts only |
| After Day 1 choice \(a\) | Update → \(s_{\mathrm{tomorrow}}\) | Shared foresight \(s\) for valuing **all** Day 2 options |
| Day 2 decision | Choose \(c(a)\) under that shared \(s_{\mathrm{tomorrow}}\) | Only simulated future preference |
| After Day 2 choice \(c\) | Update → \(s_{\mathrm{tail}}\) | Day 3 onward Markov mixture |
| Day 3+ | No further update inside the plan | Hold \(s_{\mathrm{tail}}\) fixed |

```text
Day 1 choice (a or a')
        |
        v
update belief  →  s_tomorrow
        |
        v
Day 2 choice (c)   [each option b or b' valued with s_tomorrow; c = argmax]
        |
        v
update belief  →  s_tail
        |
        v
Day 3 onward   [all subsequent options/states weighted under s_tail; no further update]
```
---

## 5. Comparison: base sticky vs soph deterministic

| | `StickyHypAgent` | `SophDeterministicAgent` |
|---|---|---|
| Foresight \(s\) | One value for all \(t\) | Stage-wise: \(s_{\mathrm{tomorrow}}\) on Day 2, then \(s_{\mathrm{tail}}\) for Day 3+ |
| Simulates tomorrow's choice? | No | Yes (one step) |
| Hypothetical belief updates inside valuation? | No | Yes: after \(a\), then after \(c(a)\) |
| Day 2 option valuation | n/a | Shared \(s_{\mathrm{tomorrow}}\) for every option |
| \(t = 0\) term | Sticky mix under current \(s\) (with \(p_0 = 1\), so just \(a\)) | Certain \(a\) |
| \(t = 1\) term | Sticky mix under current \(s\) | Certain predicted \(c(a)\) |
| \(t \ge 2\) | Sticky mix under current \(s\), anchored at today's \(a\) | Sticky mix under \(s_{\mathrm{tail}}\), anchored at \(c(a)\) |
| Recursion depth | 0 future decisions | 1 future decision; Day 2 itself is a naive sticky agent |
| Mutates real Beta belief while planning? | No | No |

When `learn_stickiness=False` or horizon \(\le 1\), `SophDeterministicAgent` delegates to `StickyHypAgent` unchanged.

---

## 6. Call chain in code

```text
choose_action(state, env)                       # StickyHypAgent
  └─ evaluate_action / aggregate_value
       └─ choice_horizon(state, a, env)         # SophDeterministicAgent override
            └─ simulate_tomorrow(state, a, env)
                 ├─ obs(L → a)                  → s_tomorrow
                 ├─ StickyHypAgent(perceived_s=s_tomorrow,
                 │                 learn_stickiness=False)
                 │      .choose_action(...)     → c
                 └─ obs(a → c)                  → s_tail
            └─ assemble (t=0, t=1, t≥2) events under s_tail
```

Reporting helper (UI / demos):

- `anticipated_trajectory` — predicted Day 2 preference, \(s_{\mathrm{tomorrow}}\), and \(s_{\mathrm{tail}}\)

---

## 7. What the visual demo does (`soph_sticky_step.py`)

The demo is a stepped walkthrough of `SophDeterministicAgent` on a `StickyTimelineEnvironment`:

1. Build env + Beta belief from `main.sticky_env_params` / `agents/agent_configs.py`.
2. Each click / keypress:
   - Calls `agent.choose_action` (runs the flow above).
   - Draws SS/LL hyperbolic sails and sticky aggregate values at \(t=0\).
   - Draws the Beta posterior panel (current \(\alpha, \beta\), sticks/switches).
   - Prints Table 1 (pure hyperbolic day values) and Table 2 (soph horizon events).
   - Shows anticipated next stickiness and anticipated next choice (from `simulate_tomorrow` / `anticipate_next_step`).
   - Steps the environment with the chosen intent (intent is always realized).
3. After the step, the **real** Beta belief updates from whether the agent stuck or switched vs the previous action.

The left panel shows how Day 1 values look under the soph plan; the right panel shows the belief that will feed the next day's planning. Anticipated \(s_{\mathrm{tomorrow}}\) / next preference are forecasts only until the step is taken.

---

## 8. Psychological reading (compact)

| Component | What the agent is doing |
|---|---|
| Update after Day 1 | "If I do \(a\) now, my persistence becomes \(s_{\mathrm{tomorrow}}\)." |
| Day 2 valuation | "Tomorrow judges every option with that updated self-image." |
| Fix \(c(a)\) | "Tomorrow will pick its own best option; I do not control that choice." |
| Update after Day 2 | "Once tomorrow acts, persistence for later days is \(s_{\mathrm{tail}}\)." |
| Hold \(s_{\mathrm{tail}}\) for Day 3+ | Stop anticipating further belief updates inside this plan. |

Compared with the base sticky agent: the base agent prices the future with today's stickiness alone; the soph deterministic agent prices today's option as a **plan** that depends on what it thinks Day 2 will choose under \(s_{\mathrm{tomorrow}}\), then cuts off later foresight at \(s_{\mathrm{tail}}\).
