# How can a retry with a negative reward be a good decision?

Start with **Watch an update** on the Q-learning page. The statement in [the routing lab](ROUTING.md) is missing expenses. A retry costs 1.7858 points. If it recovers the field and the agent accepts a correct result, the next decision earns 10. The return for that path is +8.2142. The agent has to learn which situations make that second reward likely.

## 1. Find the right row

[QTable in q_learning.py](q_learning.py) stores one number for each situation and action. $Q(s,a)$ estimates the future return from taking action $a$ in situation $s$ and pursuing the best available actions afterward. Its units are reward points. It can be negative or greater than one.

The table starts at zero. The five coordinates identifying a row are blur, unusual layout, validation result, remaining calls and last read strategy. The columns are accept, targeted retry, alternate prompt, upgrade and review. Each cell has a separate visit count.

For example, the first read on seed 5 maps to `(0, 0, MISSING, 2, 0)`. A second document with a different revenue figure and the same signals shares that row. Exact timing and cumulative cost affect rewards, but putting them in the row key would spread similar experiences over many rows. The remaining call budget affects which actions are legal, so it stays in the key.

The simulator keeps the correct answers and underlying fault private. These observations only partially describe the document. Seeds 1 and 13 have identical first-row keys. One is correct and the other has a wrong quarter. No decision based solely on that row can distinguish them.

## 2. Choose an action

In [train.py](train.py), the agent sees one observation at a time.

```python
action = agent.choose(obs, epsilon, rng)
next_obs, reward, terminated, truncated, info = env.step(action)
agent.update(obs, action, reward, next_obs, terminated)
obs = next_obs
```

This is the core of the loop. It repeats until the episode ends. The next observation comes from a simulated read. The environment uses its reference to score an acceptance. The learner receives the reward without receiving the reference.

- With probability $\epsilon$, sample a random legal action. This is **exploration**. A random draw can still pick the current favorite.
- Otherwise, pick a highest-valued legal action. This is **exploitation**. Training breaks ties randomly.
- The default exploration probability decreases linearly from 80% to 5%. The agent samples broadly early on and relies more on its table as experience accumulates.

## 3. Update one cell

For a nonterminal step, the sample target is

$$
y = r + \gamma\max_{b\in A(s')} Q(s', b).
$$

Here $r$ is the immediate reward, $s'$ is the next situation and $A(s')$ is the set of legal next actions. $\gamma$ controls how much future reward counts. The default of 1 gives full credit for future points. Episodes are short and time already has a price. For acceptance or review the episode ends, so $y=r$.

The **temporal-difference error** is the gap between the target and the current estimate. A positive gap raises the estimate and a negative gap lowers it.

$$
\delta = y - Q(s,a) \qquad Q(s,a) \leftarrow Q(s,a)+\alpha_n\delta.
$$

The implementation in `QTable.update` reads the old value and changes exactly one cell.

```python
target = reward + self.gamma * next_best
error = target - old
self.visits[cell] += 1
rate = min(self.alpha, 10.0 / int(self.visits[cell]))
new = old + rate * error
self.q[cell] = new
```

At the default $\alpha=0.2$, the first 50 visits to a cell each move it 20% of the way toward the target. The rate drops to 10% on visit 100. A rarely seen cell still gets larger updates. This schedule is a design choice.

The maximum uses only allowed actions. Otherwise a blocked action with an untouched zero could look better than every legal action with a negative score. Q-learning uses the best legal estimate even if exploration actually picks something else at the next step. This difference between how the agent behaves and what it learns is called **off-policy learning**.

## 4. Watch the reward move back one decision

For this exercise only, replay the same successful path on seed 5 three times with a fresh table, $\alpha=0.2$ and $\gamma=1$. On each pass, update the retry cell before updating the acceptance cell. The lesson uses the same update function as training.

| Update | Action | Immediate reward | Best future Q | Target | Old Q | New Q |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Retry | −1.7858 | 0 | −1.7858 | 0 | −0.3572 |
| 2 | Accept | +10 | 0 | +10 | 0 | +2.0000 |
| 3 | Retry | −1.7858 | 2 | +0.2142 | −0.3572 | −0.2429 |
| 4 | Accept | +10 | 0 | +10 | 2 | +3.6000 |
| 5 | Retry | −1.7858 | 3.6 | +1.8142 | −0.2429 | +0.1685 |
| 6 | Accept | +10 | 0 | +10 | 3.6 | +4.8800 |

At update 2, only the acceptance cell changes. On the next visit to the retry, the agent can use the new estimate of 2. By update 5 the retry estimate has become positive, even though the immediate price never changed.

Try setting $\gamma$ to zero. The future term disappears. Try $\alpha=1$ and $\gamma=1$ on this short example. At update 3 the estimate jumps all the way to +8.2142. In a noisy environment, giving a single outcome that much weight can also make estimates unstable.

## 5. Train and read the results

Run from the project directory after [installing dependencies](README.md).

```bash
python train.py --episodes 30000 --seed 42 --save routing-table.json
```

The default run makes 51,940 individual updates across 313 distinct state-action pairs. Three samples serve separate purposes.

| Sample | Document seeds | Purpose |
| --- | --- | --- |
| Training | 43,000,000–43,029,999 for seed 42 | Explore and update the table |
| Validation | 100,000–100,255 | Plot the greedy policy at checkpoints without updates |
| Test | 200,000–201,999 | Compare final policies on the same initial reads |

The training curve includes exploratory decisions. It can improve simply because exploration falls. The validation curve measures decisions without exploration on a fixed sample. The final agent uses the last table. There is no selection of the highest-scoring checkpoint. During evaluation the agent chooses the best legal action it has tried and falls back to review in a completely unseen state.

Open **Inspect decisions** and select seed 5. With default settings, the agent values targeted retry at 7.7793 after 558 updates. That estimate draws on many different documents. The actual return on this one is 8.2142. Inspect seed 13 for a case where the learned choice fails.

## 6. Change one assumption

Run `python train.py --gamma 0` to remove future credit from the target while keeping training and test seeds fixed. The evaluation reports the same undiscounted episode score for both runs.

| Training discount | Correct accepts | Wrong accepts | Reviews | Simulated model spend | Mean return |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 1,653 | 83 | 264 | $19.213 | 5.173 |
| 1 | 1,774 | 41 | 185 | $36.774 | 5.965 |

The default agent spends more to reduce mistakes. Over five separate training seeds, 42 through 46, the wrong-acceptance count ranged from 39 to 44 on the same 2,000 test documents. These runs test sensitivity to training randomness. They share one test sample and the same simulated assumptions.

The score depends on the penalty for incorrect acceptance, simulated error probabilities and model prices. Human review has a fixed points penalty with no labor or queue time measurement. Repeatedly tuning against the same test set would make that comparison optimistic. Use validation for tuning and reserve fresh documents for future claims. The [six-filing study](REAL_FILINGS.md) measures agreement on real financial figures. End-to-end savings remain unmeasured.
