# Learn the routing task one decision at a time

A model has read a quarterly statement. Should you trust the result, spend more on extraction or ask a person? In the Streamlit routing lab you make that choice. In code, a **policy** is the function that makes it.

## Play three episodes

Each document is one **episode**. The simulator generates a reference quarter, revenue, expenses and profit. It then simulates a model reading the page. The **observation** gives the policy the scan and layout flags, missing-field count, schema and balance checks, remaining calls, last read strategy, model spend and elapsed model time. The correct answers and any structural problem stay hidden until the episode ends.

| Seed | Try this in the lab | What to look for |
| --- | --- | --- |
| 5 | Targeted retry, then accept. Replay and send directly to review. | A negative first reward can lead to a high total return. |
| 3 | Change prompt, then use the stronger model. | An unsupported expense line survives both reads. Only review remains. |
| 7 | Accept the balanced result. Replay and try another strategy. | A plausible wrong quarter can pass arithmetic checks. |

These are repeatable examples, not evidence about real model performance. A new seed generates another document. Replaying one seed is useful for debugging. It does not increase the sample size.

## Work through seed 5

1. The first read costs $0.008 and takes 1.706 seconds. Expenses are missing, so the environment blocks acceptance.
2. A targeted retry recovers expenses of 2,798. It costs another $0.003 and takes 0.652 seconds. The totals now balance.
3. Acceptance ends the episode. Only now does the benchmark compare the output with the hidden reference.

Each step earns a **reward**. The **return** is the undiscounted sum of those rewards. Here the two rewards are −1.7858 and +10, giving **+8.2142**.

| Contribution | Calculation | Points |
| --- | --- | ---: |
| Extra request | 1 × −1 | −1 |
| Model cost | 1.1 cents × −0.5 | −0.55 |
| Model latency | 2.358 seconds × −0.1 | −0.2358 |
| Correct acceptance | One terminal outcome | +10 |

An incorrect acceptance earns −30 instead of +10. A review earns −5 and ends the episode without assuming the reviewer fixes anything. Direct review on seed 5 returns −5.5706 after the first read. Gymnasium's `reset()` has no reward, so the first decision pays for the initial read as well as any new call. Later steps pay only for new work.

## Exercise the environment in Python

Run this snippet in the repository's virtual environment. Replace `rules(obs)` with your own policy to try another strategy.

```python
from routing import ExtractionEnv, allowed
from simulate import rules

env = ExtractionEnv()
obs, info = env.reset(seed=5)
score = 0
while True:
    print(obs, [a.name for a in allowed(obs)])
    action = rules(obs)
    obs, reward, terminated, truncated, info = env.step(action)
    score += reward
    print(action.name, round(reward, 4), info["reward_parts"])
    if terminated or truncated:
        break
print(info["outcome"], round(score, 4))
```

- `reset` gives you a document after its first read. The budget includes that read and two optional calls. The last read still permits an accept or review decision.
- `step` applies an action and returns the next observation, reward, termination flags and diagnostics. The built-in budget is part of the task. Episodes end on acceptance or review and have no external time limit.
- `info["action_mask"]` marks valid actions in enum order. Missing or mistyped fields and failed reconciliation block acceptance. Targeted retry requires a visible problem. A masked action forces review and sets `blocked`. Unknown action IDs raise an error.
- `record` exports a finished episode in the benchmark format. The policy never receives labels, simulator fault flags or the seed. The lab displays extracted values so you can inspect them. The baseline uses just the observation.

## Compare decisions fairly

[simulate.py](simulate.py) starts both policies from identical first reads. **One pass** accepts a valid, balanced output and sends the rest to review. **Retry rules** considers the quality flags and previous attempt. It can target missing values, re-prompt on unfamiliar layouts or use a stronger model for blurry scans.

Compare correct accepts, incorrect accepts, reviews, model cost, latency and mean return together. The error rate among accepted documents divides wrong accepts by all accepts. If nothing was accepted, the rate is undefined. A lower rate can coexist with more mistakes when more documents are accepted.

## What is simulated

[synthetic.py](synthetic.py) generates four-field statements. Random faults include omissions, wrong types, unbalanced profit and wrong quarters. A hidden unsupported layout causes a persistent expense discrepancy. A targeted retry tries to repair the affected numbers. Re-prompting and upgrading read the whole page again and can introduce a new error.

| Read | Simulated USD | Base model time |
| --- | ---: | ---: |
| Initial | 0.008 | 1,500 ms |
| Targeted | 0.003 | 600 ms |
| Alternate prompt | 0.009 | 1,600 ms |
| Stronger model | 0.025 | 2,800 ms |

Each call adds 0–400 ms of simulated variation. No time is spent waiting. Human labor and review time are excluded from the model metrics. The review penalty is a preference expressed in points. Change [Rewards in routing.py](routing.py) to test different preferences. Validation rules are independent of those weights.

The error probabilities, costs and time distributions are hand-set. A policy could learn those assumptions. Before drawing conclusions about real extraction, collect independently labelled documents, measure actual attempts and test on unseen companies and templates. [Phase 2](Q_LEARNING.md) compares a learned policy with these fixed baselines on fresh synthetic seeds.
