# Benchmark on 200 random solvable maps (seed 123)

| Agent | File extracted | Alive at end | Mean actions left (if extracted) | Mission score (max 40) |
|---|---|---|---|---|
| Logic agent (model checking + calculated risk) | 98.0% | 99.5% | 65.4 | 37.0 |
| Logic agent, no risk-taking | 90.0% | 100.0% | 66.5 | 34.7 |
| Logic agent, no model checking | 87.5% | 100.0% | 67.5 | 34.0 |
| Random walk | 2.0% | 18.5% | 61.2 | 2.1 |
| Q-learning (RL) | 37.5% | 97.5% | 80.0 | 19.3 |

Mission score uses the briefing's per-map formula: 25 (extracted) + 8 (alive) + 7 x actions_left/100 (if extracted), scaled to 40.