"""rl_agent.py - tabular Q-learning baseline for comparison with the logic agent.

The RL agent sees ONLY the percept plus which of its 4 neighbours it has already visited. It cannot remember where
mines were on other maps (they move every episode), so it can only learn general habits such as 'avoid stepping
towards a tremor'. That is exactly the point of the comparison: reasoning on proofs vs learning from reward.
Train:  python rl_agent.py train [episodes]        Uses:  run_rl(sim, q)"""
import os, pickle, random, sys
from collections import defaultdict
from sim import MP, SIZE
from mapgen import MemSim, random_solvable_map

ACTIONS = [("MOVE", "N"), ("MOVE", "E"), ("MOVE", "S"), ("MOVE", "W"), ("EXTRACT",)]
DELTA = {"N": (1, 0), "E": (0, 1), "S": (-1, 0), "W": (0, -1)}
SIG = {"NONE": 0, "WEAK": 1, "STRONG": 2}
MODEL_PATH = os.path.join("models", "q_table.pkl")


def state_of(p, visited):
    r, c = p["pos"]
    bits = 0
    for i, d in enumerate("NESW"):
        n = (r + DELTA[d][0], c + DELTA[d][1])
        off = not (1 <= n[0] <= SIZE and 1 <= n[1] <= SIZE)
        bits |= int(off or n in visited) << i
    return (r, c, int(p["has_file"]), int(p["tremor"]), SIG[p["signal"]], bits)


def reward_of(result, new_cell):
    return {"MINE": -50.0, "FOUND_FILE": 30.0, "EXTRACTED": 100.0, "BLOCKED": -2.0,
            "NOT_AT_MP": -2.0, "NO_FILE": -2.0}.get(result, 0.5 if new_cell else -1.0)


def best_action(qs, rng):
    m = max(qs)
    return rng.choice([i for i, v in enumerate(qs) if v == m])


def run_rl(sim, q, rng=None, eps=0.0, alpha=0.2, gamma=0.97, learn=False):
    rng = rng or random.Random(0)
    p = sim.reset()
    visited = {MP}
    while not p["mission_over"]:
        s = state_of(p, visited)
        qs = q[s]
        a = rng.randrange(len(ACTIONS)) if rng.random() < eps else best_action(qs, rng)
        p2 = sim.step(ACTIONS[a])
        new_cell = tuple(p2["pos"]) not in visited
        visited.add(tuple(p2["pos"]))
        if learn:
            r = reward_of(p2["last_result"], new_cell)
            target = r if p2["mission_over"] else r + gamma * max(q[state_of(p2, visited)])
            qs[a] += alpha * (target - qs[a])
        p = p2
    return sim.summary()


def new_q():
    return defaultdict(lambda: [0.0] * len(ACTIONS))


def train(episodes=30000, seed=0):
    rng = random.Random(seed)
    q = new_q()
    for ep in range(episodes):
        mines, file = random_solvable_map(rng)
        eps = max(0.05, 1.0 - ep / (0.7 * episodes))
        run_rl(MemSim(mines, file), q, rng, eps=eps, learn=True)
        if (ep + 1) % 5000 == 0:
            print("episode", ep + 1, "states", len(q), flush=True)
    os.makedirs("models", exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(dict(q), f)
    return q


def load_q():
    q = new_q()
    with open(MODEL_PATH, "rb") as f:
        q.update(pickle.load(f))
    return q


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "train":
        train(int(sys.argv[2]) if len(sys.argv) > 2 else 30000)
