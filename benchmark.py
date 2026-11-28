"""benchmark.py - compare agents on the SAME random solvable maps.  Usage: python benchmark.py [n_maps] [seed]
Writes benchmark.json, benchmark.md and benchmark.png.  Agents: logic (full), logic without risk-taking,
tabular Q-learning, and a random walk."""
import json, random, sys, time
import agent as logic_agent
import planner
import rl_agent
from mapgen import MemSim, random_solvable_map

logic_agent.logger.disabled = True


def run_logic(mines, file, risk=True, model_check=True):
    old_r, old_m = planner.RISK_MAX, planner.USE_MODEL_CHECK
    planner.RISK_MAX = old_r if risk else 0.0
    planner.USE_MODEL_CHECK = model_check
    try:
        sim = MemSim(mines, file)
        logic_agent.run(sim)
        return sim.summary()
    finally:
        planner.RISK_MAX, planner.USE_MODEL_CHECK = old_r, old_m


def run_random(mines, file, rng):
    sim = MemSim(mines, file)
    p = sim.reset()
    acts = [("MOVE", d) for d in "NESW"] + [("EXTRACT",)]
    while not p["mission_over"]:
        p = sim.step(rng.choice(acts))
    return sim.summary()


def run_benchmark(n=200, seed=123, progress=None):
    rng = random.Random(seed)
    maps = [random_solvable_map(rng) for _ in range(n)]
    try:
        q = rl_agent.load_q()
    except Exception:
        q = None
    agents = {"Logic agent (model checking + calculated risk)": lambda m, f, i: run_logic(m, f, True),
              "Logic agent, no risk-taking": lambda m, f, i: run_logic(m, f, False),
              "Logic agent, no model checking": lambda m, f, i: run_logic(m, f, False, False),
              "Random walk": lambda m, f, i: run_random(m, f, random.Random(i))}
    if q is not None:
        agents["Q-learning (RL)"] = lambda m, f, i: rl_agent.run_rl(MemSim(m, f), q, random.Random(i))
    out = {}
    for name, fn in agents.items():
        t0 = time.time()
        res = []
        for i, (m, f) in enumerate(maps):
            res.append(fn(m, f, i))
            if progress:
                progress(name, i + 1, n)
        ex = [r for r in res if r["file_extracted"]]
        score = [(25 if r["file_extracted"] else 0) + (8 if r["agent_alive"] else 0) + (7 * r["actions_left"] / 100 if r["file_extracted"] else 0) for r in res]
        out[name] = {"maps": n, "extracted_pct": 100 * len(ex) / n, "alive_pct": 100 * sum(r["agent_alive"] for r in res) / n,
                     "mean_actions_left_when_extracted": (sum(r["actions_left"] for r in ex) / len(ex)) if ex else 0.0,
                     "mission_score_of_40": round(sum(score) / n, 2), "seconds": round(time.time() - t0, 1)}
    return out


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 123
    res = run_benchmark(n, seed)
    json.dump(res, open("benchmark.json", "w"), indent=2)
    lines = ["# Benchmark on %d random solvable maps (seed %d)" % (n, seed), "",
             "| Agent | File extracted | Alive at end | Mean actions left (if extracted) | Mission score (max 40) |", "|---|---|---|---|---|"]
    for k, v in res.items():
        lines.append("| %s | %.1f%% | %.1f%% | %.1f | %.1f |" % (k, v["extracted_pct"], v["alive_pct"], v["mean_actions_left_when_extracted"], v["mission_score_of_40"]))
    lines += ["", "Mission score uses the briefing's per-map formula: 25 (extracted) + 8 (alive) + 7 x actions_left/100 (if extracted), scaled to 40."]
    open("benchmark.md", "w").write("\n".join(lines))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(res)
    fig, ax = plt.subplots(figsize=(8, 4))
    w = 0.38
    xs = range(len(names))
    ax.bar([x - w / 2 for x in xs], [res[k]["extracted_pct"] for k in names], w, label="File extracted %")
    ax.bar([x + w / 2 for x in xs], [res[k]["alive_pct"] for k in names], w, label="Alive %")
    ax.set_xticks(list(xs)); ax.set_xticklabels([k.replace(" (", "\n(") for k in names], fontsize=7)
    ax.set_ylim(0, 105); ax.legend(); ax.set_title("Agents on %d random maps" % n)
    plt.tight_layout(); plt.savefig("benchmark.png", dpi=120)
    print("\n".join(lines))
