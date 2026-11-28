"""End-to-end test: the real agent on random solvable maps. Checks robustness, budget, speed and success rate."""
import os, random, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import agent
from mapgen import MemSim, random_solvable_map

agent.logger.disabled = True        # keep trace.log clean


def run_many(n=100, seed=1):
    rng = random.Random(seed)
    res, worst = [], 0.0
    for _ in range(n):
        mines, file = random_solvable_map(rng)
        sim = MemSim(mines, file)
        t0 = time.time()
        agent.run(sim)
        worst = max(worst, time.time() - t0)
        s = sim.summary()
        assert s["actions_used"] <= 100, "budget exceeded"
        res.append(s)
    return res, worst


def test_agent_on_random_maps():
    res, worst = run_many(100)
    extracted = sum(r["file_extracted"] for r in res) / len(res)
    alive = sum(r["agent_alive"] for r in res) / len(res)
    print("extracted %.0f%%  alive %.0f%%  slowest map %.2fs" % (extracted * 100, alive * 100, worst))
    assert worst < 30, "a map took longer than the 30 s limit"
    assert alive >= 0.85, "agent dies too often"
    assert extracted >= 0.70, "agent extracts too rarely"


if __name__ == "__main__":
    test_agent_on_random_maps(); print("test_random_maps: OK")
