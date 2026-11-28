"""export_replay.py - READ-ONLY helper. Runs your agent and records every step into replay.json for the
animation page (index.html). It changes none of your files and leaves trace.log alone.
Usage:  python export_replay.py                         -> map_A, map_B, random_4, random_9
        python export_replay.py map_A random:4          -> only these (random:SEED makes a random solvable map)"""
import json, random, sys
from sim import Sim
import agent as agent_mod
from kb import KnowledgeBase
from mapgen import MemSim, random_solvable_map

agent_mod.logger.disabled = True


def record(sim):
    kb = KnowledgeBase()
    steps = []
    orig_reset, orig_step = sim.reset, sim.step

    def snap(percept, action):
        kb.tell(percept)
        info = kb.ask()
        steps.append({
            "pos": list(percept["pos"]), "tremor": percept["tremor"], "signal": percept["signal"],
            "result": percept["last_result"], "action": list(action) if action else None,
            "has_file": percept["has_file"], "alive": percept["agent_alive"], "left": percept["actions_left"],
            "safe": sorted(list(c) for c in info["proven_safe"]),
            "cands": sorted(list(c) for c in info["file_candidates"]),
        })

    def reset():
        kb.__init__(); steps.clear()
        pc = orig_reset(); snap(pc, None); return pc

    def step(action):
        pc = orig_step(action); snap(pc, action); return pc

    sim.reset, sim.step = reset, step
    agent_mod.run(sim)
    return {"mines": sorted(list(m) for m in sim._mines), "file": list(sim._file), "summary": sim.summary(), "steps": steps}


def build(name):
    if name.startswith("random:"):
        seed = int(name.split(":")[1])
        mines, file = random_solvable_map(random.Random(seed))
        return "random_%d" % seed, MemSim(mines, file)
    return name, Sim.practice(name)


if __name__ == "__main__":
    names = sys.argv[1:] or ["map_A", "map_B", "random:4", "random:9"]
    out = {}
    for n in names:
        key, sim = build(n)
        out[key] = record(sim)
        print(key, out[key]["summary"])
    json.dump(out, open("replay.json", "w"), separators=(",", ":"))
