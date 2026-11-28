"""Soundness tests for inference.py: every 'proven' cell must agree with the hidden ground truth."""
import os, random, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from sim import MP, neighbours
from kb import KnowledgeBase
from inference import BeliefModel
from mapgen import MemSim, random_solvable_map


def walk_and_check(seed, steps=45):
    """Random walk over truly safe cells, feeding percepts; check all proofs against the truth after each step."""
    rng = random.Random(seed)
    mines, file = random_solvable_map(rng)
    sim = MemSim(mines, file)
    kb, bm = KnowledgeBase(), BeliefModel()
    percept = sim.reset()
    proofs = 0
    for _ in range(steps):
        kb.tell(percept)
        bm.tell(percept)
        b = bm.analyse(kb.safe, kb.proved_mines)
        if b:
            assert not (b.safe & set(mines)), "unsound: proved a mine cell safe (seed %d)" % seed
            assert b.mines <= set(mines), "unsound: proved a safe cell a mine (seed %d)" % seed
            proofs += len(b.safe - kb.safe) + len(b.mines)
            kb.safe |= b.safe
            kb.proved_mines |= b.mines
        assert not (kb.safe & set(mines)), "KB safe set contains a mine (seed %d)" % seed
        options = [n for n in neighbours(percept["pos"]) if n not in mines]
        percept = sim.step(("MOVE", {(1, 0): "N", (-1, 0): "S", (0, 1): "E", (0, -1): "W"}[(lambda a, b: (a[0] - b[0], a[1] - b[1]))(rng.choice(options), percept["pos"])]))
    return proofs


def test_soundness_many_random_walks():
    total = sum(walk_and_check(seed) for seed in range(300))
    print("new proofs checked against ground truth:", total)


def test_tremor_clause_forces_the_last_neighbour_to_be_a_mine():
    bm = BeliefModel()
    # tremor at (3,3); neighbours (4,3),(2,3),(3,2) known safe -> (3,4) must be the mine
    bm.tell({"pos": (3, 3), "tremor": True, "agent_alive": True})
    safe = {MP, (1, 2), (2, 1), (3, 3), (4, 3), (2, 3), (3, 2)}
    b = bm.analyse(safe, set())
    assert (3, 4) in b.mines


def test_mine_cap_clears_everything_else():
    bm = BeliefModel()
    mines = {(5, 5), (6, 6), (7, 7), (8, 8), (4, 8)}
    safe = {MP, (1, 2), (2, 1)}
    b = bm.analyse(safe, mines)
    assert b is not None and (3, 3) in b.safe


if __name__ == "__main__":
    test_soundness_many_random_walks(); test_tremor_clause_forces_the_last_neighbour_to_be_a_mine(); test_mine_cap_clears_everything_else()
    print("test_inference: OK")
