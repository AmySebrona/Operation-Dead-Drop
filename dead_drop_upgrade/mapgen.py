"""mapgen.py - random map generator and an in-memory Sim (no files needed). Does NOT modify sim.py."""
import random
from collections import deque
from sim import Sim, MP, SIZE, neighbours

CLEAR = {MP, (1, 2), (2, 1)}


class MemSim(Sim):
    """A Sim built from (mines, file) in memory. Same rules and API as sim.Sim."""
    def __init__(self, mines, file, actions=100, name="random"):
        self.name = name
        self._mines = {tuple(m) for m in mines}
        self._file = tuple(file)
        self._budget = actions
        self._map_dir = ""
        self._data_dir = ""
        self._reset_state()


def random_map(rng=None, n_mines=None):
    """3-5 mines (never on MP or its two neighbours) and one file on another cell."""
    rng = rng or random.Random()
    k = n_mines or rng.randint(3, 5)
    mine_cells = [(r, c) for r in range(1, SIZE + 1) for c in range(1, SIZE + 1) if (r, c) not in CLEAR]
    mines = rng.sample(mine_cells, k)
    file_cells = [(r, c) for r in range(1, SIZE + 1) for c in range(1, SIZE + 1) if (r, c) != MP and (r, c) not in mines]
    return sorted(mines), rng.choice(file_cells)


def solvable(mines, file):
    """True if the file can be reached from MP without stepping on a mine."""
    mines = set(mines)
    seen, q = {MP}, deque([MP])
    while q:
        cur = q.popleft()
        if cur == file:
            return True
        for nb in neighbours(cur):
            if nb not in mines and nb not in seen:
                seen.add(nb)
                q.append(nb)
    return False


def random_solvable_map(rng=None, n_mines=None):
    rng = rng or random.Random()
    while True:
        m, f = random_map(rng, n_mines)
        if solvable(m, f):
            return m, f
