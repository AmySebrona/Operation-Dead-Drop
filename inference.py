"""inference.py - Level 1 inference by MODEL CHECKING over the cells that matter.

Facts used (all from percepts, never from intel):
  * a visited cell with tremor=True  ->  clause: at least one of its in-grid neighbours is a mine
  * cells already proven safe / proven mine (from the knowledge base)
  * the sector holds between 3 and 5 mines in total
Instead of a 2^64 truth table we enumerate only the unknown cells that appear in some tremor clause
(the "relevant" cells R) with a depth-first search that prunes on the mine cap and on violated clauses.
Every remaining unknown cell is treated symmetrically and counted combinatorially.
A cell is PROVEN SAFE if no consistent model puts a mine on it, and PROVEN MINE if every model does.
"""
from math import comb
from sim import SIZE, neighbours

MIN_MINES, MAX_MINES = 3, 5
MAX_RELEVANT = 26          # safety valve for the 30 s budget; beyond this we make no claims
ALL_CELLS = {(r, c) for r in range(1, SIZE + 1) for c in range(1, SIZE + 1)}


class Belief:
    def __init__(self, safe, mines, prob, models, relevant, proofs):
        self.safe, self.mines, self.prob = safe, mines, prob      # prob: cell -> P(mine)
        self.models, self.relevant, self.proofs = models, relevant, proofs


class BeliefModel:
    def __init__(self):
        self.tremor_cells = set()

    def tell(self, percept):
        if percept.get("agent_alive", True) and percept.get("tremor"):
            self.tremor_cells.add(tuple(percept["pos"]))

    def analyse(self, known_safe, known_mines):
        """Return a Belief, or None when nothing sound can be said (inconsistent data / too large)."""
        known_safe, known_mines = set(known_safe), set(known_mines)
        unknown = ALL_CELLS - known_safe - known_mines
        clauses = []
        for y in sorted(self.tremor_cells):
            nbs = neighbours(y)
            if any(n in known_mines for n in nbs):
                continue                      # clause already satisfied by a proven mine
            vars_ = tuple(sorted(n for n in nbs if n in unknown))
            if not vars_:
                return None                   # tremor but no possible mine: inconsistent, make no claims
            clauses.append((y, vars_))
        relevant = sorted({v for _, vs in clauses for v in vs})
        n = len(relevant)
        if n > MAX_RELEVANT:
            return None
        idx = {c: i for i, c in enumerate(relevant)}
        cl = [[idx[v] for v in vs] for _, vs in clauses]
        last = [[] for _ in range(n)]
        for j, members in enumerate(cl):
            last[max(members)].append(j)
        cap = MAX_MINES - len(known_mines)
        if cap < 0:
            return None
        assign = [0] * n
        by_k = [0] * (cap + 1)
        cell_k = [[0] * (cap + 1) for _ in range(n)]

        def rec(i, k):
            if i == n:
                by_k[k] += 1
                for j in range(n):
                    if assign[j]:
                        cell_k[j][k] += 1
                return
            if k < cap:
                assign[i] = 1
                rec(i + 1, k + 1)
            assign[i] = 0
            if all(any(assign[j] for j in cl[c]) for c in last[i]):
                rec(i + 1, k)
            assign[i] = 0

        rec(0, 0)
        n_other = len(unknown) - n
        ways, mm = [], []
        for k in range(cap + 1):
            lo = max(0, MIN_MINES - len(known_mines) - k)
            hi = MAX_MINES - len(known_mines) - k
            ms = range(lo, hi + 1)
            ways.append(sum(comb(n_other, m) for m in ms))
            mm.append(sum(comb(n_other, m) * m for m in ms))
        Z = sum(by_k[k] * ways[k] for k in range(cap + 1))
        if Z == 0:
            return None
        prob, safe, mines, proofs = {}, set(), set(), []
        models = sum(by_k)
        for cell in relevant:
            num = sum(cell_k[idx[cell]][k] * ways[k] for k in range(cap + 1))
            prob[cell] = num / Z
            if num == 0:
                safe.add(cell)
                proofs.append("model check: %d consistent worlds over %d frontier cells, none puts a mine on %s -> SAFE" % (models, n, cell))
            elif num == Z:
                mines.add(cell)
                proofs.append("model check: all %d consistent worlds put a mine on %s -> MINE" % (models, cell))
        if n_other > 0:
            e_other = sum(by_k[k] * mm[k] for k in range(cap + 1)) / Z
            p_other = e_other / n_other
            rel = set(relevant)
            for cell in unknown:
                if cell not in rel:
                    prob[cell] = p_other
                    if p_other == 0:
                        safe.add(cell)
                        proofs.append("mine cap reached: all %d mines are accounted for, so %s is SAFE" % (MAX_MINES, cell))
        return Belief(safe, mines, prob, models, relevant, proofs)
