"""planner.py - nearest-safe-first planner with model-checking inference and a calculated-risk policy.

It only ever moves onto VISITED or PROVEN-SAFE cells, except for one explicit, logged, cost-justified gamble
when no provably safe move is left (see _risk_step)."""
import logging
from collections import deque
from sim import neighbours, manhattan, MP
from inference import BeliefModel

log = logging.getLogger("dead_drop_agent")      # same logger as agent.py -> lines land in trace.log

# Calculated risk. If we stop now we lose the file for sure (-30). Stepping on a cell with mine probability p
# costs -(50+30) when it is a mine; when it is not, we keep a chance q of still retrieving the file (assume q=0.5).
# Gamble iff  p*(-80) + (1-p)*(-30*(1-q)) > -30   <=>   p < C_FILE*q / (C_MINE + C_FILE*q)  (about 0.23).
C_MINE, C_FILE, Q_CONTINUE = 50.0, 30.0, 0.5
RISK_MAX = C_FILE * Q_CONTINUE / (C_MINE + C_FILE * Q_CONTINUE)
USE_MODEL_CHECK = True      # switch off only for ablation benchmarks


def bfs_path(start, goals, allowed):
    """Shortest path from start to any goal using only allowed cells. Excludes start. [] if unreachable."""
    queue = deque([[start]])
    seen = {start}
    while queue:
        path = queue.popleft()
        cell = path[-1]
        if cell in goals:
            return path[1:]
        for nb in neighbours(cell):
            if nb in allowed and nb not in seen:
                seen.add(nb)
                queue.append(path + [nb])
    return []


def direction(cur, nxt):
    dr, dc = nxt[0] - cur[0], nxt[1] - cur[1]
    if dr == 1:
        return ("MOVE", "N")
    if dr == -1:
        return ("MOVE", "S")
    if dc == 1:
        return ("MOVE", "E")
    if dc == -1:
        return ("MOVE", "W")
    raise ValueError("Invalid move delta")


class Planner:
    def __init__(self, kb, file_prior=None):
        self.kb = kb
        self.file_prior = file_prior or {}
        self.belief_model = BeliefModel()
        self.belief = None
        self.target = None
        self.last_branch = ""

    # ---- inference step: TELL the belief model, ASK it, push proven facts into the KB -------------------
    def _infer(self, percept):
        kb = self.kb
        if not USE_MODEL_CHECK:
            return
        self.belief_model.tell(percept)
        self.belief = self.belief_model.analyse(kb.safe, kb.proved_mines)
        b = self.belief
        if b is None:
            return
        new_safe = b.safe - kb.safe
        new_mines = b.mines - kb.proved_mines
        for cell in sorted(new_safe):
            kb.safe.add(cell)
            kb.possible_mines.discard(cell)
        for cell in sorted(new_mines):
            kb.proved_mines.add(cell)
            kb.safe.discard(cell)
        kb.possible_file.difference_update(b.mines)
        for p in b.proofs:
            if any(str(c) in p for c in list(new_safe) + list(new_mines)):
                log.info("PROOF %s", p)
                kb.proofs.append(p)

    def _gain(self, cell, cands):
        return sum(self.file_prior.get(c, 1.0) for c in cands if manhattan(cell, c) <= 2)

    def next_action(self, percept):
        pos = tuple(percept["pos"])
        if not percept["has_file"]:
            self._infer(percept)
        info = self.kb.ask()
        safe, visited = info["proven_safe"], self.kb.visited
        allowed = (visited | safe) - self.kb.proved_mines

        if percept["has_file"]:                                    # carry it home through visited cells
            self.last_branch = "return-home"
            if pos == MP:
                return ("EXTRACT",)
            path = bfs_path(pos, {MP}, visited)
            return direction(pos, path[0]) if path else ("EXTRACT",)

        if self.target is not None and (self.target in visited or self.target not in safe):
            self.target = None
        if self.target is not None:                                # keep a committed target (no oscillation)
            path = bfs_path(pos, {self.target}, allowed)
            if path:
                self.last_branch = "follow-target %s" % (self.target,)
                return direction(pos, path[0])
            self.target = None

        cands = info["file_candidates"]
        best = None
        for cell in sorted(safe - visited):                        # nearest proven-safe cell, ties -> more file info
            path = bfs_path(pos, {cell}, allowed)
            if not path:
                continue
            key = (len(path) - 0.5 * min(self._gain(cell, cands), 4), cell)
            if best is None or key < best[0]:
                best = (key, cell, path)
        if best:
            self.target = best[1]
            self.last_branch = "new-target %s" % (self.target,)
            return direction(pos, best[2][0])

        act = self._risk_step(pos, allowed, cands, percept["actions_left"])
        if act:
            return act

        self.last_branch = "no-safe-frontier"                      # nothing safe, risk too high: go home alive
        if pos != MP:
            path = bfs_path(pos, {MP}, visited)
            if path:
                return direction(pos, path[0])
        return ("MOVE", "S")

    # ---- calculated risk --------------------------------------------------------------------------------
    def _risk_step(self, pos, allowed, cands, actions_left):
        b = self.belief
        if b is None or not cands:
            return None
        reach, q = {pos}, deque([pos])
        while q:
            cur = q.popleft()
            for nb in neighbours(cur):
                if nb in allowed and nb not in reach:
                    reach.add(nb)
                    q.append(nb)
        options = []
        for y in reach:
            for x in neighbours(y):
                if x in allowed or x in self.kb.proved_mines or x not in b.prob:
                    continue
                options.append((round(b.prob[x], 4), 0 if x in cands else 1, manhattan(pos, x), x))
        if not options:
            return None
        p, _, _, x = min(options)
        if p >= RISK_MAX:
            log.info("RISK REFUSED: best unproven cell %s has P(mine)=%.3f >= %.3f; going home alive", x, p, RISK_MAX)
            return None
        ys = {n for n in neighbours(x) if n in reach}
        path = [] if pos in ys else bfs_path(pos, ys, allowed)
        if actions_left <= len(path) + 1 + manhattan(x, MP) + 3:
            return None
        if pos in ys:
            self.kb.safe.add(x)                                    # explicitly accepted risk; guard in agent.py lets it pass
            self.last_branch = "calculated-risk %s" % (x,)
            msg = ("CALCULATED RISK: no provably safe move left. Stepping onto %s with P(mine)=%.3f < %.3f "
                   "(stop = -30 for sure; gamble = -80 with prob p). Models checked: %d." % (x, p, RISK_MAX, b.models))
            log.warning(msg)
            self.kb.proofs.append(msg)
            return direction(pos, x)
        self.last_branch = "walk-to-risk-cell %s" % (x,)
        return direction(pos, path[0])
