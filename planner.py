"""planner.py - clean nearest-safe-first planner (only moves through visited or proven-safe cells)."""
from typing import Tuple, Set, List, Dict
from collections import deque
from sim import neighbours, manhattan, MP


def bfs_path(start, goals, allowed) -> List[Tuple[int, int]]:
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
        self.target = None
        self.last_branch = ""

    def _gain(self, cell, candidates):
        """Prior-weighted number of file candidates this cell would rule in/out (distance <= 2)."""
        return sum(self.file_prior.get(c, 1.0) for c in candidates if manhattan(cell, c) <= 2)

    def next_action(self, percept: Dict) -> Tuple:
        info = self.kb.ask()
        safe = info["proven_safe"]
        visited = self.kb.visited
        pos = percept["pos"]
        allowed = visited | safe

        # 1. carrying the file: go home through visited cells, then EXTRACT
        if percept["has_file"]:
            self.last_branch = "return-home"
            if pos == MP:
                return ("EXTRACT",)
            path = bfs_path(pos, {MP}, visited)
            return direction(pos, path[0]) if path else ("EXTRACT",)

        # 2. keep the committed target while it is still unvisited, safe and reachable
        if self.target is not None and (self.target in visited or self.target not in safe):
            self.target = None
        if self.target is not None:
            path = bfs_path(pos, {self.target}, allowed)
            if path:
                self.last_branch = "follow-target %s" % (self.target,)
                return direction(pos, path[0])
            self.target = None

        # 3. choose a new target: nearest unvisited proven-safe cell, ties -> most file information
        cands = info["file_candidates"]
        best = None
        for cell in sorted(safe - visited):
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

        # 4. no provably safe frontier left: do not gamble blindly, go home and stay alive
        self.last_branch = "no-safe-frontier"
        if pos != MP:
            path = bfs_path(pos, {MP}, visited)
            if path:
                return direction(pos, path[0])
        return ("MOVE", "S")  # blocked at MP: harmless