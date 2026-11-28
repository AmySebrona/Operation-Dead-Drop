"""planner.py
Level 1 planner for Operation DEAD DROP.
Computes safe reachable cells using the KnowledgeBase and chooses the next action.
"""

from typing import Tuple, Set, List, Dict, Any
from collections import deque
from sim import neighbours, manhattan, MP


def bfs_path(start: Tuple[int, int], goals: Set[Tuple[int, int]], allowed: Set[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """Return a shortest safe path from *start* to any cell in *goals* using only cells in *allowed*.
    The returned list excludes *start* (first step to take). Empty list if unreachable.
    """
    queue = deque([[start]])
    visited = {start}
    while queue:
        path = queue.popleft()
        cell = path[-1]
        if cell in goals:
            return path[1:]
        for nb in neighbours(cell):
            if nb in allowed and nb not in visited:
                visited.add(nb)
                queue.append(path + [nb])
    return []


def direction(cur: Tuple[int, int], nxt: Tuple[int, int]) -> Tuple[str, str]:
    dr = nxt[0] - cur[0]
    dc = nxt[1] - cur[1]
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
    def __init__(self, kb):
        self.kb = kb

    def next_action(self, percept: Dict) -> Tuple:
        info = self.kb.ask()
        safe = info["proven_safe"]
        visited = self.kb.visited
        allowed = visited.union(safe)
        pos = percept["pos"]
        actions_left = percept["actions_left"]
        has_file = percept["has_file"]
        # Return home if we have the file
        if has_file:
            if pos == MP:
                return ("EXTRACT",)
            path = bfs_path(pos, {MP}, allowed)
            if path:
                return direction(pos, path[0])
        # Search for the file – explore safe unvisited cells
        unvisited_safe = safe - visited
        if unvisited_safe:
            candidates = info["file_candidates"]
            best = None
            best_score = -1
            best_path: List[Tuple[int, int]] = []
            for cell in unvisited_safe:
                path = bfs_path(pos, {cell}, allowed)
                if not path:
                    continue
                elim = sum(1 for c in candidates if manhattan(cell, c) <= 2)
                score = elim - len(path)  # favor short paths with high elimination
                if score > best_score:
                    best_score = score
                    best = cell
                    best_path = path
            if best is not None:
                return direction(pos, best_path[0])
        # No safe frontier – consider a risk move using belief map
        belief = info.get("belief_map", {})
        if belief:
            # choose cell with minimal probability
            target, prob = min(belief.items(), key=lambda kv: kv[1])
            # only gamble if probability below 0.2
            if prob < 0.2:
                for nb in neighbours(pos):
                    if nb == target:
                        return direction(pos, nb)
                # otherwise step to neighbour with lowest belief
                nb = min(neighbours(pos), key=lambda x: belief.get(x, 1.0))
                return direction(pos, nb)
        # If we cannot safely gamble, head back to MP via safe visited cells if possible
        if pos != MP:
            path = bfs_path(pos, {MP}, allowed)
            if path:
                return direction(pos, path[0])
        # fallback: stay (blocked) – will consume an action but keep alive.
        return ("MOVE", "N")
        belief = info.get("belief_map", {})
        if belief:
            # choose cell with minimal probability
            target, prob = min(belief.items(), key=lambda kv: kv[1])
            # only gamble if probability below 0.2
            if prob < 0.2:
                for nb in neighbours(pos):
                    if nb == target:
                        return direction(pos, nb)
                # otherwise step to neighbour with lowest belief
                nb = min(neighbours(pos), key=lambda x: belief.get(x, 1.0))
                return direction(pos, nb)
        # If we cannot safely gamble, head back to MP via safe visited cells if possible
        if pos != MP:
            path = bfs_path(pos, {MP}, allowed)
            if path:
                return direction(pos, path[0])
        # fallback: stay (blocked) – will consume an action but keep alive.
        return ("MOVE", "N")

        info = self.kb.ask()
        safe = info["proven_safe"]
        visited = self.kb.visited
        allowed = visited.union(safe)
        pos = percept["pos"]
        actions_left = percept["actions_left"]
        has_file = percept["has_file"]
        # Return home if we have the file
        if has_file:
            if pos == MP:
                return ("EXTRACT",)
            path = bfs_path(pos, {MP}, allowed)
            if path:
                return direction(pos, path[0])
        # Search for the file – explore safe unvisited cells
        unvisited_safe = safe - visited
        if unvisited_safe:
            candidates = info["file_candidates"]
            best = None
            best_score = -1
            best_path: List[Tuple[int, int]] = []
            for cell in unvisited_safe:
                path = bfs_path(pos, {cell}, allowed)
                if not path:
                    continue
                elim = sum(1 for c in candidates if manhattan(cell, c) <= 2)
                score = elim - len(path)  # favor short paths with high elimination
                if score > best_score:
                    best_score = score
                    best = cell
                    best_path = path
            if best is not None:
                return direction(pos, best_path[0])
        # No safe frontier – risk move using belief map
        belief = info.get("belief_map", {})
        if belief:
            target = min(belief, key=belief.get)
            for nb in neighbours(pos):
                if nb == target:
                    return direction(pos, nb)
            nb = min(neighbours(pos), key=lambda x: belief.get(x, 1.0))
            return direction(pos, nb)
        # Fallback (should not happen)
        return ("EXTRACT",) if has_file and pos == MP else ("MOVE", "N")
