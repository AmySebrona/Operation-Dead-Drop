
"""agent.py
Main agent loop for Operation DEAD DROP (Level 1).
Implements sense-plan-act using KnowledgeBase and Planner.
"""

import logging
from typing import Dict, Tuple, List, Set
from collections import deque

# Logger configuration (append to trace.log)
logger = logging.getLogger("dead_drop_agent")
logger.setLevel(logging.DEBUG)
if not logger.handlers:
    handler = logging.FileHandler("trace.log", mode="a", encoding="utf-8")
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    handler.setFormatter(formatter)
    logger.addHandler(handler)

from sim import MP, neighbours, manhattan
from fol import forward_chain, RULES, percept_to_facts, Atom
from planner import Planner
from kb import KnowledgeBase


def bfs_path(start: Tuple[int, int], goals: Set[Tuple[int, int]], safe: Set[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """Return a path (list of cells) from *start* to the nearest goal using only *safe* cells.
    Empty list if unreachable.
    """
    queue = deque([[start]])
    visited = {start}
    while queue:
        path = queue.popleft()
        cell = path[-1]
        if cell in goals:
            return path[1:]
        for nb in neighbours(cell):
            if nb in safe and nb not in visited:
                visited.add(nb)
                queue.append(path + [nb])
    return []


def direction_from(cur: Tuple[int, int], nxt: Tuple[int, int]) -> Tuple[str, str]:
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


def run(sim) -> None:
    """Sense-plan-act loop.
    1. sense – get percept (sim.reset / sim.step)
    2. tell  – KnowledgeBase.update with TELL semantics
    3. ask   – retrieve deductions (ASK) for logging
    4. act   – Planner decides next action, then send to simulator
    All events are written to trace.log.
    """
    percept: Dict = sim.reset()
    logger.info(f"RESET percept: {percept}")
    kb = KnowledgeBase()
    planner = Planner(kb)

    while not percept.get("mission_over", False):
        # 2. Tell – ingest percept
        kb.tell(percept)
        logger.info(f"TELL percept: {percept}")

        # 3. Ask – get current deductions for logging (optional)
        info = kb.ask()
        logger.info(
            f"ASK deductions – safe:{len(info['proven_safe'])} mines:{len(info['proven_mine'])} "
            f"file_cands:{len(info['file_candidates'])}"
        )

        # 4. Planner decides next action
        action = planner.next_action(percept)

        # Guard: ensure MOVE only to proven safe cells (visited or safe by kb)
        if action[0] == "MOVE":
            cur = percept["pos"]

            # compute target cell from direction
            delta = {"N": (1, 0), "S": (-1, 0), "E": (0, 1), "W": (0, -1)}[action[1]]
            target = (cur[0] + delta[0], cur[1] + delta[1])

            if target not in kb.safe:
                logger.warning(f"GUARD BLOCKED unproven move to {target}")

                # try any safe neighbour
                safe_nei = [nb for nb in neighbours(cur) if nb in kb.safe]

                if safe_nei:
                    action = ("MOVE", {
                        (1, 0): "N",
                        (-1, 0): "S",
                        (0, 1): "E",
                        (0, -1): "W"
                    }[(safe_nei[0][0] - cur[0], safe_nei[0][1] - cur[1])])

                else:
                    # no safe neighbour, head home if possible
                    if percept["has_file"] and cur != MP:
                        path_home = bfs_path(cur, {MP}, kb.safe.union(kb.visited))

                        if path_home:
                            action = direction_from(cur, path_home[0])
                        else:
                            action = ("EXTRACT",) if cur == MP else ("MOVE", "N")

                    else:
                        # stop safe by breaking loop
                        logger.info("No safe moves – ending mission alive")
                        break

        logger.info(f"DECISION action -> {action}")

        # 5. Act – execute
        percept = sim.step(action)
        logger.info(f"STEP result percept: {percept}")

    logger.info(f"MISSION summary: {sim.summary()}")
