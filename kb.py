"""kb.py
Levelâ€¯1 propositional knowledge base for Operation DEAD DROP.
Implements TELL to ingest percepts and ASK to return proven safe cells,
proven mine cells, file candidates and a simple proof string.
"""

from typing import Dict, Set, Tuple, List, Any
from sim import MP, SIZE, neighbours, manhattan

Cell = Tuple[int, int]

class KnowledgeBase:
    def __init__(self):
        # Static safe cells: MP and its two neighbours
        self.safe: Set[Cell] = {MP} | set(neighbours(MP))
        # All cells in the grid
        all_cells = {(r, c) for r in range(1, SIZE + 1) for c in range(1, SIZE + 1)}
        # Possible mines (unknown) and proved mines
        self.possible_mines: Set[Cell] = all_cells - self.safe
        self.proved_mines: Set[Cell] = set()
        # Possible file locations (when not yet found)
        self.possible_file: Set[Cell] = all_cells.copy()
        # Visited cells
        self.visited: Set[Cell] = set()
        # Humanâ€‘readable proof log (keeps last few entries)
        self.proofs: List[str] = []

    # ---------------------------------------------------------------------
    # TELL â€“ ingest a percept
    # ---------------------------------------------------------------------
    def tell(self, percept: Dict, prev_pos: Cell | None = None) -> None:
        """Update internal state from a percept.
        Handles visited cells, tremor information and signal clues.
        """
        pos: Cell = percept["pos"]
        tremor: bool = percept["tremor"]
        signal: str = percept["signal"]
        has_file: bool = percept["has_file"]
        last_result: str = percept["last_result"]

        self.visited.add(pos)
        # Alive cell â†’ cannot be a mine (and not a file unless we just found it)
        if percept["agent_alive"]:
            self.safe.add(pos)
            self.possible_mines.discard(pos)
            if not has_file and last_result != "FOUND_FILE":
                self.possible_file.discard(pos)
                self.proofs.append(f"Cell {pos} alive â†’ not a mine, not a file.")
        else:
            # Stepped on a mine â€“ record as proved mine
            self.proved_mines.add(pos)
            self.safe.discard(pos)
            self.possible_mines.add(pos)
            self.proofs.append(f"Stepped on mine at {pos} â†’ proved mine.")
            return

        # -----------------------------------------------------------------
        # Tremor handling
        # -----------------------------------------------------------------
        nb = set(neighbours(pos))
        if not tremor:
            self.safe.update(nb)
            self.possible_mines.difference_update(nb)
            self.proofs.append(f"Tremor=False at {pos} â†’ neighbours {nb} safe.")
        else:
            # At least one neighbour contains a mine â€“ keep clause for later model counting
            self.proofs.append(f"Tremor=True at {pos} â†’ at least one of {nb} is a mine.")

        # -----------------------------------------------------------------
        # Signal handling (file distance clues)
        # -----------------------------------------------------------------
        if not has_file:
            new_file_set: Set[Cell] = set()
            for cell in self.possible_file:
                d = manhattan(pos, cell)
                if signal == "STRONG" and d == 1:
                    new_file_set.add(cell)
                elif signal == "WEAK" and d == 2:
                    new_file_set.add(cell)
                elif signal == "NONE" and (d >= 3 or d == 0):
                    new_file_set.add(cell)
            # Remove cells already known safe (they cannot host the file)
            self.possible_file = new_file_set - self.visited
            self.proofs.append(f"Signal {signal} at {pos} â†’ file candidates {len(self.possible_file)}.")
        else:
            # File already held â€“ no need for location reasoning
            self.possible_file.clear()
            self.proofs.append(f"File held at {pos} â€“ cleared file candidates.")

    # ---------------------------------------------------------------------
    # ASK â€“ expose current deductions
    # ---------------------------------------------------------------------
    def ask(self) -> Dict[str, Any]:
        """Return a dictionary with current knowledge.
        * proven_safe â€“ cells known not to contain a mine
        * proven_mine â€“ cells proven to be mines
        * file_candidates â€“ possible file locations
        * belief_map â€“ uniform P(mine) for remaining unknown cells
        * proof â€“ recent proof snippets
        """
        unknown = self.possible_mines - self.proved_mines
        remaining_min = max(0, 3 - len(self.proved_mines))
        remaining_max = max(0, 5 - len(self.proved_mines))
        expected = (remaining_min + remaining_max) / 2.0
        prob = expected / max(1, len(unknown)) if unknown else 0.0
        belief_map = {cell: prob for cell in unknown}
        proof_str = " | ".join(self.proofs[-5:])
        return {
            "proven_safe": self.safe.copy(),
            "proven_mine": self.proved_mines.copy(),
            "file_candidates": self.possible_file.copy(),
            "belief_map": belief_map,
            "proof": proof_str,
        }

    # Utility for planner â€“ Manhattan distance to MP
    def distance_to_mp(self, from_cell: Cell) -> int:
        return manhattan(from_cell, MP)
