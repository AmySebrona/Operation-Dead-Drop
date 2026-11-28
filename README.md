# Operation DEAD DROP

An autonomous AI agent for a tactical grid-based intelligence retrieval simulation. The agent combines intelligent navigation, knowledge-based reasoning, machine learning, and risk-aware decision-making to locate, retrieve, and safely extract classified assets.

## Mission Objective

Build an agent that finds a hidden classified file in a mined sector and brings it back to the Mission Point (MP).

## Project Structure

| File | Description |
|---|---|
| `sim.py` | The battlefield simulation. Do not edit. Its top comment contains the full rulebook. |
| `agent.py` | Your agent implementation. Keep the `run(sim)` signature. |
| `run_practice.py` | Runs your agent on a practice map and visualizes the result. |
| `maps/map_A`, `maps/map_B` | Practice maps, each with its own intel files. |
| `data/intel_history.csv` | Approximately 600 past intel reports, labelled `accurate` (1/0). |
| `data/ping_calibration.csv` | Historical signal readings with known distance and foliage. |

## Running the Agent

```bash
python run_practice.py map_A
python run_practice.py map_B --trace
```

**Requirements:** Python 3 with numpy, pandas, scikit-learn and matplotlib.

## Simulation Rules

1. The battlefield is an 8 × 8 grid. Cells are represented as (row, col), row 1 is south. MP is (1,1), where the agent starts.
2. There are 3–5 hidden mines and 1 hidden classified file. MP and its two neighbours are always clear.
3. Stepping on a mine ends the mission. Stepping on the file's cell picks it up.
4. TREMOR indicates a mine in one of the four neighbouring cells.
5. SIGNAL is STRONG if the file is 1 cell away, WEAK if exactly 2 cells away, and NONE otherwise.
6. The agent must carry the file back to MP and send `("EXTRACT",)`. There are 100 actions in total.

## Hackathon Rules and Constraints

- The knowledge base and inference mechanisms (TELL/ASK, unification, chaining, resolution) must be implemented independently.
- Libraries such as z3, pysat, sympy.logic and pyDatalog are prohibited.
- scikit-learn is permitted for the machine learning component.
- No LLM or external AI service may be called from inside the agent.
- The agent must work on previously unseen maps. Hard-coding map A or B is prohibited.
- The scorer allows 30 seconds per map. If model training is slow, train beforehand and include the saved model in your submission.

## Submission Requirements

Submit a ZIP containing:

- `agent.py`
- Other required modules
- `trace.log`
- One-page ML report
- README

Ensure submission is completed before the code-freeze deadline.
