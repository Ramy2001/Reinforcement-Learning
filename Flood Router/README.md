# Supply routes with closed roads (deep RL vs. classic planning)

A vehicle has to reach several delivery points while roads close along the way.
A PPO agent with a graph neural network picks the next stop; invalid choices are masked.
It drives there on the shortest open path.

## Run
    pip install -r requirements.txt
    python train.py --iters 300
    python evaluate.py
    python app.py          # then open http://127.0.0.1:8050

## Results (average route length, lower is better, 200 unseen cases)
| Planner | 6x6, 7 stops (training size) | 9x9, 12 stops (never trained) |
|---|---|---|
| Nearest stop | 2.663 | 3.645 |
| PPO + GNN | 2.569 | 3.508 |
| OR-Tools, re-planned each stop | 2.491 | 3.349 |

PPO beats the simple heuristic but not OR-Tools.

## Limits and next steps
- Closures happen only between stops, not while driving a leg.
- The agent gets shortest-path distances as input, which does much of the work.
- One training seed; no exact optimum yet (try pyomo on small cases).
