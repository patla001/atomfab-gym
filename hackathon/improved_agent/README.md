# The study behind the RL agent

How the final RL agent was chosen and tested. `improved.png` and `beam_map.png` show the results. In the code and data, "submitted" is the first version of the agent and "improved" is the new one. The final agent is the improved one with 12,288 training shots, also in `starter_optimized.ipynb`.

Run from this folder, in this order. Each step reads the results of the one before.

1. `improved_agent.py`: both versions on the training target at 96 to 1,536 shots, and 30 unseen mazes. Writes `improved.json`.
2. `longer.py`: 4,096 and 12,288 shots, 10 seeds. Writes `longer.json`.
3. `final_runs.py`: the final agent on the mazes, the first version with the same number of shots, and training in hybrid JAX MD. Writes `final.json`.
4. `hybrid_ring.py`, then `hybrid_final.py`: the 128 evaluation starts in hybrid JAX MD, under both damage rules.
5. `improved_figures.py`: `improved.png` and `beam_map.png`.

The folder above must contain `robustness_study.py`, `robustness.json`, `starter_optimized.ipynb` and `fabrication.zip`.

## Edge cases

`edge_cases.py` tests the saved agent on other silicon patterns, with no new training and 128 paired hybrid trials each. Only carbon and silicon are supported. Writes `edge_cases.json`.

| Completed builds | RL agent | Graph planner |
|---|---:|---:|
| One silicon, reached through fragile sites | 66% | 50% |
| Two bonded silicon next to fragile sites | 88% | 75% |
| Target sites are fragile | 47% | 33% |
| Filled cluster, 4 silicon | 92% | 92% |
| Full hexagon, 6 silicon (preset) | 91% | 91% |
| Pattern across the sheet edge (preset) | 95% | 95% |
| Bent trimer (preset) | 95% | 95% |
| Training target, other beam table (`stochastic`) | 74%, after retraining 85% | 80% |
| Two islands, other beam table (preset) | 91%, after retraining 98% | 98% |

The agent helps when fragile sites are in the way. With other beam odds its old training no longer fits, and it needs 12,288 new shots. The fifth preset, `double_ring` with 10 silicon, was not run.

## Ideas from published agents

`paper_agents.py` compares the saved agent with ideas from other papers in the same simulator. Writes `paper_agents.json`. The learning part took 32 minutes and the rest about 5 on an 8-core CPU.

| Completed builds on the training target | Exact average | 128 hybrid trials | Mean exposure (hybrid) |
|---|---:|---:|---:|
| RL agent: learns the odds, then plans | 82.7% | 85.2% | 15.8 |
| Same, with a price on exposure | 78.5% | 79.7% | 11.7 |
| Graph planner, true odds | 74.7% | 76.6% | 11.9 |
| Learned odds, then shortest path, best exposure | 61.3% | 63.3% | 9.5 to 11.2 |

- **Shortest path** follows the idea of Schwarzer et al. (arXiv:2311.17894). It is a stand-in, not a copy. Their agent moved one real atom with no damage to plan around.
- **Price on exposure.** On the six new sheets it did no better than the graph planner (62.8% and 63.3%), so it is not the submitted agent.
- **Learning while building** follows Chen et al. (Nature Communications 13, 7499). Under the simulator's other beam odds, the exact average rose from 67.0% to 77.5% after 128 builds (8 runs, 72.5 to 80.0%), where 80.0% is possible. One run of 128 hybrid trials showed no clear gain (96 builds, 95 without it). With unchanged odds it lost 0.7 points.
- **Fresh starts.** Over 1,000 new starts on each of the six new sheets in the fast simulator, the RL agent built 72.5% and the graph planner 66.9%, a lead of 5.6 points (4.6 to 6.6). The 64 hybrid trials per sheet in the notebook gave 77.3% and 68.8%.

## Recovering when the beam changes

Ideas from papers found with Valency MCP Bond. The results are in `../SUPPORTING_INFORMATION.md`.

| File | What it does | Time on an 8-core CPU |
|---|---|---:|
| `few_shots.py` | Learning from few test shots, forgetting against updating, and posterior sampling. Writes `few_shots.json` | 10 min |
| `bond_ideas.py` | Task-aware test shots, the check with new seeds, and 128 builds per run in hybrid JAX MD. Writes `bond_ideas.json` | about 10 min |
| `bond_figure.py` | Draws `bond_ideas.png` | seconds |

Add `--report-only` to the first two to print the saved results.
