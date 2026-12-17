# Train on one sheet, build on new ones

**Target.** Three silicon atoms on alternating corners of one carbon hexagon, the motif of 2D silicon carbide. Carbon 16 is locked and sites 6, 14 and 18 are fragile, so corner 17 can only be entered through a fragile site. Random starts 4 hops away, 24 actions, 36 exposure units.

**Agents.** The **RL agent** fires 12,288 training shots in hybrid JAX MD, testing whatever it has tried least. It counts the outcomes, then plans the best shot for all 16,215 silicon layouts at every remaining budget. It is told the target, the fragile sites and how swaps move atoms, but not the odds. My **planner** is given the odds.

**Results on my target.** 128 paired hybrid trials, 81 distinct starts, training seed 17, evaluation seed 20261216.

| Controller | Exact builds | Accuracy | Damaged trials | Mean exposure | Mean actions |
|---|---:|---:|---:|---:|---:|
| **RL agent** | **109 (85.2%)** | 90.9% | 18 | 15.82 | 9.07 |
| Planner, true odds | 108 (84.4%) | 90.6% | 19 | 15.31 | 8.65 |
| Graph planner (supplied) | 98 (76.6%) | 84.1% | 30 | 11.87 | 5.43 |
| Dose-aware | 79 (61.7%) | 84.6% | 49 | 10.15 | 4.63 |
| Learned exposure | 74 (57.8%) | 71.9% | 54 | 10.67 | 4.72 |
| Greedy | 52 (40.6%) | 61.2% | 67 | 9.40 | 9.40 |
| Starter Q learner / Random | 0 / 0 | 22% / 21% | 75 / 90 | 17.3 / 22.2 | 13.1 / 11.3 |

From the same starts, the RL agent alone finished 19 builds and the graph planner alone 8 (p ≈ 0.05), with 33% more exposure. The best possible average (exact) is 82.7%. Over 10 training seeds the agent averages 82.6%.

**Main result: new sheets, no new training.** The same agent on six unseen sheets, 64 paired hybrid trials each.

| Completed builds | More walls (2) | Sealed by fragile sites (2) | Larger, 4 Si (2) | All six |
|---|---:|---:|---:|---:|
| **RL agent, trained only on my target** | 89% | 53% | 90% | **77.3%** |
| Planner, true odds | 89% | 52% | 90% | 76.8% |
| Graph planner, true odds | 84% | 33% | 89% | 68.8% |

The RL agent alone finished 50 builds, the graph planner alone 17 (p < 0.001). These starts were lucky: over 1,000 fresh starts per sheet in the fast simulator, they build 72.5% and 66.9%. On 30 random mazes the RL agent led by 6.3 points (95% interval 3.8 to 8.9), and by 4.4 (2.4 to 6.6) over a planner tuned for each maze.

**Reward.** Mine pays +10 for a build, +1 per hop closer, −5 for damage, −0.15 per exposure unit and −0.02 per action. With the planner on the 128 trials, tripling the exposure price saves 28% of the beam but costs 11 points of completion. Completion only does as well as mine, so the RL agent uses it.

| | Mine | Completion only | Damage ×4 | No damage penalty | Exposure ×3 |
|---|---:|---:|---:|---:|---:|
| Completed / damaged (%) | 84 / 15 | 87 / 13 | 87 / 10 | 79 / 21 | 73 / 26 |

**A loophole, and an agent that checks for it.** Damage risk depends on where the beam aims, not where the atom lands. My agents exploit this: 43 of the RL agent's 47 moves onto fragile sites were stray swaps. Under a stricter rule, where those swaps can cause damage, the RL agent averages 76% on my target (graph planner 74%). On the 30 mazes it leads the tuned planner by 1.8 (−0.1 to 3.6, possibly chance). In all 60 training runs it identified the rule.

**A failure.** From sites 14, 19 and 30, the RL agent spent nine commands waiting for a stray swap, and its last shot caused damage at 27 exposure units. The graph planner finished in 4 actions and 10 units.

**New: recovering when the beam changes.** Under the simulator's other odds, the trained agent falls from 82.7% to 67.0% (exact averages; 80.0% is possible). It can now fire 384 test shots, update only the odds that look changed, and plan again. That is 3% of its original training.

| After the beam changes | Exact average | 128 hybrid builds | Test sheets damaged |
|---|---:|---:|---:|
| No new learning | 67.0% | 74.2% | 0 |
| Learns while building, no test shots | 77.5% | 75.0% | 0 |
| 384 test shots, spread evenly | 77.5% | 78.9% | 58 |
| **384 task-aware test shots** | **78.8%** | **83.2%** | **12** |
| Graph planner, given the new true odds | 78.4% | 79.7% | 0 |

Test-shot rows average 16 learning runs (exact) and 4 (hybrid). In hybrid MD, task-aware recalibration gains 9.0 points over no new learning (95% interval 2.5 to 15.5). Its lead over the graph planner could be chance. Of the 16 runs, 15 reached 79% or more and one only 64.4%.

## How Valency MCP Bond shaped this project

I connected Bond to my coding assistant and searched for ways to improve the agent. Seven Bond calls (five meaning-based searches, one citation lookup and one paper lookup) led to three experiments and two close comparisons. The full papers were then read on arXiv.

| Found with Bond | What I did with it | Effect on the project |
|---|---|---|
| Mehta et al. 2022 [1]: explore only what the task needs | Aimed test shots at the kinds of shot the plan uses | **Kept.** Five times fewer damaged test sheets. Completion gain over even shots not confirmed (+1.4 ± 3.4 points) |
| Alami et al. 2023 [2]: drop old data after a change | Compared forgetting everything with updating only changed odds | **Kept the partial update.** Forgetting costs 3.3 points if the beam had not changed |
| Osband et al. 2013 [3]: plan with sampled odds | Tested it while building | **Rejected.** 77.6%, against 77.5% for the existing method |
| Wu et al. 2025 [4], found as a paper citing [6] | Compared approaches | Autonomous beam removes sulfur from MoS₂ by predefined strategies. My agent plans from learned odds |
| Narasimha et al. 2025 [5] | Compared approaches | Deep RL on a real microscope, trained on about 5,000 moves and tuned during the build. Supports recalibrating |

**Impact.** Bond turned a listed limitation, a changed beam, into a tested feature. It also pointed to an idea that did not help, which I report. My versions of [1] to [3] are simple stand-ins, not the authors' algorithms.

**Other related work.** Schwarzer et al. [6] also learned beam odds first, on a real microscope, then steered one silicon atom by the shortest path. With my agent's odds, the shortest path built at most 63% of my 128 trials, and planning 85%. Chen et al. [7] moved real silver atoms with deep RL. Vasudevan et al. [8] built silicon clusters in simulated graphene. Their tasks differ from mine, so the percentages cannot be ranked.

**Limitations.** Rates are synthetic and shared by the new sheets. The agent is told when to recalibrate. On two made-up beams, weaker and harsher, recalibrating did not help (60.1% against 62.5% without it, and 70.3% against 70.6%). Recalibration is an add-on in `improved_agent/`, so `fabrication.zip` holds the agent without it. Exposure is not beam time. MD checks only 1 fs.

Figures, full tables and methods are in [SUPPORTING_INFORMATION.md](SUPPORTING_INFORMATION.md).

## References

1. Mehta et al. Exploration via Planning for Information about the Optimal Trajectory. 2022. [arXiv:2210.04642](https://arxiv.org/abs/2210.04642)
2. Alami, Mahfoud, Moulines. Restarted Bayesian Online Change-point Detection for Non-Stationary Markov Decision Processes. 2023. [arXiv:2304.00232](https://arxiv.org/abs/2304.00232)
3. Osband, Van Roy, Russo. (More) Efficient Reinforcement Learning via Posterior Sampling. 2013. [arXiv:1306.0940](https://arxiv.org/abs/1306.0940)
4. Wu et al. Autonomous Fabrication of Tailored Defect Structures in 2D Materials using Machine Learning-enabled Scanning Transmission Electron Microscopy. 2025. [arXiv:2507.01194](https://arxiv.org/abs/2507.01194)
5. Narasimha et al. Automated Construction of Artificial Lattice Structures with Designer Electronic States. 2025. [arXiv:2508.02581](https://arxiv.org/abs/2508.02581)
6. Schwarzer et al. Learning and Controlling Silicon Dopant Transitions in Graphene using Scanning Transmission Electron Microscopy. 2023. [arXiv:2311.17894](https://arxiv.org/abs/2311.17894)
7. Chen et al. Precise atom manipulation through deep reinforcement learning. Nat. Commun. 13, 7499, 2022. [doi:10.1038/s41467-022-35149-w](https://doi.org/10.1038/s41467-022-35149-w)
8. Vasudevan et al. Exploring Electron Beam Induced Atomic Assembly via Reinforcement Learning in a Molecular Dynamics Environment. 2021. [arXiv:2104.11635](https://arxiv.org/abs/2104.11635)
