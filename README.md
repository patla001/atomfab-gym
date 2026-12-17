# Microscopy Hackathon 3 – Challenge 3.18: Reinforcement learning for atomic fabrication

**Train on one sheet, build on new ones**
Ezer Patlan, San Diego State University ([epatlan1742@sdsu.edu](mailto:epatlan1742@sdsu.edu))

A model-based reinforcement learning agent learns how a simulated electron beam moves silicon atoms in graphene. It learns on one sheet, then builds on sheets it has never seen, with no new training.

![How the agent learns, what it does better and what it costs](hackathon/explainer.gif)

## Results

- **Training sheet:** 85.2% of 128 builds in hybrid JAX MD, against 76.6% for the best supplied baseline.
- **Six new sheets, no new training:** 72.5% against 66.9% for the graph planner, over 6,000 fresh starts.
- **After the beam changes:** 384 test shots bring it back from 74.2% to 83.2%, using ideas from papers found with Valency MCP Bond (see below).

## How Valency MCP Bond was used

I connected [Valency MCP Bond](https://www.valency.io) to my coding assistant and made seven calls to it: five searches, one citation lookup and one paper lookup. They found papers [1]–[5] below. I tested three of their ideas in the simulator:

| Paper found with Bond | Idea tested | Result |
|---|---|---|
| Mehta et al. 2022 [1] | Aim test shots where the plan needs them | **Kept:** 12 damaged test sheets instead of 58 |
| Alami et al. 2023 [2] | Update the agent after the beam changes | **Adapted:** update only the odds that changed |
| Osband et al. 2013 [3] | Plan with sampled odds | **Rejected:** no real gain (77.6% against 77.5%) |

Together these took the agent from 74.2% to 83.2% after the beam changed. Every Bond call is listed in the [supporting information](hackathon/SUPPORTING_INFORMATION.md#how-valency-mcp-bond-was-used). The code is in [few_shots.py](hackathon/improved_agent/few_shots.py), [bond_ideas.py](hackathon/improved_agent/bond_ideas.py) and [bond_figure.py](hackathon/improved_agent/bond_figure.py).

![Completed builds after the beam changed](hackathon/improved_agent/bond_ideas.png)

## 1. Install

Use Python 3.11. From a terminal:

```sh
git clone https://github.com/patla001/atomfab-gym.git
cd atomfab-gym
python3.11 -m venv .venv && . .venv/bin/activate
python -m pip install -e ".[notebook,physics]"
```

A CPU is enough. The saved results used JAX 0.4.38 on an Intel Mac, because the pinned JAX 0.8.3 does not install there.

## 2. Run

| Step | Command | Time on an 8-core CPU |
|---|---|---:|
| Train, evaluate and write `fabrication.zip` | `python -m jupyter lab hackathon/starter_optimized.ipynb`, then **Run All Cells** | about 8 min |
| Replay the saved agents without training | unzip `hackathon/fabrication.zip`, then run `python fabrication_policy.py` in that folder | under 1 min |
| Changed-beam study | `cd hackathon/improved_agent`, then `python few_shots.py`, `python bond_ideas.py` and `python bond_figure.py` | about 20 min |

Add `--report-only` to the study scripts to print the saved results instead of running them again.

## 3. Paper, slides and videos

| What | File |
|---|---|
| Two-page paper | [SUBMISSION.pdf](hackathon/SUBMISSION.pdf) (LaTeX source: [SUBMISSION.tex](hackathon/SUBMISSION.tex)) |
| Supporting information, with figures and methods | [SUPPORTING_INFORMATION.md](hackathon/SUPPORTING_INFORMATION.md) |
| **Video pitch (2:50)** | [RL-atomic-fabricationpresentation-EzerPatlan.mp4](hackathon/RL-atomic-fabricationpresentation-EzerPatlan.mp4) |
| Slides for the 2-minute video, with the script in the notes | [presentation.pdf](hackathon/presentation.pdf), [presentation.pptx](hackathon/presentation.pptx) |
| Explainer animation (52 s) | [explainer.gif](hackathon/explainer.gif), [explainer.mov](hackathon/explainer.mov) |
| The agent on new sheets | [new_sheets.gif](hackathon/new_sheets.gif), [new_sheets.mov](hackathon/new_sheets.mov) |
| Four controllers side by side | [comparison.gif](hackathon/comparison.gif), [comparison_hard.gif](hackathon/comparison_hard.gif) |

## 4. Where the code is

| Folder or file | Contents |
|---|---|
| [hackathon/starter_optimized.ipynb](hackathon/starter_optimized.ipynb) | The agent, training, evaluation, reward comparison and new-sheet test |
| [hackathon/improved_agent/](hackathon/improved_agent/) | Studies behind the final agent, edge cases, ideas from papers and the changed-beam study |
| [hackathon/robustness_study.py](hackathon/robustness_study.py) | 30 random mazes and stronger baselines |
| [hackathon/explain_rl.py](hackathon/explain_rl.py), `animate_*.py` | Make the animations |
| [hackathon/README.md](hackathon/README.md) | The organizers' challenge instructions |
| [ATOMFAB_GYM.md](ATOMFAB_GYM.md), [atomfab_gym/](atomfab_gym/) | The simulator by the organizers, forked from [glorenz1/atomfab-gym](https://github.com/glorenz1/atomfab-gym) (MIT license) |

## References

1. Mehta et al. Exploration via Planning for Information about the Optimal Trajectory. 2022. [arXiv:2210.04642](https://arxiv.org/abs/2210.04642)
2. Alami, Mahfoud, Moulines. Restarted Bayesian Online Change-point Detection for Non-Stationary Markov Decision Processes. 2023. [arXiv:2304.00232](https://arxiv.org/abs/2304.00232)
3. Osband, Van Roy, Russo. (More) Efficient Reinforcement Learning via Posterior Sampling. 2013. [arXiv:1306.0940](https://arxiv.org/abs/1306.0940)
4. Wu et al. Autonomous Fabrication of Tailored Defect Structures in 2D Materials using Machine Learning-enabled STEM. 2025. [arXiv:2507.01194](https://arxiv.org/abs/2507.01194)
5. Narasimha et al. Automated Construction of Artificial Lattice Structures with Designer Electronic States. 2025. [arXiv:2508.02581](https://arxiv.org/abs/2508.02581)
6. Schwarzer et al. Learning and Controlling Silicon Dopant Transitions in Graphene using STEM. 2023. [arXiv:2311.17894](https://arxiv.org/abs/2311.17894)
7. Chen et al. Precise atom manipulation through deep reinforcement learning. Nat. Commun. 13, 7499, 2022. [doi:10.1038/s41467-022-35149-w](https://doi.org/10.1038/s41467-022-35149-w)
8. Vasudevan et al. Exploring Electron Beam Induced Atomic Assembly via Reinforcement Learning in a Molecular Dynamics Environment. 2021. [arXiv:2104.11635](https://arxiv.org/abs/2104.11635)
