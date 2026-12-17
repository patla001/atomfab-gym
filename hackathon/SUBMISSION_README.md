# Train on one sheet, build on new ones

**Microscopy Hackathon 3 – Challenge 3.18: Reinforcement learning for atomic fabrication**  
By Ezer Patlan, San Diego State University ([epatlan1742@sdsu.edu](mailto:epatlan1742@sdsu.edu))

An AtomFab hackathon entry. A model-based RL agent learns how the beam behaves on one graphene sheet, then places silicon on sheets it has never seen without new training. Read [SUBMISSION.pdf](SUBMISSION.pdf) for the two-page summary and [SUPPORTING_INFORMATION.md](SUPPORTING_INFORMATION.md) for full tables, figures and methods.

![How the RL agent learns, what it does better and what it costs](explainer.gif)

Completed builds on six new sheets, 64 paired trials each:

![Completed builds on six new sheets](transfer.png)

After the beam's odds change, 384 test shots bring the agent back. The ideas came from papers found with Valency MCP Bond:

![Completed builds after the beam changed](improved_agent/bond_ideas.png)

## Run it

Use a fresh Python 3.11 environment, from the repository root. A CPU is enough.

```sh
python -m pip install -e ".[notebook,physics]"
python -m jupyter lab hackathon/starter_optimized.ipynb
```

Choose **Run → Run All Cells**. It took about 8 minutes on an 8-core Mac. The notebook trains every agent in hybrid JAX MD, compares them, tests the RL agent on six new sheets and creates `fabrication.zip`.

To check the saved results without training, extract `fabrication.zip` and run:

```sh
python fabrication_policy.py
```

It reloads the five trained agents and replays their 640 trials on the training target. It stops with an error if any step differs.

## Files

| File | Contents |
|---|---|
| `starter_optimized.ipynb` | The agent, training, evaluation, reward comparison and new-sheet test |
| `fabrication.zip` | Trained agents, all trials, an offline replay (`report.html`) and the result tables |
| `SUBMISSION.pdf`, `SUBMISSION.tex`, `SUBMISSION.md`, `SUPPORTING_INFORMATION.md` | Two-page summary, as a PDF, its LaTeX source and plain text, and the supporting tables, figures and methods |
| `presentation.pptx` | Seven slides for the 2-minute video, with the script in the notes, and one hidden backup slide |
| `explainer.gif`, `.mov`, `.png` | How the agent learns, why simulation helps, one win, one loss, and the benefits and costs (52 s) |
| `new_sheets.gif`, `.mov` | The RL agent on its training sheet and three new ones |
| `comparison.gif`, `comparison_hard.gif`, `.mov` | Four controllers side by side, on the training target and a sealed maze |
| `results.png`, `transfer.png`, `rewards.png` | Figures made by the notebook |
| `robustness_study.py`, `robustness.json`, `robustness.png` | 30 random mazes, stronger baselines and training seeds, for the planner and the first version of the RL agent |
| `improved_agent/` | The study behind the final RL agent: training shots, seeds, 30 mazes, the stricter damage rule, edge cases, ideas from other papers and recovery after a beam change |
| `explain_rl.py`, `animate_transfer.py`, `animate_results.py` | Make the animations |

`starter.ipynb` and `README.md` are the organizers' originals.

## Versions

The saved results come from macOS on an Intel CPU with Python 3.11 and JAX 0.4.38, because the pinned JAX 0.8.3 does not install there. Results may differ slightly with other versions. `training.json` in the ZIP lists every package version.
