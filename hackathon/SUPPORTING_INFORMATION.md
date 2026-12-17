# Supporting information: Train on one sheet, build on new ones

The two-page summary is [SUBMISSION.md](SUBMISSION.md). This file holds the full tables, figures and methods.

## Summary

I trained a model-based RL agent on one sheet, a three-silicon ring built around a locked carbon and fragile sites. It learned the beam's odds from its own training shots. On that sheet it completed **109 of 128** fresh trials (85.2%), against 98 for the strongest supplied baseline and none for the starter Q learner. The same trained agent then built on **six sheets it had never seen**, with no new training. It completed **297 of 384** trials, against 264 for the graph planner, which reads the true odds. Those starts were lucky for both. Over 6,000 fresh starts the lead is smaller but clear, 72.5% against 66.9%.

The agents also found a gap in the simulator's damage model. The RL agent checks for it from its own shots and changes its plan if the gap is closed.

## Target and difficulty

The target places three silicon atoms on alternating corners of one carbon hexagon, the repeating motif of a 2D silicon–carbide sheet.

| Setting | Value |
|---|---|
| Sheet | 4 × 3 cells, 48 sites |
| Target silicon sites | 15, 17, 29 |
| Protected carbon | 16 |
| Sensitive (fragile) sites | 6, 14, 18 |
| Start | Random, 4 hops from the target |
| Budget | 24 actions, 36 exposure units |

Site 17 has three neighbors: 16 is locked, and 6 and 18 are fragile. Unless silicon starts on site 17, it can only arrive through a fragile site. I chose these obstacles on purpose. On similar targets without fragile sites, the dose-aware baseline already matched my planner.

![Training sheet, agents and scenes from the explainer](explainer.png)

*Figure S1. Scenes from `explainer.gif`.*

## Reward

Reliability comes first, with a small price on beam use.

| Term | Weight |
|---|---:|
| Completed build | +10 |
| Each hop closer to the target | +1 |
| Damage | −5 |
| Each exposure unit | −0.15 |
| Each action | −0.02 |

I compared nine rewards with the same planner on the same 128 evaluation trials.

| Reward | Completed | Damaged | Mean exposure |
|---|---:|---:|---:|
| **Mine** | 84.4% | 14.8% | 15.3 |
| Completion only | 86.7% | 12.5% | 15.5 |
| Starter notebook's reward | 85.2% | 14.1% | 15.6 |
| Mine, no distance shaping | 85.2% | 14.8% | 15.2 |
| Mine, no completion bonus | 78.1% | 19.5% | 12.9 |
| Mine, no damage penalty | 78.9% | 21.1% | 14.0 |
| Mine, damage penalty ×4 | 86.7% | 10.2% | 16.0 |
| Mine, exposure penalty ×3 | 73.4% | 25.8% | 11.0 |
| Mine, exposure penalty ×7 | 72.7% | 27.3% | 9.2 |

The top five completion rates are within chance of each other. The clearest effect is the price on exposure: a higher price saves beam, but the agent then takes shorter, riskier routes.

![Reward comparison](rewards.png)

*Figure S2. Completion and damage for each reward.*

The best reward also depends on the target. On four mazes sealed by fragile sites, the ×4 damage penalty cut damage from 53% to 22% of trials but completion from 43% to 30%, because the agent ran out of budget. On four mazes with more walls, most rewards performed alike.

The exposure weight sets the trade-off. In an earlier tuning sweep of 1,000 trials per setting in the fast simulator, raising it from 0.15 to 0.6 cut mean exposure from 15.9 to 10.1 units and completion from 81.4% to 73.5%.

## Agents

**RL agent.**

1. **Shoot.** It fires 12,288 training shots in the hybrid JAX MD environment. Each shot tests the combination of site type and exposure tried least so far.
2. **Learn.** It counts the outcome of each shot, separately for ordinary and fragile sites and for 1, 2 and 3 exposure units. It also compares two damage rules: damage only where the beam aims, or also where a stray swap lands. In training, 133 stray swaps landed on fragile sites and none caused damage, so it settled on the first rule.
3. **Plan.** Backward induction finds the shot with the best chance of a completed build, for all 16,215 silicon layouts at every remaining budget.
4. **Act.** Each decision is a table lookup. For a new sheet, only step 3 is repeated.

The agent is told the target, which sites are fragile and how a swap moves the atoms. It never reads the published odds. These training shots never completed a build, so the goal is given rather than learned from the reward.

**Planner.** The reference with perfect knowledge. It reads the published odds, fits my reward from 1,536 training steps, and plans the same way.

## Results on my target

Hybrid JAX MD for training and evaluation. Training seed 17. 128 paired trials with 81 distinct starts, evaluation seed 20261216. All trials were valid. I had already seen results on these trials before building the final RL agent, but chose its settings with exact calculations over 10 other training seeds.

| Controller | Exact builds | Mean accuracy | Trials with damage | Mean exposure | Mean actions |
|---|---:|---:|---:|---:|---:|
| **RL agent** | **109/128 (85.2%)** | 90.9% | 18 | 15.82 | 9.07 |
| Planner, my reward | 108/128 (84.4%) | 90.6% | 19 | 15.31 | 8.65 |
| Planner, completion-only reward | 111/128 (86.7%) | 92.2% | 16 | 15.50 | 8.86 |
| Starter Q learner | 0/128 (0%) | 22.1% | 75 | 17.31 | 13.05 |
| Learned exposure | 74/128 (57.8%) | 71.9% | 54 | 10.67 | 4.72 |
| Random | 0/128 (0%) | 21.1% | 90 | 22.24 | 11.28 |
| Greedy | 52/128 (40.6%) | 61.2% | 67 | 9.40 | 9.40 |
| Dose-aware | 79/128 (61.7%) | 84.6% | 49 | 10.15 | 4.63 |
| Graph planner (baseline) | 98/128 (76.6%) | 84.1% | 30 | 11.87 | 5.43 |

![Results on my target](results.png)

*Figure S3. Results on the training target.*

The 95% intervals are 78–90% for the RL agent, 77–90% for the planner and 69–83% for the graph planner. From the same starts, the RL agent alone finished 19 builds and the graph planner alone 8 (p ≈ 0.05). It used 33% more exposure and 67% more actions.

**This is close to the limit.** With the true odds, the completion rate of any plan can be computed exactly. Averaged over 400 random starts, the best possible is 82.7% and the graph planner reaches 74.7%. The measured rates above are slightly lucky.

| Training shots | 96 | 384 | 1,536 | 4,096 | 12,288 |
|---|---:|---:|---:|---:|---:|
| RL agent, mean of 10 seeds | 76.8% | 78.4% | 80.0% | 82.2% | **82.6%** |
| Lowest to highest seed | 72–82% | 73–82% | 76–83% | 81–83% | 82.5–82.7% |

My first version mixed random and greedy shots, then followed its own plan. Testing the least-tried shot instead helped at 192 shots, but made no difference at 1,536. The gain came from more shots. With 12,288 shots the first version averages 81.9%.

## New sheets, no new training

The RL agent trained on my target planned for six unseen sheets. They are the first two of each type in the maze study, so I did not pick them by result. Each had 64 paired hybrid trials.

| Completed builds | RL agent | Planner, true odds | Graph planner, true odds |
|---|---:|---:|---:|
| More walls 1 | 86% | 86% | 80% |
| More walls 2 | 92% | 92% | 89% |
| Sealed by fragile sites 1 | 52% | 45% | 31% |
| Sealed by fragile sites 2 | 55% | 58% | 34% |
| Larger sheet, 4 Si, 1 | 89% | 89% | 89% |
| Larger sheet, 4 Si, 2 | 91% | 91% | 89% |
| **All six** | **77.3%** | 76.8% | 68.8% |

![Results on six new sheets](transfer.png)

*Figure S4. Completed builds on the six new sheets.*

From the same starts, the RL agent alone finished 50 builds and the graph planner alone 17 (p < 0.001). Most of the gain is on the sealed sheets. The planner with the true odds did no better than the RL agent (10 to 8).

**Fresh starts.** I repeated this test in the fast simulator with 1,000 new starts on each sheet (`improved_agent/paper_agents.py`). The lead is 5.6 points (95% interval 4.6 to 6.6, within these six sheets), smaller than the 8.6 points above. The lead on one "more walls" sheet and one larger sheet is close to zero.

| Completed builds, 1,000 fresh starts per sheet | RL agent | Graph planner, true odds |
|---|---:|---:|
| More walls 1 | 82.1% | 76.1% |
| More walls 2 | 87.1% | 86.8% |
| Sealed by fragile sites 1 | 47.0% | 35.0% |
| Sealed by fragile sites 2 | 45.4% | 31.2% |
| Larger sheet, 4 Si, 1 | 87.0% | 87.1% |
| Larger sheet, 4 Si, 2 | 86.5% | 85.2% |
| **All six** | **72.5%** | 66.9% |

On all 30 random mazes, with 150 paired trials each in the fast simulator and a separate training run on my target for every maze, the RL agent led:

- the graph planner by 6.3 points (95% interval 3.8 to 8.9)
- a graph planner tuned for each maze by 4.4 (2.4 to 6.6)
- a tuned graph planner with an exact lookahead step by 1.3 (−0.2 to 2.9)

## Harder tests of the planner

`robustness_study.py` draws 30 random mazes in four tiers and runs 150 paired trials per controller on each, plus my target. It uses the fast simulator. I repeated 480 trials with JAX MD and every event matched. No maze was dropped because of its results.

| Completed builds | My target | More walls | Sealed by fragile sites | Sealed, tight budget | Larger sheet, 4 Si |
|---|---:|---:|---:|---:|---:|
| **Planner** | 81% | 82% | 42% | 30% | 83% |
| Tuned graph planner + lookahead | 76% | 80% | 43% | 27% | 82% |
| Tuned graph planner | 76% | 80% | 35% | 26% | 80% |
| Graph planner | 69% | 79% | 30% | 25% | 78% |
| Dose-aware | 45% | 72% | 23% | 22% | 73% |

![30 random mazes](robustness.png)

*Figure S5. The 30 mazes, for the planner and the first version of the RL agent.*

- **Stronger baselines.** Over the 30 mazes, the planner led the graph planner by 6.0 points (95% interval 4.1 to 7.8). It led a version tuned for each maze by 4.1 (2.5 to 5.7), and one that adds an exact lookahead step by only 1.0 (0.0 to 2.1).
- **Training seeds.** The planner found the same plan with all 8 seeds, because it is given the probabilities.
- **Other learners.** A PPO network completed 0–1% after 100,000 steps on each of 5 seeds. I did little tuning, so this does not show that PPO cannot learn the task.

## Findings

**The agents found a loophole.** Aiming at a fragile site carries a 23–42% damage risk. A one-unit shot at an ordinary site carries 0.8%, plus a 17% chance that the silicon lands on a different neighbor. The simulator sets damage by where the beam is aimed, not where the atom lands. My agents therefore fire weak shots at safe carbons and wait for a stray swap to put the silicon on a fragile site.

- In the evaluation, 45 of the planner's 47 moves onto fragile sites were stray swaps, and 43 of the RL agent's 47. For the graph planner it was 1 of 34.
- When I re-planned the planner with no credit for these stray landings, completion fell from 81.4% to 75.8% over 1,000 fast-simulator trials, close to the graph planner's 74.2%.
- On the 30 harder mazes, I also tested a stricter rule where a stray swap onto a fragile site can cause damage. The planner then fell 4.2 points behind a graph planner tuned for that rule. A completion-only plan made for the rule led by 1.8 (0.4 to 3.4).

**The RL agent checks which rule holds.** It compares the stray landings it has seen with both rules. It picked the right rule in all 60 maze training runs, 30 under each rule, and all 10 seeds on my target under each rule.

| Completed builds under the stricter rule | My target | 30 mazes, lead over the tuned graph planner |
|---|---:|---:|
| **RL agent** | 75.9% | +1.8 points (−0.1 to 3.6) |
| Planner, not re-planned | 68.7% | −4.2 (−6.6 to −1.8) |
| Graph planner | 74.1% | −0.4 |
| Best possible | 76.1% | |

On my target these are exact averages. In 128 hybrid trials under the stricter rule, the RL agent built 102 and the graph planner 98, which could be chance. So the RL agent keeps up when the gap is closed, but most of its advantage disappears.

The stray-swap strategy follows the rules of the environment, but I would not expect the same benefit in a real microscope. Setting damage risk by the landing site as well as the aim point would close the gap.

## A failure

In one trial, silicon started on sites 14, 19 and 30. The RL agent filled sites 15 and 29 in two shots and brought the third atom around to site 30. It then spent nine commands moving silicon between sites 29 and 30, waiting for a stray swap onto fragile site 18. The swap came and only the final move into site 17 remained, but that shot caused damage. It had used 27 exposure units. From the same start, the graph planner aimed at site 18 directly and finished in 4 actions and 10 units. Waiting for stray swaps helps on average, but adds exposure and chances to fail.

## Recovering when the beam changes

The simulator has a second table of beam odds. I trained on one table and switched to the other.

**Method.** The agent is told when to test. It fires N test shots, then weighs, for each of the six kinds of shot, whether the odds are unchanged or new. It replaces only the odds that look changed and plans again.

- **Even:** fire the least-tried kind of shot, as in training.
- **Task-aware:** fire mostly the kinds of shot that the current plan uses, with 5% of the weight shared across all six kinds. Mehta et al. maximize information about the best trajectory instead, so this is a simple stand-in.
- **Forget:** learn from the test shots alone. Alami et al. also drop older data, but detect the change themselves.
- **Posterior sampling:** no test shots. At 13 checkpoints during 128 builds, plan with odds drawn from the agent's belief. Osband et al. draw a new sample every episode.

![Completed builds after the beam changed](improved_agent/bond_ideas.png)

*Figure S6. Completed builds after the beam changed. Left: exact averages. Right: hybrid JAX MD.*

| Exact average after learning | Other beam table | Worst run | Same beam (no change) | Runs |
|---|---:|---:|---:|---:|
| No new learning | 67.0% | | 82.7% | 1 |
| Learns while building | 77.5% | 72.5% | 82.0% | 8 |
| Posterior sampling | 77.6% | 73.6% | not run | 8 |
| Forget, 384 even shots | 76.3% | 73.6% | 79.4% | 8 |
| Update, 384 even shots, first test | 75.1% | 72.8% | 82.7% | 8 |
| Update, 384 task-aware shots, first test | 78.0% | 72.5% | 82.6% | 8 |
| Update, 384 even shots, new seeds | 77.5% | 62.4% | not run | 16 |
| Update, 384 task-aware shots, new seeds | 78.8% | 64.4% | not run | 16 |
| Best possible | 80.0% | | 82.7% | |

I chose 384 task-aware shots as the best of four setups, so I repeated the exact test with 16 new seeds. The recovery held. The completion gain over even shots did not: +1.4 ± 3.4 points. The saving in damaged test sheets did: 12 against 58.

| Hybrid JAX MD, other beam table, 128 builds | Completed | Mean exposure | Learning runs |
|---|---:|---:|---:|
| No new learning | 74.2% | 18.3 | 1 |
| Learns while building | 75.0% | 14.3 | 1 |
| 96 even test shots | 72.9% | 17.5 | 4 |
| 96 task-aware test shots | 76.4% | 14.8 | 4 |
| 384 even test shots | 78.9% | 12.9 | 4 |
| **384 task-aware test shots** | **83.2%** | 9.6 | 4 |
| Graph planner, true odds | 79.7% | 8.3 | |

All hybrid rows use the same 128 starts. The 384 task-aware shots gained 9.0 ± 6.5 points over no new learning. The differences from the graph planner (3.5 ± 6.1) could be chance.

**Where it does not help.** On two beams I made up, 384 task-aware shots gave 60.1% on the weaker one (62.5% with no new learning, 65.1% possible) and 70.3% on the harsher one (70.6% and 71.5%).

## How Valency MCP Bond was used

Bond was connected to my coding assistant. The calls were made on 17 December 2026.

| Bond call | Query, shortened | What I used |
|---|---|---|
| Semantic search | Automated beam control to move silicon in graphene | Narasimha et al. Also returned Schwarzer, Vasudevan and Chen et al., which I already knew |
| Semantic search | Model-based RL that detects changed transition odds | Alami et al. |
| Semantic search | Posterior sampling with a prior over models | Osband et al. (first result) |
| Semantic search | Collect only the data needed for a good policy | Mehta et al. (first result) |
| Citing papers | Who cites Schwarzer et al.? | Wu et al. |
| Paper by ID | Wu et al. | Abstract and authors |
| Semantic search | Autonomous defect fabrication with an electron beam | Confirmed Wu et al. as the closest recent work |

Bond supplied the papers, abstracts and citation links. The full texts came from arXiv. The experiments, code and numbers are from this project. The test of unchanged against changed odds was in my code before I used Bond.

## Limitations

- The exchange and damage rates are synthetic, and exposure units have no conversion to beam time.
- MD checks each swap for only 1 fs, so it does not establish long-term stability.
- The RL agent learns the outcome probabilities, but it is told which sites are fragile.
- The new sheets share the beam odds of my target. The results show transfer to new layouts, not to new physics. With different odds the agent needs new shots (see "Recovering when the beam changes").
- Exact planning works here because there are only three silicon atoms. Larger targets, such as the 4 Si tier above, need a truncated set of layouts.

## Reproduce

Run `hackathon/starter_optimized.ipynb` from top to bottom, about 8 minutes on an 8-core CPU. To replay the saved agents, extract `fabrication.zip` and run `python fabrication_policy.py` in that folder. To repeat the changed-beam study, run `few_shots.py`, `bond_ideas.py` and `bond_figure.py` in `improved_agent/`, about 20 minutes in total.

The repository [README](../README.md) lists the other scripts and files.
