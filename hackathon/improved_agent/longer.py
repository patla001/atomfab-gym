"""Longer training for the improved agent: 4,096 and 12,288 directed shots, 10 seeds, both damage rules.

    python longer.py      # writes longer.json and prints mean and range of exact completion on the ring

Run after improved_agent.py.
"""
from improved_agent import *
SIZES=(4096,12288)
def job(rule, seed):
    """Train once to 12,288 shots, then score the plan from the odds learned at each size. Exact, on the ring."""
    _, model, rows, kernels = ring_setup()
    learned = directed_training(ring_env(rule, seed), max(SIZES), seed, SIZES)
    return dict(kind="longer", rule=rule, seed=seed, improved={s: float(exact(kernels[rule], plan(model, b))[rows].mean()) for s, b in learned.items()},
                landing={s: b["landing_rule"] for s, b in learned.items()})
if __name__=="__main__":
    # 2 rules x 10 seeds, 6 at a time
    jobs=[(r,s) for r in RULES for s in range(1,11)]
    with ProcessPoolExecutor(6, mp_context=get_context("spawn")) as pool: out=list(pool.map(job,*zip(*jobs)))
    (HERE/"longer.json").write_text(json.dumps(out))
    for r in RULES:
        for s in SIZES:
            v=100*np.array([o["improved"][s] for o in out if o["rule"]==r]); print(r,s,f"mean {v.mean():.1f} range {v.min():.1f} to {v.max():.1f}")
