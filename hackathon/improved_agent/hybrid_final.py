"""Final agent in hybrid JAX MD on the 128 submission starts, under both rules. Uses the odds learned in hybrid training."""
from hybrid_ring import *

def final(rule):
    """Plan with the odds from hybrid training in final.json, then play the 128 starts in hybrid JAX MD."""
    learned = next(r for r in json.loads((HERE / "final.json").read_text()) if r["kind"] == "hybrid_training" and r["rule"] == rule)["learned"]
    obs, model, rows, kernels = ring_setup()
    table = plan(model, learned)
    index = {tuple(map(int, s)): i for i, s in enumerate(model.states)}
    policy = study.TablePolicy(index, table, baseline("greedy"))
    design, settings = study.make_maze("ring", 0)
    return dict(name="final", rule=rule, learned=learned, value=float(exact(kernels[rule], table)[rows].mean()), trials=trials(policy, rule, design, settings))

if __name__ == "__main__":
    with ProcessPoolExecutor(2, mp_context=get_context("spawn")) as pool:
        done = list(pool.map(final, RULES))
    (HERE / "hybrid_final.json").write_text(json.dumps(done))
    # Compare with hybrid_ring.json on the same starts. w: only the final agent built it, l: only the other did.
    # A two-sided sign test on w and l gives the p value.
    old = {(d["rule"], d["name"]): d["trials"] for d in json.loads((HERE / "hybrid_ring.json").read_text())}
    for d in done:
        t = d["trials"]
        print(d["rule"], "built", sum(x["success"] for x in t), "damaged", sum(x["damaged"] for x in t), "exposure", round(np.mean([x["exposure"] for x in t]), 2),
              "actions", round(np.mean([x["actions"] for x in t]), 2), "exact", round(100 * d["value"], 1))
        from scipy.stats import binomtest
        for o in ("graph", "submitted"):
            w = sum(x["success"] and not y["success"] for x, y in zip(t, old[d["rule"], o])); l = sum(y["success"] and not x["success"] for x, y in zip(t, old[d["rule"], o]))
            print("   vs", o, w, l, "p", round(binomtest(w, max(w + l, 1)).pvalue, 4), "same starts", all(x["start"] == y["start"] for x, y in zip(t, old[d["rule"], o])))
