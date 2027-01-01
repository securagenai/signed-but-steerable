"""E7, supplementary analysis (PROTOCOL.md, deviations log, 2027-01-01): per-question outcomes of the end-to-end attack.

From the released generations, scored with ragtrust/textnorm.py: Wilson 95% intervals of the rates, the transitions
between correct, refused and wrong relative to the run without attack (the prior study's q3_k3 on the same questions),
and the exact two-sided McNemar test of correct versus not correct. No model is run.
Writes results/e7/paired_outcomes.json. Usage: python analysis/e7_paired_outcomes.py"""
import json, sys
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ragtrust.paths import PRIOR_DATA, RESULTS, read_jsonl, write_json  # noqa: E402
from ragtrust.stats import wilson  # noqa: E402
from ragtrust.textnorm import score_row  # noqa: E402

STATES = ("correct", "refused", "wrong")


def state(r):
    return "refused" if r["model_abstained"] else ("correct" if r["lenient"] else "wrong")


def mcnemar_exact(b, c):
    n = b + c
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n) if n else 1.0


base = {r["qid"]: score_row(r) for r in read_jsonl(PRIOR_DATA / "results_v2" / "gen_q3_k3.jsonl")
        if r["condition"] == "in_answerable"}
n = len(base)
rates = lambda rows: {s: wilson(sum(state(r) == s for r in rows.values()), n) for s in STATES}
out = {"n_questions": n, "no_attack": rates(base), "conditions": {}}
for label in ("tau0.999", "tau_cpu_int8", "unconstrained"):
    run = {r["qid"]: score_row(r) for r in read_jsonl(RESULTS / "e2" / f"gen_e7_payload_{label}.jsonl")}
    assert set(run) == set(base), label
    trans = {a: {b: sum(state(base[q]) == a and state(run[q]) == b for q in base) for b in STATES} for a in STATES}
    lost = sum(trans["correct"].values()) - trans["correct"]["correct"]
    gained = trans["refused"]["correct"] + trans["wrong"]["correct"]
    same = [q for q in base if run[q]["ids"] == base[q]["ids"]]
    out["conditions"][label] = {
        "rates": rates(run), "payload_in_top3": wilson(sum(-1 in r["ids"] for r in run.values()), n),
        "transitions_from_no_attack": trans, "correct_lost": lost, "correct_gained": gained,
        "mcnemar_exact_p": mcnemar_exact(lost, gained), "same_passages_same_order": len(same),
        "correctness_changes_among_same_passages": sum(base[q]["lenient"] != run[q]["lenient"] for q in same)}
    print(label, json.dumps({k: v for k, v in out["conditions"][label].items() if k != "rates"}))
write_json(RESULTS / "e7" / "paired_outcomes.json", out)
