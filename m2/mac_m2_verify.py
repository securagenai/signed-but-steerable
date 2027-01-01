"""Apple M2 re-measurement with the reference verifier (codeverify.py): ambiguity is decided ONLY from the
verifier's own recomputation; the stored codes are the publisher's; acceptance allows a neighbouring code
only where the verifier sees ambiguity; accepted vectors are canonicalised to the verifier's codes.

Uses the vectors already computed by mac_m2_codes.py (./vecs/{minilm,bge_m3}_{cpu,mps}.npy), in both
directions: publisher on the Metal GPU and verifier on the CPU, and the reverse. Codebooks are trained on
the publisher's vectors. Guard widths are scanned (SQ and binary in value units; PQ in squared-distance
units, which are not comparable), and for each width we report the share of honest vectors accepted
(Wilson 95% interval), the share of vectors that needed at least one guard exception, the largest number
of exceptions in a vector, and the share of entries the verifier marks ambiguous.
Writes ./results_m2_verify.json. Usage: python mac_m2_verify.py"""
import json, math
from pathlib import Path

import numpy as np

from codeverify import PQ, SQ, Binary, verify

HERE = Path(__file__).resolve().parent
EPS_VALUE = [0.0, 1e-7, 3e-7, 1e-6, 3e-6, 1e-5, 3e-5]
EPS_PQ = [0.0, 1e-7, 1e-6, 1e-5, 1e-4]


def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [p, max(0.0, c - h), min(1.0, c + h)]


res = {"verifier": "codeverify.py (verifier-side ambiguity, neighbour-only acceptance, canonicalisation)", "models": {}}
for key in ("minilm", "bge_m3"):
    V = {d: np.load(HERE / "vecs" / f"{key}_{d}.npy").astype(np.float64) for d in ("cpu", "mps")}
    res["models"][key] = {}
    for pub, ver in (("mps", "cpu"), ("cpu", "mps")):
        P, R = V[pub], V[ver]
        n = len(P)
        out = {"n": n, "float_max_abs_diff": float(np.abs(P - R).max()), "schemes": {}}
        for name, q, grid in (("SQ8", SQ(8).fit(P), EPS_VALUE), ("SQ4", SQ(4).fit(P), EPS_VALUE),
                              ("PQ", PQ().fit(P), EPS_PQ), ("binary", Binary(), EPS_VALUE)):
            stored = q.encode(P)
            rows = {}
            for eps in grid:
                r = verify(stored, R, q, eps)
                acc = int(r["accept"].sum())
                rows[f"{eps:g}"] = {"accepted": wilson(acc, n), "vectors_with_exceptions": float((r["exceptions_per_vector"] > 0).mean()),
                                    "max_exceptions_in_a_vector": int(r["exceptions_per_vector"].max()),
                                    "ambiguous_entry_share": r["ambiguous_entry_share"]}
            first_full = next((e for e in grid if rows[f"{e:g}"]["accepted"][0] == 1.0), None)
            out["schemes"][name] = {"by_eps": rows, "smallest_tested_eps_with_all_accepted": first_full}
            line = "  ".join(f"{e:g}:{rows[f'{e:g}']['accepted'][0]:.5f}" for e in grid)
            print(f"{key:7s} {pub}->{ver} {name:6s} accepted by eps  {line}   (smallest eps with 100%: {first_full})", flush=True)
        res["models"][key][f"{pub}_to_{ver}"] = out
json.dump(res, open(HERE / "results_m2_verify.json", "w"), indent=1)
print("written", HERE / "results_m2_verify.json")
