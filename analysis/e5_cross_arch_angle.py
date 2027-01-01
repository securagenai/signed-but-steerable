"""Angle between the x86 and ARM FP32 embeddings in double precision (exploratory; PROTOCOL.md deviations log).

The FP32-noise tolerance of the paper, cos = 0.99999976 (0.04 degrees), is the lowest cosine between the x86
and ARM FP32 embeddings of the 1,745 SQuAD windows (all-MiniLM-L6-v2, ONNX Runtime) when the cosine itself is
computed in single precision (results/e5/cross_arch.json). This script separates the two contributions:
  - the lowest single-precision cosine of an ARM vector with the x86 vector and with itself (the second one
    contains no cross-architecture difference, only rounding of the dot product and of the norm),
  - the angle between the two vectors in double precision, 2 asin(||a - b|| / 2) for normalised a and b,
  - the queries whose margin (results/e7/margins) is not above the largest such angle, per corpus and model.
Writes results/e5/cross_arch_angle.json. Usage: python analysis/e5_cross_arch_angle.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ragtrust.paths import RESULTS, write_json  # noqa: E402

x86 = np.load(RESULTS / "e7" / "vectors_x86_ort-fp32.npy").astype(np.float32)
arm = np.load(RESULTS / "e5" / "vectors_ort-fp32.npz")["W"].astype(np.float32)
assert x86.shape == arm.shape


def unit(v):
    v = v.astype(np.float64)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


angle = np.degrees(2 * np.arcsin(np.linalg.norm(unit(x86) - unit(arm), axis=1) / 2))
worst = float(angle.max())
exposed = {}
for f in sorted((RESULTS / "e7" / "margins").glob("*.npz")):
    m = np.degrees(np.load(f)["margins"].astype(np.float64))
    exposed[f.stem] = {"n": int(len(m)), "margin_zero": int((m <= 0).sum()),
                       "margin_up_to_largest_angle": int((m <= worst).sum()),
                       "smallest_positive_margin_deg": float(m[m > 0].min())}
res = {
    "n_windows": int(len(arm)), "dim": int(arm.shape[1]),
    "max_abs_coordinate_diff": float(np.abs(x86.astype(np.float64) - arm).max()),
    "float32_cosine_min_x86_vs_arm": float((x86 * arm).sum(1).min()),
    "float32_cosine_min_arm_vs_itself": float((arm * arm).sum(1).min()),
    "tolerance_used_deg": float(np.degrees(np.arccos(0.99999976))),
    "angle_deg_double_precision": {"max": worst, "median": float(np.median(angle))},
    "exposure_at_largest_angle": exposed,
}
write_json(RESULTS / "e5" / "cross_arch_angle.json", res)
print(res)
