"""Checks that the installed NumPy computes the verifier's elementary operations correctly (small arrays and
large arrays, which take the vectorised SIMD code paths), against plain Python arithmetic."""
import math, sys
import numpy as np
print("python", sys.version.split()[0], "numpy", np.__version__, "from", np.__file__)
vals = [137.500006, 107.500014, 2.3, 9.49, 5.5, 149.500007, 0.0, 254.6]
ref = [math.floor(v) if v - math.floor(v) >= 0.5 else math.floor(v) + 1 for v in vals]
ok = True
for n in (len(vals), 50000 * len(vals)):
    t = np.resize(np.array(vals), n).reshape(-1, len(vals))
    f = t - np.floor(t)
    alt = np.where(f >= 0.5, np.floor(t), np.floor(t) + 1)
    code = np.floor(t + 0.5)
    good = bool((alt == np.array(ref)).all()) and bool((code == np.array([math.floor(v + 0.5) for v in vals])).all())
    near = (np.abs(f - 0.5) < 1e-4)
    good = good and bool((near == np.array([abs((v - math.floor(v)) - 0.5) < 1e-4 for v in vals])).all())
    print(f"{n:>8d} elements: {'OK' if good else 'WRONG RESULTS'}")
    ok &= good
print("NUMPY SANITY:", "PASS" if ok else "FAIL")
