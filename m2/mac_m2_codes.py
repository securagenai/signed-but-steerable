"""Code-level verification and determinism on Apple Silicon (MacBook Air M2): an independent third platform.

Self-contained (no project package needed). Same corpus, models and settings as the desktop scale run
(desktop/vecdb_code_verify_scale.py): BEIR FiQA (57,638 documents); all-MiniLM-L6-v2 at 128 tokens on all
documents; BGE-M3 at 512 tokens on the same seeded 5,000-document subset. Each model is run on the M2 CPU
(verifier) and on the M2 GPU through Metal/MPS (publisher), FP32.
  1. Determinism on 256 documents: repeats, batch 1 vs 32, CPU and MPS.
  2. Code-level verification MPS (publisher, codebooks trained) vs CPU (verifier): SQ8, SQ4, PQ, binary;
     share of vectors with identical codes and with a guard band of 1e-6 and 1e-5, with Wilson intervals.
  3. The resolved Hugging Face revision of each model is recorded, so the vectors can later be compared
     with the x86 desktop and the Raspberry Pi only if the model files are identical.
Vectors are saved under ./vecs for that later comparison. Writes ./results_m2.json.
Usage: python mac_m2_codes.py [--n-bge 5000]"""
import argparse, io, json, math, platform, random, time, urllib.request, zipfile
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--n-bge", type=int, default=5000)
ap.add_argument("--seed", type=int, default=20261101)
a = ap.parse_args()
import torch  # noqa: E402
from sentence_transformers import SentenceTransformer  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA, VECS = HERE / "data", HERE / "vecs"
DATA.mkdir(exist_ok=True); VECS.mkdir(exist_ok=True)
root = DATA / "fiqa"
if not (root / "corpus.jsonl").exists():
    print("downloading BEIR FiQA ...", flush=True)
    with urllib.request.urlopen("https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/fiqa.zip", timeout=600) as r:
        zipfile.ZipFile(io.BytesIO(r.read())).extractall(DATA)
docs = []
for line in open(root / "corpus.jsonl"):
    d = json.loads(line)
    docs.append((d.get("title", "") + " " + d.get("text", "")).strip())
idx_bge = sorted(random.Random(a.seed).sample(range(len(docs)), min(a.n_bge, len(docs))))
MODELS = {"minilm": ("sentence-transformers/all-MiniLM-L6-v2", 128, list(range(len(docs))), 256),
          "bge_m3": ("BAAI/bge-m3", 512, idx_bge, 32)}
DEVICES = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])


def wilson(k, n, z=1.959964):
    if n == 0:
        return [float("nan")] * 3
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [p, max(0.0, c - h), min(1.0, c + h)]


def revision(name):
    try:
        from huggingface_hub import model_info
        return model_info(name).sha
    except Exception as e:
        return f"unknown ({type(e).__name__})"


def load(key, device):
    hf, msl, _, _ = MODELS[key]
    m = SentenceTransformer(hf, device=device)
    m.max_seq_length = msl
    return m


def embed(m, texts, bs):
    return m.encode(texts, batch_size=bs, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)


def same(x, y):
    return {"bit_identical": bool(np.array_equal(x, y)), "max_abs_diff": float(np.abs(x.astype(np.float64) - y).max())}


res = {"machine": platform.platform(), "chip": platform.processor(), "torch": torch.__version__,
       "devices": DEVICES, "n_docs": len(docs), "models": {}}
for key, (hf, msl, idx, bs) in MODELS.items():
    rev = revision(hf)
    texts = [docs[i] for i in idx]
    out = {"hf": hf, "revision": rev, "n_vectors": len(texts), "determinism": {}, "vectors": {}}
    V = {}
    for dev in DEVICES:
        m = load(key, dev)
        probe = texts[:256]
        r1, r2 = embed(m, probe, 32), embed(m, probe, 32)
        b1 = embed(m, probe, 1)
        out["determinism"][dev] = {"repeat_batch32": same(r1, r2), "batch1_vs_batch32": same(b1, r1)}
        f = VECS / f"{key}_{dev}.npy"
        if f.exists():
            V[dev] = np.load(f)
        else:
            t0 = time.time()
            V[dev] = embed(m, texts, bs)
            np.save(f, V[dev])
            out["vectors"][dev] = {"seconds": time.time() - t0}
        del m
        if dev == "mps":
            torch.mps.empty_cache()
        print(f"{key} {dev}: determinism {out['determinism'][dev]}", flush=True)
    if len(DEVICES) == 2:
        G, C = V["mps"], V["cpu"]           # publisher on the GPU, verifier on the CPU
        n = len(G)
        out["float_max_abs_diff_mps_vs_cpu"] = float(np.abs(G.astype(np.float64) - C).max())
        lo, hi = G.min(0), G.max(0)
        sch = {}

        def sq(V_, bits):
            nn = 2 ** bits - 1
            t = (V_ - lo) / np.maximum(hi - lo, 1e-12) * nn
            return np.clip(np.floor(t + 0.5), 0, nn).astype(np.int32), np.abs((t - np.floor(t)) - 0.5) * (hi - lo) / nn

        for name, bits in (("SQ8", 8), ("SQ4", 4)):
            cg, dist = sq(G, bits)
            cc, _ = sq(C, bits)
            diff = cg != cc
            r = {"identical": wilson(int((~diff.any(1)).sum()), n)}
            for eps in (1e-6, 1e-5):
                near = dist < eps
                r[f"guard_eps{eps:g}"] = wilson(int((~(diff & ~near).any(1)).sum()), n)
            sch[name] = r
        from sklearn.cluster import MiniBatchKMeans
        tr = G[np.random.default_rng(0).choice(n, min(n, 20000), replace=False)]
        cg_l, cc_l, gap_l = [], [], []
        for j in range(0, G.shape[1], 8):
            km = MiniBatchKMeans(n_clusters=256, n_init=1, max_iter=100, batch_size=4096, random_state=0).fit(tr[:, j:j + 8])
            c = km.cluster_centers_
            for X, dest, keep_gap in ((G, cg_l, True), (C, cc_l, False)):
                x = X[:, j:j + 8]
                d = (x * x).sum(1, keepdims=True) - 2 * x @ c.T + (c * c).sum(1)[None]
                dest.append(np.argmin(d, 1))
                if keep_gap:
                    two = np.partition(d, 1, axis=1)[:, :2]
                    gap_l.append(np.abs(two[:, 1] - two[:, 0]))
        cg, cc, gap = np.stack(cg_l, 1), np.stack(cc_l, 1), np.stack(gap_l, 1)
        diff = cg != cc
        r = {"identical": wilson(int((~diff.any(1)).sum()), n)}
        for eps in (1e-6, 1e-5):
            r[f"guard_eps{eps:g}"] = wilson(int((~(diff & ~(gap < eps)).any(1)).sum()), n)
        sch["PQ"] = r
        diff = (G > 0) != (C > 0)
        sch["binary"] = {"identical": wilson(int((~diff.any(1)).sum()), n),
                         "guard_eps1e-06": wilson(int((~(diff & ~(np.abs(G) < 1e-6)).any(1)).sum()), n),
                         "guard_eps1e-05": wilson(int((~(diff & ~(np.abs(G) < 1e-5)).any(1)).sum()), n)}
        out["code_verification_mps_vs_cpu"] = sch
        print(f"{key}: {n} vectors, max |MPS - CPU| = {out['float_max_abs_diff_mps_vs_cpu']:.2e}  (revision {rev[:12]})")
        for s, r in sch.items():
            print(f"   {s:7s} identical {r['identical'][0]:.5f} [{r['identical'][1]:.5f}, {r['identical'][2]:.5f}]  "
                  f"guard 1e-6 {r['guard_eps1e-06'][0]:.5f}  guard 1e-5 {r['guard_eps1e-05'][0]:.5f}", flush=True)
    res["models"][key] = out
json.dump(res, open(HERE / "results_m2.json", "w"), indent=1)
print("results written to", HERE / "results_m2.json")
