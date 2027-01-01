# Apple M2 run (third platform)

Scripts as they ran on a MacBook Air (M2) on 1 November 2026, unchanged. They are self-contained and use their own
folder for inputs and outputs.

- `mac_m2_codes.py` embeds BEIR FiQA on the M2 CPU and, through Metal, on its GPU (MiniLM on 57,638 documents, BGE-M3 on
  the seeded 5,000), measures determinism on 256 documents and writes `results_m2.json` and `vecs/*.npy`. It records the Hugging Face
  revision of each model but does not pass it when loading the model; both recorded revisions equal those in `pins.json`.
- `mac_m2_verify.py` runs the reference verifier on those vectors in both directions, with the SQ and PQ quantisers fitted
  to the publisher's vectors, and writes `results_m2_verify.json`.
- `numpy_sanity.py` is the NumPy check mentioned in the deviations log of `PROTOCOL.md` (entry of 2026-11-01).

Released outputs, in `results/e7/m2/`:
- `results_m2_verify.json`: the Apple M2 columns of the code-level verification table.
- `results_m2.json`: determinism, embedding times and model revisions. Its `code_verification_mps_vs_cpu` blocks come from
  the earlier, publisher-side method and are superseded by `results_m2_verify.json`.
- `vectors_sha256.txt`: SHA-256 of the four vector files (about 208 MB), which are derived from BEIR FiQA and not included.

To run: copy `ragtrust/codeverify.py` next to these scripts (the run used that exact file), then
`python mac_m2_codes.py` and `python mac_m2_verify.py`.
