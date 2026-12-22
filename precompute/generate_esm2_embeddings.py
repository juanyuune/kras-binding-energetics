"""
generate_esm2_embeddings.py
===========================
Writes the per-variant ESM-2 embeddings read by precompute_paired_tensor.py.

For each variant of the master table (and for the wild-type sequence) the script
runs ESM-2 650M (esm2_t33_650M_UR50D, fair-esm), takes the layer-33
representation of residues 1..L (start and end tokens removed), and saves it as a
pickled float32 array of shape (L, 1280), one sequence per forward pass.

Output layout (the layout that precompute_paired_tensor.py expects):
  <out_dir>/WT_KRAS.esm2
  <out_dir>/train/<variant>.esm2        (partitions fold_0 .. fold_3)
  <out_dir>/val/<variant>.esm2          (fold_4)
  <out_dir>/test_random/<variant>.esm2
  <out_dir>/test_bio/<variant>.esm2     (test_curated)

This is a re-implementation written after the original embedding script was
lost. Use --compare_dir to check its output against embeddings that already
exist.

Run:
  python precompute/generate_esm2_embeddings.py \
    --master_csv data/kras_master_table.csv \
    --out_dir    emb_new/ \
    --compare_dir emb/
"""
import argparse
import os
import pickle

import numpy as np
import pandas as pd
import torch
import esm

FOLDER = {
    "fold_0": "train", "fold_1": "train", "fold_2": "train", "fold_3": "train",
    "fold_4": "val", "test_random": "test_random",
    "test_curated": "test_bio", "test_bio": "test_bio",
}

parser = argparse.ArgumentParser()
parser.add_argument("--master_csv", required=True)
parser.add_argument("--out_dir", required=True)
parser.add_argument("--compare_dir", default=None,
                    help="Existing embedding folder to compare each new file with")
parser.add_argument("--limit", type=int, default=None,
                    help="Only embed this many variants per folder (for a test run)")
parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
parser.add_argument("--overwrite", action="store_true")
args = parser.parse_args()

m = pd.read_csv(args.master_csv)
m["folder"] = m["partition"].map(FOLDER)
if m["folder"].isna().any():
    raise SystemExit("Unknown partition values: " + str(sorted(m.loc[m["folder"].isna(), "partition"].unique())))

# wild-type sequence: undo the substitution in every variant and require one answer
wt_seqs = set()
for seq, pos, wt in zip(m["mutant_sequence"], m["position"], m["wt_aa"]):
    s = list(seq)
    s[int(pos) - 1] = wt
    wt_seqs.add("".join(s))
if len(wt_seqs) != 1:
    raise SystemExit(f"Variants imply {len(wt_seqs)} different wild-type sequences")
wt_seq = wt_seqs.pop()
print("WT length", len(wt_seq))

model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
model.eval().to(args.device)
convert = alphabet.get_batch_converter()


def embed(seq: str) -> np.ndarray:
    _, _, tokens = convert([("s", seq)])
    with torch.no_grad():
        rep = model(tokens.to(args.device), repr_layers=[33])["representations"][33]
    return rep[0, 1:len(seq) + 1].cpu().numpy().astype(np.float32)


def save(arr: np.ndarray, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(arr, f, protocol=4)


def compare(new_path: str, old_path: str, tag: str) -> float:
    if not os.path.exists(old_path):
        print(f"  {tag}: no stored file to compare")
        return float("nan")
    with open(old_path, "rb") as f:
        old = pickle.load(f)
    old = next(iter(old.values())) if isinstance(old, dict) else old
    old = np.array(old, dtype=np.float32).squeeze()
    with open(new_path, "rb") as f:
        new = pickle.load(f)
    if old.shape != new.shape:
        print(f"  {tag}: SHAPE old {old.shape} new {new.shape}")
        return float("nan")
    d = float(np.abs(old - new).max())
    print(f"  {tag}: max abs diff {d:.3g}  bytes old {os.path.getsize(old_path)} new {os.path.getsize(new_path)}")
    return d


jobs = [("WT_KRAS", wt_seq, os.path.join(args.out_dir, "WT_KRAS.esm2"),
         os.path.join(args.compare_dir, "WT_KRAS.esm2") if args.compare_dir else None)]
for folder, g in m.groupby("folder"):
    if args.limit:
        g = g.head(args.limit)
    for _, r in g.iterrows():
        rel = os.path.join(folder, r["variant"] + ".esm2")
        jobs.append((r["variant"], r["mutant_sequence"],
                     os.path.join(args.out_dir, rel),
                     os.path.join(args.compare_dir, rel) if args.compare_dir else None))

worst = 0.0
for i, (name, seq, out_path, cmp_path) in enumerate(jobs, 1):
    if args.overwrite or not os.path.exists(out_path):
        save(embed(seq), out_path)
    if cmp_path:
        d = compare(out_path, cmp_path, name)
        if d == d:
            worst = max(worst, d)
    if i % 200 == 0:
        print(f"{i}/{len(jobs)} done", flush=True)
print(f"Finished {len(jobs)} files. Worst max abs diff vs compare_dir: {worst:.3g}")
