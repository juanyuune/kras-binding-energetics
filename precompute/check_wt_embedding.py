"""
check_wt_embedding.py
Recomputes the wild-type KRAS embedding with ESM-2 650M (layer 33, start and end
tokens removed) and compares it with a stored WT_KRAS.esm2 file.

Run:
  python precompute/check_wt_embedding.py \
    --master_csv data/kras_master_table.csv \
    --wt_esm2    emb/WT_KRAS.esm2
"""
import argparse
import pickle
import numpy as np
import pandas as pd
import torch
import esm

parser = argparse.ArgumentParser()
parser.add_argument("--master_csv", required=True)
parser.add_argument("--wt_esm2", required=True)
args = parser.parse_args()

m = pd.read_csv(args.master_csv)
r = m.iloc[0]
seq = list(r["mutant_sequence"])
p = int(r["position"])
seq[p - 1] = r["wt_aa"]
wt = "".join(seq)
print("WT length", len(wt))

d = pickle.load(open(args.wt_esm2, "rb"))
d = next(iter(d.values())) if isinstance(d, dict) else d
d = np.array(d, dtype=np.float32).squeeze()
print("stored shape", d.shape)

model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
model.eval()
_, _, tokens = alphabet.get_batch_converter()([("wt", wt)])
with torch.no_grad():
    out = model(tokens, repr_layers=[33])["representations"][33][0, 1:len(wt) + 1].numpy()
print("recomputed shape", out.shape)
if out.shape == d.shape:
    print("max abs diff", float(np.abs(out - d).max()))
    cos = (out * d).sum(1) / np.linalg.norm(out, axis=1) / np.linalg.norm(d, axis=1)
    print("min row cosine", float(cos.min()))
