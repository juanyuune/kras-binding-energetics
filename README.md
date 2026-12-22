# KRAS PLM-MCNN: paired wild-type–mutant embeddings for partner-resolved binding energetics

This repository holds the code and stored predictions for the manuscript:

> **Paired Wild-Type–Mutant Embeddings for Predicting KRAS Energetic Profiles Across Partners at Unseen Positions**
> Juan Peter Timothy Yuune, Van The Le, Yu-Yen Ou

## Overview

KRAS substitutions can change binding energetics differently across interaction partners. The study asks how well these partner-specific effects can be predicted from sequence at positions absent from training, and whether explicit wild-type-to-mutant representations help. PLM-MCNN is a paired protein language model–multi-window convolutional neural network. It predicts seven ΔΔG values (folding stability and binding to RAF1, PIK3CG, RALGDS, SOS1, K27 and K55) for the 3,553 KRAS variants of the Weng et al. dataset, from frozen ESM-2 embeddings and without structural input.

Main results reported in the manuscript (all on positions held out from training):

- On the nine positions of the curated test set (12, 13, 16, 54, 55, 59, 60, 61 and 110), the five-seed macro-averaged Pearson r is 0.574 (95% CI over seeds, 0.550–0.597).
- In the ablations that keep the mutation position (three seeds), the full input scored about 0.09 above the wild-type, mutant and mask channels, and 0.04 above the mutant embedding alone.
- K27 (binds GDP-bound KRAS) was predicted less accurately than K55 (binds GTP-bound KRAS): r = 0.310 versus 0.732 on the curated set. The cause was not identified, and the role of nucleotide state was not tested.

The held-out positions come from one protein and the two test sets contain only 9 and 10 positions, so all estimates are uncertain.

---

## Repository structure

```
kras-binding-energetics/
├── model/
│   ├── mcnn.py                      # PLM-MCNN model, training and evaluation
│   └── dataset.py                   # PyTorch dataset for the paired tensors
├── precompute/
│   ├── build_master_table.py        # Merge the MaveDB tables into one master table
│   ├── precompute_paired_tensor.py  # ESM-2 paired tensors, one file per variant
│   ├── generate_esm2_embeddings.py  # Writes the per-variant ESM-2 embeddings (.esm2 files)
│   └── check_wt_embedding.py        # Recomputes the WT embedding and compares it with WT_KRAS.esm2
├── baselines/
│   ├── baselines.py                 # Physicochemical MLP and PLM ridge regression
│   └── esm1v_baseline.py            # ESM-1v zero-shot masked-marginal scoring
├── analysis/
│   ├── predict_all_testbio.py       # Predictions for the curated test set from checkpoints
│   ├── predict_famous.py            # Eight canonical oncogenic mutations from a checkpoint
│   └── calculate_vulnerability.py   # Position-level impact ranking
├── predictions/                     # Stored per-variant predictions (see predictions/README.md)
├── figures/                         # Figure scripts and the rendered figures
├── data/
│   └── README.md                    # How to obtain the dataset
├── requirements.txt
└── README.md
```

---

## Data

The experimental dataset is from:

> Weng C, Faure AJ, Escobedo A, et al. The energetic and allosteric landscape for KRAS inhibition. *Nature*. 2024;626:643–652.

MaveDB accession `urn:mavedb:00000115`, [MaveDB](https://www.mavedb.org/scoresets/urn:mavedb:00000115/). The master table is built from a workbook of the Weng et al. data (`Weng_KRAS_Six_Partner_Mutant_Sequence_Dataset.xlsx`, the file name used in the script) and from a FASTA file, `kras_all.fasta`, whose headers carry the partition of each variant:

```bash
python precompute/build_master_table.py \
  --xlsx   Weng_KRAS_Six_Partner_Mutant_Sequence_Dataset.xlsx \
  --fasta  fasta/kras_all.fasta \
  --outdir data/
```

Neither the workbook nor the FASTA file is stored in this repository. The script reads only the variant name and the `partition=` field of each FASTA header, so the partition of every variant is provided in `data/variant_partitions.csv` (3,553 rows: `variant`, `position`, `partition`). In that table the partitions are `fold_0` to `fold_4`, `test_random` and `test_curated`; each position belongs to exactly one partition. To rebuild the master table, write a FASTA whose headers have the form `>p.Thr2Ala|...|partition=fold_3` from that table, or add the partition column to the output of `build_master_table.py` directly. The `partition` column of the master table takes the values `fold_0` to `fold_4`, `test_random` and `test_curated`; the code and result files name the last one `test_bio`. The curated set holds positions 12, 13, 16, 54, 55, 59, 60, 61 and 110, and the random test set holds positions 10, 23, 26, 40, 42, 79, 90, 149, 157 and 177.

---

## Installation

```bash
git clone https://github.com/juanyuune/kras-binding-energetics.git
cd kras-binding-energetics
pip install -r requirements.txt
```

ESM-2 and ESM-1v weights are downloaded on first use (about 3 GB for ESM-2 650M). The code was run on Python 3.11 with CUDA 13.0. A CUDA GPU is recommended.

---

## Reproducing the results

### Step 0: generate the ESM-2 embeddings

```bash
python precompute/generate_esm2_embeddings.py \
  --master_csv data/kras_master_table.csv \
  --out_dir    emb/
```

### Step 1: precompute the paired tensors

```bash
python precompute/precompute_paired_tensor.py \
  --emb_base   emb/ \
  --master_csv data/kras_master_table.csv \
  --out_dir    tensors/
```

The script reads per-variant ESM-2 650M embeddings (layer 33) from `emb/` and writes one float32 `.npy` file of shape (5, 188, 1280) for each of the 3,553 variants (about 17.1 × 10⁹ bytes, or 15.9 GiB, in total). The `.esm2` files are pickled float32 arrays of shape (188, 1280). The original script that generated them was lost. `precompute/generate_esm2_embeddings.py` is a re-implementation (ESM-2 650M, layer 33, start and end tokens removed, one sequence per pass); for the wild-type file and 12 variant files (three from each of the `train`, `val`, `test_random` and `test_bio` folders) it reproduced the stored files with a maximum absolute difference of 0 and identical file sizes. The other variant files were not regenerated and compared. For the wild-type file, `precompute/check_wt_embedding.py` recomputes the embedding with ESM-2 650M (layer 33, start and end tokens removed) and compares it with `WT_KRAS.esm2`; in our files the maximum absolute difference was 1.0 × 10⁻⁵ and the lowest per-residue cosine similarity was 0.9999998. A sample of 20 variant files (five from each of the `train`, `val`, `test_random` and `test_bio` folders) was checked in the same way on a GPU and matched the recomputed representation (maximum absolute difference 0.0, lowest per-residue cosine similarity 0.9999999). The remaining variant files were not checked.

### Step 2: train the primary model (five seeds)

```bash
for SEED in 1 2 3 4 5; do
  python model/mcnn.py \
    --tensor_dir tensors/ \
    --master_csv data/kras_master_table.csv \
    --output     results/ \
    --proj_dim 256 --filters 256 \
    --kernels 1 4 8 16 \
    --channels 0 1 2 3 4 \
    --pooling hybrid --local_win 5 \
    --dropout 0.30 --lr 1e-4 \
    --weight_decay 1e-4 \
    --batch 32 --epochs 150 \
    --patience 15 \
    --seed $SEED \
    --save_model
done
```

All runs reported in the manuscript used these settings. They were not tuned.

### Step 3: baselines

```bash
python baselines/baselines.py \
  --tensor_dir tensors/ \
  --master_csv data/kras_master_table.csv \
  --output     results/

python baselines/esm1v_baseline.py \
  --master_csv data/kras_master_table.csv \
  --output     results/
```

### Step 4: canonical oncogenic mutations from a checkpoint

```bash
python analysis/predict_famous.py \
  --tensor_dir tensors/ \
  --master_csv data/kras_master_table.csv \
  --model_pt   results/MCNN_seed1.pt \
  --output     results/
```

### Step 5: predictions for the curated test set from checkpoints

```bash
python analysis/predict_all_testbio.py \
  --tensor_dir tensors/ \
  --master_csv data/kras_master_table.csv \
  --model_pts  results/MCNN_seed1.pt \
               results/MCNN_seed2.pt \
               results/MCNN_seed3.pt \
  --output     results/
```

### Which model produced which result

The five-seed primary model (seeds 1 to 5) gives Tables 4 to 8 of the manuscript. Sections 4.3 (bootstrap and global-effect predictor), 4.5 and 4.6 use a separate three-seed run of the full model in which the mutation position is supplied to the pooling layer in every configuration (the position-fixed run). Model checkpoints of that run were not retained, so its per-variant predictions are provided in `predictions/`, and the correlations of those sections can be recomputed from them. Checkpoints `MCNN_seed1.pt` to `MCNN_seed3.pt` produced by Step 2 belong to the primary model and give slightly different values from those of the position-fixed run (for example K27 r = 0.337 and K55 r = 0.727 for their three-seed ensemble on the curated set, against 0.353 and 0.745).

---

## Ablation study

The original ablations were run with the commands below. In A1 to A4 the removal of channel 4 also removed the mutation position from the pooling layer, so these runs confound input content with position information. The manuscript therefore repeats the key comparisons with the position supplied (Section 4.4).

```bash
# A1: mutant only
python model/mcnn.py [base args] --channels 1
# A2: wild-type + mutant, no displacement channels
python model/mcnn.py [base args] --channels 0 1
# A3: displacement channels only
python model/mcnn.py [base args] --channels 2 3
# A4: no mask channel
python model/mcnn.py [base args] --channels 0 1 2 3
# A5: global pooling only
python model/mcnn.py [base args] --pooling global
# A6: local pooling only
python model/mcnn.py [base args] --pooling local
# A7: single kernel, k = 8
python model/mcnn.py [base args] --kernels 8
# A8: single-task models (one per target)
for TARGET in 0 1 2 3 4 5 6; do
  python model/mcnn.py [base args] --single_task $TARGET
done
```

---

## Model architecture

The model takes a five-channel paired tensor

```
Z = [H_WT, H_Mut, H_Mut−H_WT, |H_Mut−H_WT|, M]      shape (5, 188, 1280)
```

and has five stages:

1. Shared projection: Linear(1280→256, no bias) applied to every channel and position.
2. Multi-window convolution: Conv1d branches with kernels {1, 4, 8, 16}, 256 filters each, GELU, same padding.
3. Hybrid pooling: global maximum, global mean and a mean over the window of ±5 residues around the substituted position, per branch (3,072 dimensions in total).
4. Shared trunk: Linear(3072→512), GELU, LayerNorm, Dropout(0.30), Linear(512→256), GELU, Dropout(0.30).
5. Seven independent heads: Linear(256→1) for each target.

The model has 11,538,951 trainable parameters. ESM-2 650M is frozen and not included in this count.

---

## Results summary

Five-seed means on the curated test set (`test_bio`), as in Tables 4 and 5 of the manuscript.

| Model | Macro Pearson r |
|-------|-----------------|
| Physicochemical MLP | −0.041 |
| ESM-1v zero-shot (sign-corrected) | 0.196 |
| PLM ridge regression | 0.359 |
| PLM-MCNN | 0.574 |

PLM-MCNN per target (Table 8):

| Target | Pearson r | Description |
|--------|-----------|-------------|
| ΔΔG_fold | 0.694 | Folding stability |
| ΔΔG_RAF1 | 0.551 | Partner |
| ΔΔG_PIK3CG | 0.613 | Partner |
| ΔΔG_RALGDS | 0.640 | Partner |
| ΔΔG_SOS1 | 0.478 | Partner |
| ΔΔG_K27 | 0.310 | Binder of GDP-bound KRAS |
| ΔΔG_K55 | 0.732 | Binder of GTP-bound KRAS |

The curated set is enriched by design for positions with large measured effects and does not estimate performance at a typical position.

---

## Citation

The manuscript is in preparation. If you use this code or data, please cite the manuscript when it is available and the experimental dataset:

```bibtex
@article{weng2024kras,
  title   = {The energetic and allosteric landscape for KRAS inhibition},
  author  = {Weng, Chenchun and Faure, Alejandro J and Escobedo, Albert and others},
  journal = {Nature},
  volume  = {626},
  pages   = {643--652},
  year    = {2024}
}
```

---

## License

MIT License. See `LICENSE`.
