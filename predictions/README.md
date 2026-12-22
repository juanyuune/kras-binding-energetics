# Per-variant predictions

These files hold the stored predictions behind the reported results. The checkpoints of the position-fixed three-seed run were not retained, so the correlations in manuscript Sections 4.3 to 4.6 can be recomputed from these files instead.

| File | Contents |
|------|----------|
| `results_groupB_predictions.csv` | Position-fixed runs: columns model, seed, split (val, test_random, test_bio), variant and pred_* for each target. The full model is `model == 'MCNN'`, seeds 1 to 3. Source of Sections 4.3 to 4.6. |
| `results_famous_mutations.csv` | Predicted and experimental ΔΔG, classes and clinical annotation for the canonical oncogenic mutations (Section 4.6), from the same run. |
| `predictions_per_variant.csv` | Original primary-model predictions for the validation, test_random and test_bio splits (seeds 1 to 3 and their mean), with experimental values and masks. |

`test_bio` is the file name for the test_curated set in the manuscript.
