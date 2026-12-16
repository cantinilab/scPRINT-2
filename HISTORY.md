# scPRINT-2 release notes

## 1.1.0

- Support Python 3.10 through 3.15 and NumPy 2. Python 3.15 may need HDF5 development headers to build h5py.
- Use scDataLoader 2.2.0 and simpler-flash, GRnnData and BenGRN 1.4.0. Regenerate cached training splits. Recheck results involving SoftPick attention, directed network orientation and average precision.
- Use checkpoint gene offsets for aligned AnnData inference without a live registry. Fix gene-list inference, partial batches, zero-depth normalization, masking and prediction mode selection.
- Export the original expression means in scprint_mu without an added pseudocount. Imputation computes depth from the observed inputs only.
- Evaluate held-out batches with Lightning's test loop. The external benchmarks run separately via `run_benchmarks()` or periodically during training.
- Move the ESMC and gget dependencies to `scprint2[sequences]`. Install the older `scprint2[esm2]` in a separate environment.
