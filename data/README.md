# Data

The experimental dataset is from Weng et al., Nature 2024;626:643-652 (MaveDB accession urn:mavedb:00000115, https://www.mavedb.org/scoresets/urn:mavedb:00000115/).

The master table is built by precompute/build_master_table.py from the workbook of the Weng et al. data and from a FASTA file whose headers carry the partition of each variant:

  python precompute/build_master_table.py \
    --xlsx   Weng_KRAS_Six_Partner_Mutant_Sequence_Dataset.xlsx \
    --fasta  fasta/kras_all.fasta \
    --outdir data/

The workbook and the FASTA file are not stored in this repository. The partition column of the master table takes the values fold_0 to fold_4, test_random and test_bio (test_bio is the curated test set, called test_curated in the manuscript).

variant_partitions.csv lists the partition of each of the 3,553 variants (variant, position, partition). The build script reads only this information from the FASTA headers.
