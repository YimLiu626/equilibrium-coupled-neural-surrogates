# Reproducing the reported results

The release reuses the frozen numerical results. Downloading, evaluating a supplied
model and drawing a figure do not require a new CFD calculation or training run.

## Download and verify

Python 3.10 or later is required for the downloader. It uses only the standard library.
From the repository directory:

    python download_data.py --group benchmark --extract
    python download_data.py --group bath_spatial --extract

Run without a group argument to download all assets. Other groups are
bath_forecast, bath_spatial_full, cfd_inputs, cfd_exports and figures.
The archive and each split piece have SHA256 checksums in data_manifest.json.
Split pieces are read as one ZIP during extraction, without creating a second copy.
Verify an existing download without network access:

    python download_data.py --destination ResearchData --verify-only

## Independent precipitation and redissolution benchmark

JCP_Benchmark.zip supplies its own Code and Study directories. Work from that
archive's root and follow its README. Code/requirements.txt records dependencies;
evaluate_expanded.py reads the supplied reference data and frozen weights.
verify_reference.py is the archived reference-solver verification program.
Evidence/Benchmark retains the protocol, case scores and frozen hashes used in
the manuscript. No target concentration labels are used to construct the
equilibrium-based mass target.

## Coating-bath interpolation

Predictor_700C.zip contains the independent NumPy/SciPy predictor and the six
prepared reference conditions for the three withheld 700 C conditions.
Bath_Spatial_Study.zip is the compact fitted-study archive.
The Bath_Spatial_* archives additionally supply all native reference fields,
held-out labels, frozen parameters, moment ablations and operator caches.
These archives share the BathStudy directory. Copy Code/BathStudy from this
repository to BathStudy/src when using that full layout. Retain the input and
evaluation_only directories separately, as supplied. Held-out arrays are used
for scoring after inference.

## Chronological forecast and particle motion

AlSi_Complete.zip and Training_windows.zip retain their original runnable directory
layouts, readme files, prepared inputs, fitted parameters and numerical receipts.
Follow the included run scripts from the extracted archive root. CFD_Exports
contains the original field/particle exports for the temperature-composition and
speed-time studies. CFD_Initial_Models.zip contains initial cases and author-written
source hooks. Running the original CFD cases requires the solver used in the paper;
no commercial solver binary is redistributed.

## Figures and thermodynamic data

Figure_Reproduction_Data.zip supplies plotting arrays, geometry views, the original
art scripts and the current contour-layout scripts. The scripts retain the
project's original directory conventions; adjust the input/output root variables
to the extracted Artwork directories. The chronological section arrays are in
Artwork/Chronological. Figure smoothing is a display operation; scores use native
three-dimensional arrays.

The external MatCalc MC_AL v2.032 source is linked in THIRD_PARTY_NOTICES.md.
Its original ODbL and Database Contents License apply. This release does not
relicense that database. Project-generated equilibrium tables and numerical
outputs use the data license specified in DATA_LICENSE.md.
