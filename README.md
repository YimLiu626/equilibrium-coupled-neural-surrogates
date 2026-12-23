# Equilibrium-coupled neural surrogates

Code and research data for **Equilibrium-coupled neural surrogates for precipitation
and redissolution in reactive transport**.

Authors: Yiming Liu and Guangxin Wu. Correspondence: gxwu@shu.edu.cn.

The method predicts suspended-solid concentration and evaluates the signed reaction
source using a common phase-equilibrium representation. Two independent periodic-reactor
benchmarks and an Al-Si coating-bath application test the method. Cross-condition
prediction, snapshot interpolation and chronological forecasting are distinct tasks.

## Contents

- Code/Benchmark: finite-volume/ETD2 reference solver, matched training, ablations and scores.
- Code/BathStudy: spatial/temporal study source and matched comparison methods.
- Code/BathForecast: chronological model, particle forecasts, archived-window refitting.
- CFD: author-generated UDF source and nominal case definitions.
- Evidence: original score records and experiment definitions.
- data_manifest.json: versioned data assets, sizes and SHA256 checksums.

Large arrays and frozen weights are release assets, outside Git history.

## Versioned data release

https://github.com/YimLiu626/equilibrium-coupled-neural-surrogates/releases/tag/v1.0.0

Verify assets against data_manifest.json before extraction.
Files ending in .part01 and .part02 are binary pieces of one ZIP; concatenate them
in numeric order before extracting.
Alternatively, download_data.py verifies and extracts split archives without a
joined temporary copy. See REPRODUCING.md for commands and directory layouts.

## Independent benchmark

Extract JCP_Benchmark.zip and use its existing Code/ and Study/ layout:

    python -m pip install -r Code/requirements.txt
    python Code/evaluate_expanded.py
    python Code/verify_reference.py

Reference generation: reference_expanded.py. Training: models_expanded.py.
Supplied frozen weights are reused by default. Evaluation after time 2 uses
reference histories through time 8; chronological forecasts use a separate
truncated-input test.

## Bath application

- Predictor_700C.zip: independent NumPy/SciPy replay of the three 700 C conditions.
- Bath_Spatial_Study.zip: training source, fitted weights, splits, ablations,
  sparse-data tests and score records.
- AlSi_Complete.zip: chronological model, prepared native inputs, trained weights,
  particle inputs, verification receipts and runnable prediction scripts.
- Training_windows.zip: archived samples for chronological parameter fitting.

Follow each archive's README and executable folder layout for direct numerical replay.

## Licensing

Project code: MIT. Project-generated research data and trained weights: CC BY 4.0.
Third-party materials retain their original licenses.
