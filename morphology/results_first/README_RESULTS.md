# Morphological time-series experiments

## Main tables

- `main_results.csv`: fixed-noise main experiment.
- `noise_grid_results.csv`: full noise-grid results, if grid was enabled.
- `noise_grid_summary.csv`: averaged metrics over the noise grid, if grid was enabled.

## Important plots

- `validation_curves_P0.png`: validation macro-F1 versus morphology parameter P0.
- `example_clean_noisy_waveform.png`: example of clean/noisy/waveform.
- `example_residual.png`: residual and morphological index.
- `*_morph_index_by_class.png`: applicability index by class.
- `noise_grid_pimp_*.png`: noise stability curves.
- `runtime_scaling.png`: projection runtime scaling.

## Mathematical interpretation

The projection P_V is non-expansive, so it does not amplify L2 perturbations.
Waveform-only may lose class-discriminative information because x -> P_V x is not injective.
Waveform+residual preserves the original signal because x = P_V x + (x - P_V x).