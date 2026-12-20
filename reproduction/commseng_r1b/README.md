# Communications Engineering • Revision R1b

This CPU workflow checks the jaxon cuff-selectivity analyses and regenerates selected figures from processed data. It runs separately from the simulator environment. Tested with Python 3.11. Use a fresh output directory outside the input tree.

1. Extract the companion revision data ZIP. It contains an r1b directory with manifest.csv.
2. For the full plotting workflow, extract [the original data release](https://doi.org/10.5281/zenodo.21708098) to a separate directory containing outputs/ and duke_Ves/. The corrected cohort is outputs/duke_sweeps/ in this archive. Some historical run records call it duke_sweeps_fixed.
3. From this directory, run the following commands. Substitute the actual data paths.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py /path/to/r1b results --base /path/to/original
```

Omit --base for the revision-only checks. The output is a copy of the input with regenerated products. Files in reference/ are comparison targets. They are never used as numerical inputs.

| Result | Method |
|---|---|
| Figure 1 | Recompose supplied panels in figures/main_R1/overview.pdf. The original bitmap supplies only the static workflow, anatomy and circuit illustrations. |
| Figures 2 and S71 | Plot the archived validation JSON and throughput results. Check for 943 matched threshold cases. |
| Figure 3 | Use original data for the example maps, recruitment and current. Check 444 original sparse designs against the revision records. Use the multiseed, convergence and diameter tables for the remaining panels. |
| Figure S4 and Table S11 | Generate figures/supp/density_pooled.pdf, analysis/pooled_R1b.csv and pooled_rows.tex. Check pooled values against the target-level export and the TeX rows against the archived table. |
| Follow-up checks | Print the species comparison, subject-level sensitivity, Friedman test, anatomy association, reference-size and diameter sensitivity, target-weighted decomposition and paired waveform count. |

The five draws are averaged within each nerve after averaging valid targets. Centroid runs are deterministic. Absolute error is the magnitude of the signed per-nerve error after averaging. The sampling analysis excludes five degenerate targets. The whole-target fraction uses sums over valid targets, weighting nerve means by target count. The 10,000-fiber check covers six targets shared across four strategies.

This workflow does not launch cluster jobs, reconstruct missing solver inputs or regenerate every supplementary figure. See the data README for limitations. Font availability and plotting libraries can change layout slightly.

## Recovered cluster analyses

The complete CPU command above also runs check_cluster.py. It recomputes headline timing medians from non-warm-up repeats, checks the field threshold comparisons, reads the 48 optimized waveforms, validates trial counts and calculates selectivity directly from the saved amplitude tests. No cluster credentials or checkpoints are needed for these steps.

The rev1 subdirectory preserves research scripts for provenance and further development. It is not invoked by run.py. These scripts were written for the historical [jaxfibers checkout](https://github.com/CellularSyntax/jaxon/commit/49d1c9cd2280f5f84566f243640b314da87b96b7) with outputs/duke_sweeps_fixed. That directory corresponds to outputs/duke_sweeps in the original processed-data archive. The published package uses the name jaxon. For the historical layout, place rev1 below the old checkout and set JAXON_CLUSTER_ROOT to its absolute checkout path. The path variable replaces the original home directory. Node labels are pseudonyms. Relative paths in some scripts still assume the original working directory and some scripts rely on separately prepared queues, launch parameters and postprocessing helpers. Review them before use in a fresh, isolated working copy. Do not resume untrusted checkpoint files.

| Location under rev1 | Purpose |
|---|---|
| code/convergence and code/multiseed | Original sampling and reference-size drivers and merge code |
| code/gpu_benchmark and coreneuron_field | Intracellular and field benchmark methods and custom activating-function mechanism |
| n10k | Field interpolation, simulation and analysis |
| double_cable | Single-cable comparison, calibration, rescoring and reoptimization |
| fascicle_spread and scale_check | Threshold decomposition, reference plots and amplitude selection |
| grad_diagnosis, waveform_demo and waveform_rerun | Gradient diagnostics, original optimization and final paired optimization |

See [environment and licensing](environment/README.md) for verified package versions, settings, CPU and GPU build details, hashes and the local PyFibers preparation procedure. No modified PyFibers source is redistributed. The CPU workflow checks the validation files and diameter data against the archived results. Historical GPU reruns still require the appropriate hardware, build tools and site-specific launch configuration.
