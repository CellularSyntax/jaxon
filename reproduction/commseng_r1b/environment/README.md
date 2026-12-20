# Software and benchmark provenance

## Validation and CPU comparison

The archived simulation image contains NEURON 9.0.1 and PyFibers 0.8.5. This was checked in the distribution METADATA files inside the SquashFS image. The benchmark CPU reference also records NEURON 9.0.1, revision b12a541+, in rev1/results/gpu_benchmark/validation_summary.json. The June validation checkout pinned both versions. All 12 validation JSON files from the cluster match the published base data by SHA-256. A separate per-run package inventory for the original validation jobs was unavailable.

The historical [simulation checkout](https://github.com/CellularSyntax/jaxon/commit/49d1c9cd2280f5f84566f243640b314da87b96b7) used the jaxfibers namespace. Its slurm/build_container.sh defaults to NVIDIA PyTorch 25.03-py3 and installs requirements_gpu.txt. The image contains Python 3.12 package paths, JAX and jaxlib 0.6.2, Jaxley 0.13.0 and CUDA 12 plugin 0.6.2. The CUDA runtime distribution is 12.9.79. This inventory does not establish a specific toolkit for every original job. NumPy metadata contains two versions. The installed version.py declares 2.3.5. See versions.json for selected packages and images.sha256 for exact references. The images are not distributed. Use the separate Python 3.11 analysis environment for the processed-data checks.

## GPU comparison

NEURON 9.0.1 was built from nrn-full-src-package-9.0.1.tar.gz in the NVIDIA HPC SDK 24.11 CUDA 12.6 Ubuntu 22.04 image, using Python 3.10.12, Ninja, nvc, nvc++ and nvcc. Flex development headers were required. The CMake cache confirms a Release build with CoreNEURON, GPU and Python enabled, MPI disabled, and GPU architectures 80 and 90. The benchmark used a 40 GB NVIDIA A100. These settings describe the GPU build and are distinct from the original PyFibers Python environment. The MRG incompatibility check used CPU in-memory mode.

## PyFibers dependency

Duke University offers non-commercial use under its stated GPLv2 terms and a separate custom licensing route for commercial use or use outside those restrictions. Read the LICENSE in the [0.8.5 source distribution](https://pypi.org/project/pyfibers/0.8.5/#files) before use. The [upstream license](https://github.com/wmglab-duke/pyfibers/blob/main/LICENSE) identifies Duke reference 7483. The jaxon MIT license does not apply to PyFibers or the resulting third-party files. No PyFibers mechanism sources, modified copies or compiled libraries are included in these ZIPs.

For local use under the applicable license, obtain pyfibers-0.8.5.tar.gz separately. From the parent of this directory run the following command using fresh paths outside the repository.

```bash
python prepare_mechanisms.py /path/to/pyfibers-0.8.5.tar.gz /path/to/private_mods
```

The helper checks the official sdist SHA-256, changes rate variables to RANGE, disables the RattayAberham TABLE, verifies the three benchmark hashes and retains the original license and a change record alongside the files. Use the generated mechanisms in a private build directory for the intracellular benchmark. For the field benchmark include rev1/coreneuron_field/code/afield.mod too. Do not commit generated files or redistribute them under the jaxon license.

## Simulation parameters

The two .env.example files contain selected scientific defaults, without account details, paths or scheduler state. They are not standalone launchers. The historical driver uses 0.010 mA for smart initialization and 0.030 mA for the general finite-difference setting. The revision dataset contains environment/run_settings.json with the 523 multiseed units, the 10k and leave-one-out cases, a separately labelled smoke case, 34 cable units, 58 amplitude units and 72 waveform units. For multiseed jobs the unit's K and list override baseline seed and density settings. Use waveform_rerun/code/config.json under rev1 for the final paired optimization. The single-diameter configuration is overridden for the diameter sensitivity run. Its seed and realized per-target scores are in analysis/diameter_cv015_targets.csv.
