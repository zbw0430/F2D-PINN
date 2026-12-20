# F²D-PINN for seismic traveltime tomography

This Python project estimates a two-dimensional velocity field from first-arrival traveltimes. It trains a factor network for each of five sources, then fits a shared velocity field and source-specific factors to synthetic receiver times. The loss combines a factorized eikonal residual, data misfit, reciprocity and velocity regularization.

## Install

Use Python 3.10 in a clean environment. Download the files from [GitHub](https://github.com/zbw0430/F2D-PINN) or clone without an account.

```sh
git clone https://github.com/zbw0430/F2D-PINN.git
cd F2D-PINN
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows use `.venv\Scripts\activate` to activate the environment. If scikit-fmm builds from source, install a C++ compiler and the Python development headers, or use the conda-forge scikit-fmm package in a conda environment. PyTorch runs on CPU or CUDA. The study used PyTorch 2.0.1, CUDA 11.8 and one 24 GB RTX 3090. A GPU is recommended for full training. CPU tests require no GPU.

## Quick test

Run from the repository root after installation.

```sh
python quick_test.py
```

The test generates a 70 × 70 velocity field locally. It runs the actual PyTorch training loops for two forward updates per source and three inversion updates per geometry, with smaller batches. It compares five forward fields with fast marching and exercises the surface-only, two-, four- and eight-well cases. It checks finite losses and metrics, array shapes, channel counts and the depth-weighted mean error. The final line should read:

```text
PASS: all five CPU checks completed.
```

No dataset, login, network connection or trained weights are needed after installation. The test checks functionality. Its short-run errors have no scientific interpretation.

## Run the study workflows

Download **Style-A**, file `model10.npy`, from [OpenFWI](https://openfwi-lanl.github.io/docs/data.html). A [single-file mirror](https://huggingface.co/datasets/ashynf/OpenFWI/resolve/main/Style_A/model/model10.npy) is available for convenience. Place the file in this directory or pass its path with `--model`. The loader verifies SHA-256 before reading the array. A missing or different file stops a full run.

```sh
python forward.py --model model10.npy
python sur+8well.py --wells 0 --model model10.npy
python sur+8well.py --wells 2 --model model10.npy
python sur+4well.py --model model10.npy
python sur+8well.py --wells 8 --model model10.npy
```

Each script trains independently. The inversion scripts generate their own receiver times internally. Use an empty working directory for new runs if you need to keep previous outputs. Use `--quick --model model10.npy` on any one of the scripts to check the actual input on CPU without full training.

| Entry point | Purpose | Full-run outputs |
| --- | --- | --- |
| `forward.py` | PINN versus scikit-fmm, five sources | `forward.npz`, `fig5_forward_modeling.png` and PDF |
| `sur+8well.py` | Surface only, two wells or eight wells (default) | `inversion_Nw.npz` and `inversion_Nw.png` |
| `sur+4well.py` | Four-well experiment with a separate training schedule | `inversion_4w.npz` and `sur_4well_improved.png` |
| `experiment.py` | Shared input validation, CPU test settings and metric checks | Imported by the three entry points |

See [Experiment notes](EXPERIMENTS.md) for the input identifier, units, training differences, output arrays and reproduction limits.

## License and data

The project code is available under the [MIT License](LICENSE). OpenFWI data are distributed separately under their own terms. Please cite [Deng et al. (2022)](https://proceedings.neurips.cc/paper_files/paper/2022/hash/27d3ef263c7cb8d542c4f9815a49b69b-Abstract.html) when using the dataset.
