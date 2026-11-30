# Bayes-assisted Confidence Regions: Focal Point Estimator and Bounded-influence Priors

This repository contains the code to reproduce the figures and the experiments in the paper "Bayes-assisted Confidence Regions: Focal Point Estimator and Bounded-influence Priors".

## Requirements

The code is written in Python 3.12. The project dependencies are listed in the `pyproject.toml` file. We provide an additional `environment.yaml` file that can be used to create a Conda (or Mamba) environment with all the required dependencies to run the experiments.

From the repository root:

```sh
conda env create -f environment.yaml
conda activate fab-env
cd examples
jupyter lab
```

Run notebook cells in order using the `fab-env` environment, with `examples/` as the working directory. Plotting uses the local `matplotlibrc`, with LaTeX when available and Matplotlib's built-in text rendering otherwise.

## Experiments

We provide notebooks to replicate the figures in the paper. In particular, the `examples` directory contains:

- `gaussian.ipynb`: replicates the Gaussian likelihood examples (Figures 1-5 and S2-S3).
- `poisson.ipynb`: replicates the Poisson likelihood examples (Figures 6 and S4).
- `ols.ipynb`: replicates the linear regression simulation study (Figure 7).
- `ols_breast_cancer.ipynb`: replicates the linear regression real-world study (Figures 8 and S9); see the [data dictionary](DATA_DICTIONARY.md) for further details on the dataset used.
- `notations.ipynb`: replicates Figure S1.
- `binomial.ipynb`: replicates the binomial likelihood examples (Figures S5-S6).
- `multinomial.ipynb`: replicates the multinomial likelihood examples (Figure S7).
