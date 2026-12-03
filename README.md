# Keeping chaotic models in a target regime with MPC and RL

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24766232.svg)](https://doi.org/10.5281/zenodo.24766232)

<!-- Code for the paper *Reinforcement Learning Can Prevent Regime Transitions in Idealized Atmospheric Models Without Forecasts During Control* by Pumeng Lyu, Nicholas Chin, James Franke, and Dorian Abbot (submitted). -->

Small perturbations can keep a chaotic model in the regime we want. We compare two ways to choose them. Both plan with
the same imperfect model of the system:

- **MPC** (model predictive control) plans again at every time step. It runs several forecasts from the current state.
  If any of them leaves the target regime, it improves a plan of perturbations with the published MPC solver GRAMPC
  ([Englert et al., 2019](https://doi.org/10.1007/s11081-018-9417-2)) and applies only the first one.
- **RL** (reinforcement learning) plans before control. It trains a policy on short model runs. During control, the
  policy chooses every perturbation without any forecasts.

| | Lorenz-63 | Holton–Mass |
|---|---|---|
| Target regime | positive lobe, X > 0 | strong vortex, U30 > 21.4 m/s |
| Time step (one decision) | 0.01 time units = 1 model step | 1 day = 100 model steps |
| Training period | 0–50 time units | days 0–5,000 |
| Test period | 50–150 time units | days 5,000–15,000 |

## Install

You need conda (for example [Miniforge](https://conda-forge.org/download/)), `make` and a C compiler (macOS: run
`xcode-select --install`; Ubuntu or Debian: run `sudo apt install build-essential`).

```bash
git clone https://github.com/plyu3/weather-control.git
cd weather-control
conda env create -f environment.yml
conda activate weather-control
```

This installs the code and the package versions of the paper, with OpenBLAS for the matrix calculations. Other versions
or matrix libraries can change the numbers. Run `conda activate weather-control` again in every new terminal.

The C code is compiled the first time you use it.

## Try it

Control Lorenz-63 with MPC and RL. Each command takes a few seconds:

```bash
python experiments/make_data.py
python experiments/run_mpc.py --model l63
python experiments/run_rl.py --model l63
python plotting/plot_figures.py control_l63
```

Open `results/figures/control_l63.pdf`. Both methods keep X above 0 for the whole test.

Holton–Mass works in the same way. MPC takes about 25 minutes and RL about 2:

```bash
python experiments/run_mpc.py --model hm
python experiments/run_rl.py --model hm
python plotting/plot_figures.py control_hm
```

## From Scratch

Make the data, all the runs and all the result figures of the paper. This takes about 3 hours:

```bash
make all
```

`JOBS` is how many runs go at the same time (default 4). It changes the speed, not the results. You can also run one step at a time, in this order:

| Command | What it makes | Time |
|---|---|---|
| `make data` | the runs without control and the forecast uncertainty | about 3 seconds |
| `make mpc` | all the MPC runs, with different forecast horizons and numbers of forecasts (`JOBS=8` can make it faster) | about 1.5 hours (`JOBS=6`) |
| `make rl` | all the RL training and test runs, 20 per model (`JOBS=8` can make it faster) | about 11 minutes (`JOBS=6`) |
| `make timing` | the computing times (do not use the computer while this runs) | about 45 minutes |
| `make summary` | the numbers in the text, in `results/summary.txt` | a few seconds |
| `make figures` | the result figures, in `results/figures/` | about 5 seconds |

The runs and computing times are saved in `results/runs/`. `results/summary.txt` holds the numbers of the paper, so after
a rerun `git diff results/summary.txt` shows which of yours differ.

## Citation and license

<!-- Add once the paper is out:
If you use this code, please cite the paper:

```bibtex
@unpublished{lyu2026,
  title  = {Reinforcement Learning Can Prevent Regime Transitions in Idealized Atmospheric Models Without Forecasts During Control},
  author = {Lyu, Pumeng and Chin, Nicholas and Franke, James and Abbot, Dorian},
  year   = {2026},
  note   = {Submitted}
}
```
-->

If you use this code, please cite it with its Zenodo DOI, https://doi.org/10.5281/zenodo.24766232.
This DOI always points to the latest archived version. Each release also has its own DOI, listed on
the Zenodo page, which you can cite to name the exact version you used. GitHub's "Cite this
repository" button (made from `CITATION.cff`) gives the same citation in APA and BibTeX.

The code is available under the MIT license (`LICENSE`). `weather_control/csrc/grampc/` holds the unmodified source of
GRAMPC v2.3, under its own BSD 3-Clause license (`weather_control/csrc/grampc/LICENSE.txt`). If you use the MPC part,
please also cite Englert, T., Völz, A., Mesmer, F., Rhein, S., & Graichen, K. (2019). A software framework for embedded
nonlinear model predictive control using a gradient-based augmented Lagrangian approach (GRAMPC). *Optimization and
Engineering*, 20, 769–809. https://doi.org/10.1007/s11081-018-9417-2