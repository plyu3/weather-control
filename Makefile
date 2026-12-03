# Run from the top folder of the repository. "make all" makes every result and result figure.
# JOBS is how many runs go at the same time. It changes the speed, not the results. Example: make all JOBS=8
.PHONY: all data mpc rl timing summary figures test
.NOTPARALLEL:

PY ?= python
JOBS ?= 4

all: data mpc rl timing summary figures  ## everything below, in this order

data:  ## 1. runs without control and forecast uncertainty -> data/
	$(PY) experiments/make_data.py

mpc:  ## 2. MPC with horizon H and M forecasts -> results/runs/mpc_*.npz
	printf '%s\n' "10 10" "50 10" "100 10" "50 20" "50 50" | xargs -P $(JOBS) -L 1 \
		sh -c '$(PY) experiments/run_mpc.py --model l63 --H $$0 --M $$1'
	printf '%s\n' "10 50" "10 20" "15 10" "10 10" "5 10" | xargs -P $(JOBS) -L 1 \
		sh -c '$(PY) experiments/run_mpc.py --model hm --H $$0 --M $$1 --threads 2'

rl:  ## 3. RL: 20 training runs per model, and the policy after every update of one -> results/runs/rl_*.npz
	for model in l63 hm; do for seed in $$(seq 1 20); do echo "$$model $$seed"; done; done | \
		xargs -P $(JOBS) -L 1 sh -c '$(PY) experiments/run_rl.py --model $$0 --seed $$1'
	printf '%s\n' l63 hm | xargs -P 2 -L 1 \
		sh -c '$(PY) experiments/run_rl.py --model $$0 --every-update'

timing:  ## 4. computing times; do not use the computer while this runs -> results/runs/timing.json
	$(PY) experiments/time_controllers.py

summary:  ## 5. the numbers in the text -> results/summary.txt
	$(PY) experiments/summarize_results.py

figures:  ## 6. all result figures -> results/figures/
	$(PY) plotting/plot_figures.py

test:  ## fast tests (after "make data")
	$(PY) -m pytest -q
