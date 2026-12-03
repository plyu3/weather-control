"""Keep Lorenz-63 and Holton-Mass in a target regime with small perturbations, by MPC or RL.

settings   the settings both methods share: time step, periods, thresholds, perturbation size
models     the model equations in Python (Holton-Mass parameters for the C code, and the tests)
build      compiles the C code (csrc/rc_core.c) on first use
core       Model: the C code's model steps, gradients and RL episodes, called from Python
testbed    Testbed: a model with its data, and the test run that MPC and RL share
mpc        MPC: plans again at every time step
rl         RL: the policy, the critic and the training
"""

__version__ = "0.1.1"
