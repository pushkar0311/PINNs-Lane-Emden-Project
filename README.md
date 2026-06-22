# Physics-Informed Neural Networks for the Lane-Emden Equation

A PyTorch/TensorFlow-based solver for the Lane-Emden equation using Physics-Informed Neural Networks (PINNs), validated against analytical solutions and a classical Runge-Kutta (RK45) integrator across multiple polytropic indices.

## Overview

The Lane-Emden equation is a second-order nonlinear ODE that models the structure of self-gravitating, spherically symmetric polytropic stars:

```
y''(x) + (2/x) y'(x) + y(x)^m = 0,   y(0) = 1,   y'(0) = 0
```

This project trains a fully connected neural network to approximate `y(x)` directly, with the boundary conditions enforced **exactly** by construction rather than through a soft penalty term. The network is trained purely by minimizing the PDE residual at a set of collocation points — no labeled training data is required.

## Method

- **Trial solution**: `y(x) = 1 + x² · N(x)`, where `N(x)` is the neural network output. This form automatically satisfies `y(0) = 1` and `y'(0) = 0` for any choice of network weights, removing the need to separately penalize boundary conditions.
- **Residual loss**: computed via automatic differentiation of the trial solution with respect to `x` (first and second derivatives), evaluated against the governing ODE.
- **Adaptive collocation sampling**: points are sampled non-uniformly, concentrated near `x = 0` where the solution exhibits sharper curvature. For `m = 1`, an additional adaptive mesh refines a secondary region of the domain.
- **Two-phase optimization**: training proceeds in two stages with Adam at decreasing learning rates (`1e-3` then `1e-4`) over 8,000+ total epochs, to combine fast initial convergence with fine-grained refinement.
- **Network architecture**: configurable fully connected network (default `[1, 64, 64, 64, 1]`) with `tanh` activations and Glorot-normal initialization.

## Validation

The PINN solutions are compared against:
1. **Exact closed-form solutions** for the analytically solvable cases `m = 0, 1, 5`.
2. **A classical numerical solver** (`scipy.integrate.solve_ivp`, RK45, `rtol=1e-10`) for all other values of `m`, used as a high-accuracy reference where no closed form exists.
3. **Reported errors from prior ANN-based solvers in the literature**, to benchmark accuracy against existing approaches.

Across `m = 0, 1, 2, 3, 4, 5`, the trained PINNs achieve relative L2 errors on the order of `10⁻⁴` to `10⁻³`, matching or exceeding comparable results reported for ANN-based solvers on the same equation.

## What's included

- **Convergence study**: systematic analysis of solution error as a function of:
  - number of collocation points,
  - network depth/width,
  - learning rate.
- **Comprehensive error metrics**: MSE, L1/L2/L∞ norms, relative L2 error, and MAE, computed and tabulated for every value of `m`.
- **Visualizations**: solution curves vs. reference, training loss curves, convergence plots, and error comparison charts.

## Repository contents

- `PINNs_Lane_Emden.ipynb` — full implementation: model definition, training loop, validation, convergence study, and plotting.

## Requirements

- `tensorflow`
- `numpy`, `scipy`, `pandas`, `matplotlib`, `tabulate`

## Usage

Open and run `PINNs_Lane_Emden.ipynb`. All results (plots, metrics CSV, and a pickled results dictionary) are saved to a `results/` directory created automatically on first run.
