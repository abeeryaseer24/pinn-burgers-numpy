# pinn-burgers-numpy

A small automatic differentiation engine written on top of NumPy, and a physics-informed neural network built with it to solve Burgers' equation. No PyTorch or JAX is used anywhere.

Burgers' equation is a 1D model of fluid flow with a nonlinear convection term and viscosity:

u_t + u u_x = ν u_xx, with x in [-1, 1], t in [0, 1], u(x, 0) = -sin(πx), u(±1, t) = 0, ν = 0.01/π

With this small viscosity the smooth initial wave steepens into a near-discontinuous shock at x = 0 around t = 0.4, which is what makes the problem hard for a neural network.

![Exact solution, network prediction and absolute error](results/fields.png)

![Profiles at four times](results/snapshots.png)

## Result

| Quantity | Value |
|---|---|
| Relative L2 error on a 201 x 101 grid | 2.68% |
| Largest absolute error | 0.258 |
| Largest error at t = 0 | 0.075 |
| Parameters | 1,341 (4 hidden layers of 20 tanh units) |
| Training | 30,000 Adam steps, 784 s on a CPU, one seed |

The network follows the solution closely everywhere except at the shock. The error map shows that almost all of the error sits on the line x = 0 and on the steep early-time flank leading into it. Away from the shock (x > 0.3) the absolute error stays below 0.02 at the four times shown above. This is a single run with a single seed, so the 2.68% figure says nothing about run-to-run spread.

The reference solution comes from the Cole-Hopf transform, evaluated with 200-point Gauss-Hermite quadrature (`pinn/reference.py`). The tests check that it reproduces the initial condition, stays zero on the boundaries and satisfies the PDE under finite differences.

## Reproducing the original paper's setup

The Burgers problem above is the one from Raissi, Perdikaris and Karniadakis (2019), arXiv:1711.10561, so I also ran the setup they describe: 100 initial and boundary points, 10,000 Latin hypercube collocation points, 8 hidden layers of 20 tanh units (3,021 parameters) and full-batch training. They report a relative L2 error of 6.7e-4 using L-BFGS.

![Network trained with the paper's setup](results_paper/fields.png)

| | Paper | This repo |
|---|---|---|
| Relative L2 error | 6.7e-4 | 1.98e-2 |
| Largest absolute error | not reported | 0.224 |
| Optimizer | L-BFGS | 2,000 Adam steps, then 6,000 L-BFGS iterations with a strong Wolfe line search |

**This did not reproduce the paper's accuracy.** The error is about 30 times larger. The loss reached 4.7e-6 and the error was still falling slowly at the end (2.4% at iteration 4,000, 2.0% at 6,000), so the run had not converged.

I first ran L-BFGS with a plain backtracking line search that only checks for sufficient decrease. That run needed restarts from saved weights (the machine running it restarted twice) and reached 1.82% after 7,000 iterations in three segments. I then wrote a strong Wolfe line search, which enforces the curvature condition as well, and reran everything from scratch in one piece. It gave 1.98% after 6,000 iterations, within the noise of the earlier run. So the line search was not what held the result back.

I have not tested the remaining explanations. The paper does not state its iteration count or stopping rule in the text I read, so it may simply have run far longer. My Adam warm-up leaves the network at about 25% error before L-BFGS starts, and the paper used L-BFGS alone, so the warm-up may steer it toward a worse basin. And one seed cannot separate a method gap from sampling luck. The smaller network in the first section reached 2.68% with a different recipe, so the larger network was not clearly better here.

Run it with `python -m pinn.paper --adam 2000 --lbfgs 6000 --out results_paper` (about 45 minutes on a CPU).

## How it works

`src/nanograd/tensor.py` is a reverse-mode autodiff engine. Every backward rule is written with the same Tensor operations as the forward pass, so a gradient is itself a node in the graph and can be differentiated again. The PDE residual contains u_xx, so training needs the derivative of a second derivative with respect to the weights, and this property is what makes that possible.

`src/nanograd/nn.py` has the network and the Adam optimizer. The first layer keeps x and t as separate inputs, which lets `grad` differentiate the output with respect to each one without slicing.

`pinn/model.py` builds the loss from three terms: the mean squared PDE residual at 2,000 random points in the domain, the mean squared mismatch with the initial condition at 200 points, and the mean squared boundary value at 200 points. The points are redrawn at every step.

`pinn/train.py` trains with Adam, decaying the learning rate exponentially from 2e-3 to 5e-5.

## What is tested

41 tests run in about a second.

- Every primitive operation is compared with central finite differences, including broadcasting and axis sums.
- Second derivatives of x³ and tanh match their closed forms, and the derivative of a gradient with respect to the weights matches finite differences.
- The network derivatives u_x, u_t and u_xx from autodiff match finite differences of the network output.
- The gradient of the full PINN loss with respect to the weights matches finite differences.
- L-BFGS reaches the minimum of a quadratic and of Rosenbrock's function, and never increases the loss on a network fit. The line search is checked directly: its steps satisfy both strong Wolfe conditions on a nonconvex function from three different starting steps.
- The collocation loss computed in chunks equals the single-pass loss and gradient.
- The saved weights in `results/` and `results_paper/` reproduce the recorded errors.

## Run it

```
pip install -r requirements.txt
python -m pytest
python -m pinn.train --steps 30000 --out results    # about 13 minutes
python -m pinn.plots results
```

## Limits

- The first network (2.68%) uses Adam only. L-BFGS is implemented and used for the paper-setup run, but that run has not reached the paper's accuracy.
- Training on random collocation points gives no extra weight to the shock region, so the steep part of the solution is where the network is least accurate.
- The engine handles dense float64 arrays on one CPU thread. It is built for clarity and for checking gradients, and it is far slower than a framework.
