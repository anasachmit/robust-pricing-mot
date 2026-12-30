# Robust Pricing via Martingale Optimal Transport

Model-independent (robust) bounds for exotic option prices, computed with a
neural-network solver for the **semi-dual formulation of Martingale Optimal
Transport (MOT)**.

Given only the marginal distributions $\mu_1, \mu_2$ of an underlying at two
dates $t_1 < t_2$ (implied by vanilla option prices), MOT gives the widest
price range for a path-dependent payoff $c(S_1, S_2)$ that is consistent with
no-arbitrage — no volatility model assumed.

## Theory

The primal problem is

$$
\sup_{\mathbb{P} \in \mathcal{M}(\mu_1, \mu_2)} \mathbb{E}^{\mathbb{P}}[c(S_1, S_2)],
$$

where $\mathcal{M}(\mu_1, \mu_2)$ is the set of martingale couplings of
$\mu_1$ and $\mu_2$. By the MOT duality of Beiglböck, Henry-Labordère &
Penkner (2013) [1], this equals the semi-dual problem

$$
\inf_{u, h} \left\{ \mathbb{E}^{\mu_2}[u(S_2)] + \mathbb{E}^{\mu_1}[\varphi(S_1)] \right\},
\qquad
\varphi(s_1) = \sup_{s_2} \left\{ c(s_1, s_2) - u(s_2) - h(s_1)\,(s_2 - s_1) \right\},
$$

a **convex minimisation** in $(u, h)$. The potentials $u$ and $h$ are
parametrised by small neural networks (2 hidden layers, softplus, hand-written
backpropagation in NumPy — no deep-learning framework), gradients come from
Danskin's theorem [5], and optimisation is Adam [6]. The inner supremum (the
martingale $c$-transform) is approximated by a max over a pool of $K$ samples
from $\mu_2$, following Henry-Labordère (2019) [2]. The argmax
$s_2^\star(s_1)$ recovers the optimal transport map.

A necessary condition for a martingale coupling to exist is
$\mu_1 \le_{cx} \mu_2$ (convex order, Strassen 1965 [8]): same mean, $\mu_2$
more spread out.

## Example

Lookback-style payoff $c(s_1, s_2) = (\max(s_1, s_2) - 1.5)^+$ with
$\mu_1 = U[1, 3]$ and $\mu_2 = U[0, 4]$ (both of mean 2):

![Marginals](assets/marginals.png)

Training the semi-dual objective (5,000 iterations, batch 128, pool $K = 512$):

![Convergence](assets/convergence.png)

The learned transport map $T(s_1) = s_2^\star(s_1)$ — note the characteristic
two-branch (left-curtain) structure predicted by the martingale Brenier
theorem [3]:

![Transport plan](assets/transport-plan.png)

## Payoffs and marginals included

Payoffs (`cost_functions.py`): vanilla call, Asian $(\frac{s_1+s_2}{2} - K)^+$,
lookback $(\max(s_1,s_2) - K)^+$, up-and-out barrier, $|s_1 - s_2|$, $(s_1+s_2)^3$.

Marginals (`density.py`): uniform $U[1,3] \to U[0,4]$,
Gamma$(10, 0.1) \to$ Gamma$(2, 0.5)$, and lognormal with
$\sigma_1 = 0.2 \to \sigma_2 = 0.4$ (mean 1).

## Usage

```bash
pip install numpy scipy matplotlib
python MOTSEMI-Dual.py
```

Edit the `__main__` block to switch payoff (`cost_fn`) and marginals
(`mesure1`, `mesure2`). The solver prints the dual objective $L(u,h)$ — the
robust upper bound — every 500 iterations and plots convergence and the
transport plan at the end.

## Repository layout

| File | Contents |
|---|---|
| `MOTSEMI-Dual.py` | Semi-dual solver: neural nets, martingale $c$-transform, Adam training, plots, theory notes |
| `cost_functions.py` | Payoff functions $c(s_1, s_2)$ |
| `density.py` | Marginal distributions $\mu_1, \mu_2$ |

## References

1. Beiglböck, M., Henry-Labordère, P., Penkner, F. (2013).
   *Model-independent Bounds for Option Prices: A Mass-Transport Approach.*
   Finance and Stochastics, 17(3), 477–501.
2. Henry-Labordère, P. (2019).
   *(Martingale) Optimal Transport and Anomaly Detection with Neural Networks.*
   arXiv:1904.04546.
3. Beiglböck, M., Juillet, N. (2016).
   *On a problem of optimal transport under marginal martingale constraints.*
   Annals of Probability, 44(1), 42–106.
4. Villani, C. (2003). *Topics in Optimal Transportation.*
   Graduate Studies in Mathematics, Vol. 58, AMS.
5. Danskin, J. M. (1967). *The Theory of Max-Min and its Application to
   Weapons Allocation Problems.* Springer.
6. Kingma, D. P., Ba, J. (2015). *Adam: A Method for Stochastic Optimization.*
   ICLR 2015. arXiv:1412.6980.
7. Chambolle, A., Pock, T. (2011).
   *A First-Order Primal-Dual Algorithm for Convex Problems.*
   Journal of Mathematical Imaging and Vision, 40(1), 120–145.
8. Strassen, V. (1965).
   *The existence of probability measures with given marginals.*
   Annals of Mathematical Statistics, 36(2), 423–439.
9. Cybenko, G. (1989).
   *Approximation by superpositions of a sigmoidal function.*
   Mathematics of Control, Signals and Systems, 2(4), 303–314.
10. Cuturi, M. (2013).
    *Sinkhorn Distances: Lightspeed Computation of Optimal Transport.*
    NeurIPS 2013, 2292–2300.
11. Eckstein, S., Kupper, M. (2018).
    *Computation of optimal transport and related hedging problems via
    penalization and neural networks.* arXiv:1802.08539.
12. Guo, G., Obloj, J. (2019).
    *Computational Methods for Martingale Optimal Transport Problems.*
    Annals of Applied Probability. arXiv:1710.07911.
13. Boyd, S., Vandenberghe, L. (2004). *Convex Optimization.*
    Cambridge University Press.
14. Henry-Labordère, P. (2017).
    *Model-free Hedging: A Martingale Optimal Transport Viewpoint.*
    CRC Press.
