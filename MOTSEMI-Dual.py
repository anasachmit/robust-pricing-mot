"""
THÉORIE
-------
Le dual du MOT (Beiglböck, Henry-Labordère, Penkner, 2013) donne:

  MK_c = inf_{u,h} { E^μ2[u(S2)] + E^μ1[φ(S1)] }

  φ(s1) = sup_{s2} { c(s1,s2) - u(s2) - h(s1)·(s2 - s1) }

C'est une MINIMISATION convexe.
Le gradient est donné par le théorème de Danskin (1967).

RÉFÉRENCES
----------
[1] Beiglböck, M., Henry-Labordère, P., Penkner, F. (2013).
    "Model-independent Bounds for Option Prices: A Mass-Transport Approach."
    Finance and Stochastics, 17(3):477-501.
    → Dualité du MOT, formulation semi-duale.

[2] Henry-Labordère, P. (2019).
    "(Martingale) Optimal Transport and Anomaly Detection with Neural Networks."
    arXiv:1904.04546v2.
    → Algorithme primal-dual (Arrow-Hurwicz) avec réseaux de neurones.
    → Section 3.8: cas MOT, 5 réseaux.
    → Section 4.3, Figure 4: exact simplex = 9.19.

[3] Beiglböck, M., Juillet, N. (2016).
    "On a problem of optimal transport under marginal martingale constraints."
    Annals of Probability, 44(1):42-106.
    → Théorème de Brenier martingale: P* supportée sur deux cartes Tu, Td.
    → Condition twist martingale: ∂s1 ∂²s2 c ≥ 0.

[4] Villani, C. (2003).
    "Topics in Optimal Transportation."
    Graduate Studies in Mathematics, Vol. 58, AMS.
    → Théorème 5.10: dualité de Kantorovich.
    → Théorème de Brenier classique (twist condition).

[5] Danskin, J.M. (1967).
    "The Theory of Max-Min and its Application to Weapons Allocation Problems."
    Springer.
    → Théorème de Danskin: ∇_θ sup_y g(θ,y) = ∇_θ g(θ, y*(θ)).
    → Voir aussi Bertsekas (1999), "Nonlinear Programming", Prop. B.25.

[6] Kingma, D.P., Ba, J. (2015).
    "Adam: A Method for Stochastic Optimization."
    ICLR 2015. arXiv:1412.6980.
    → Optimiseur Adam utilisé pour la descente de gradient.

[7] Chambolle, A., Pock, T. (2011).
    "A First-Order Primal-Dual Algorithm for Convex Problems."
    Journal of Mathematical Imaging and Vision, 40(1):120-145.
    → Convergence d'Arrow-Hurwicz: F concave, G convexe, ||K||η² < 1.

[8] Strassen, V. (1965).
    "The existence of probability measures with given marginals."
    Annals of Mathematical Statistics, 36(2):423-439.
    → Condition nécessaire μ1 ≤_cx μ2 pour l'existence du MOT.

[9] Cybenko, G. (1989).
    "Approximation by superpositions of a sigmoidal function."
    Mathematics of Control, Signals and Systems, 2(4):303-314.
    → Théorème d'approximation universelle des réseaux de neurones.

[10] Cuturi, M. (2013).
     "Sinkhorn Distances: Lightspeed Computation of Optimal Transport."
     NeurIPS 2013, pp. 2292-2300.
     → Relaxation entropique pour l'OT.

[11] Eckstein, S., Kupper, M. (2018).
     "Computation of optimal transport and related hedging problems
      via penalization and neural networks."
     arXiv:1802.08539.
     → Méthode de pénalisation, instable pour γ grand.

[12] Guo, G., Obloj, J. (2019).
     "Computational Methods for Martingale Optimal Transport problems."
     Annals of Applied Probability (to appear). arXiv:1710.07911.
     → Sinkhorn pour le MOT, instable pour ε petit.

[13] Boyd, S., Vandenberghe, L. (2004).
     "Convex Optimization." Cambridge University Press.
     → Section 3.2.3: sup de fonctions convexes est convexe.

[14] Henry-Labordère, P. (2017).
     "Model-free Hedging: A Martingale Optimal Transport Viewpoint."
     CRC Press, Chapman & Hall, Financial Mathematics Series.
     → Introduction complète au MOT et sa pertinence en finance.

===============================================================================
"""
from cost_functions import cost ,cost_quad, cost_asian, cost_max, cost_barrier_option, cost_abs 
from density import uni1, uni2 ,gamma1, gamma2, log1, log2, vol1, vol2  
import numpy as np
import matplotlib.pyplot as plt





def softplus(x):
    return np.where(x > 20, x, np.log1p(np.exp(np.clip(x, -50, 20))))


def softplus_grad(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


# neural network 

class Net:

    def __init__(self, H=32):
        sc = lambda a, b: np.sqrt(2.0 / (a + b))
        self.W1 = np.random.randn(H, 1) * sc(1, H)
        self.b1 = np.zeros(H)
        self.W2 = np.random.randn(H, H) * sc(H, H)
        self.b2 = np.zeros(H)
        self.W3 = np.random.randn(1, H) * sc(H, 1)
        self.b3 = np.zeros(1)
        self.cache = {}
        self.params = ['W1','b1','W2','b2','W3','b3']
        self.m = {p: np.zeros_like(getattr(self, p)) for p in self.params}
        self.v = {p: np.zeros_like(getattr(self, p)) for p in self.params}
        self.t = 0

    def forward(self, x):
        """Forward pass: x (N,1) → out (N,1). Stocke le cache."""
        z1 = x @ self.W1.T + self.b1;  a1 = softplus(z1)
        z2 = a1 @ self.W2.T + self.b2; a2 = softplus(z2)
        out = a2 @ self.W3.T + self.b3
        self.cache = {'x': x, 'z1': z1, 'a1': a1, 'z2': z2, 'a2': a2}
        return out

    def backward(self, d_out):
        """Backprop: reçoit ∂L/∂out (N,1), retourne ∂L/∂x (N,1)."""
        x, z1, a1 = self.cache['x'], self.cache['z1'], self.cache['a1']
        z2, a2 = self.cache['z2'], self.cache['a2']
        n = x.shape[0]
        # Couche 3
        dW3 = d_out.T @ a2 / n; db3 = d_out.mean(0)
        da2 = d_out @ self.W3
        # Couche 2
        dz2 = da2 * softplus_grad(z2)
        dW2 = dz2.T @ a1 / n; db2 = dz2.mean(0)
        da1 = dz2 @ self.W2
        # Couche 1
        dz1 = da1 * softplus_grad(z1)
        dW1 = dz1.T @ x / n; db1 = dz1.mean(0)
        dx = dz1 @ self.W1
        self.grads = {'W1':dW1,'b1':db1,'W2':dW2,'b2':db2,'W3':dW3,'b3':db3}
        return dx

    def step(self, lr, sign=1.0, clip=5.0):
        """Adam [6]. sign=+1: descente, sign=-1: montée."""
        self.t += 1
        for p in self.params:
            g = np.clip(self.grads[p], -clip, clip)
            self.m[p] = 0.9 * self.m[p] + 0.1 * g
            self.v[p] = 0.999 * self.v[p] + 0.001 * g**2
            m_hat = self.m[p] / (1 - 0.9**self.t)
            v_hat = self.v[p] / (1 - 0.999**self.t)
            val = getattr(self, p)
            setattr(self, p, val - sign * lr * m_hat / (np.sqrt(v_hat) + 1e-8))





# c-transformation martingale

def mart_c_transform(u_net, h_net,cost_fn, s1_batch, s2_pool):
    """
    Calcule la c-transformée martingale [1, 4]:
    
      φ(s1_i) = max_j { c(s1_i, s2_j) - u(s2_j) - h(s1_i)·(s2_j - s1_i) }
    
    Le sup continu est approché par un max sur K points [2].
    
    s2*(s1) = argmax est le transport optimal: c'est le point s2 
    vers lequel s1 est envoyé par le plan P*.
    """
    N = s1_batch.shape[0]
    u_vals = u_net.forward(s2_pool)        # u(s2_j): (K, 1)
    h_vals = h_net.forward(s1_batch)       # h(s1_i): (N, 1)
    C = cost_fn(s1_batch, s2_pool.T)          # c(s1_i, s2_j): (N, K)
    penalty = h_vals * (s2_pool.T - s1_batch)  # h(s1)(s2-s1): (N, K)
    obj = C - u_vals.T - penalty           # (N, K)
    best_j = np.argmax(obj, axis=1)        # (N,)
    phi = obj[np.arange(N), best_j].reshape(-1, 1)
    s2star = s2_pool[best_j]               # (N, 1)
    return phi, s2star


#solveur MOT semi-dual

def solve_mot(sample_mu1, sample_mu2, cost_fn, N_iter=2000, bs=128, K=512, lr_u=5e-4, lr_h=5e-4, H=32):
    """
    Résout le MOT par la formulation semi-duale [1].
    Minimisation convexe [13]. Gradients par Danskin [5].
    """
    u_net = Net(H)
    h_net = Net(H)

    
    np.random.seed(123)
    s1_eval = sample_mu1(4096)
    s2_eval = sample_mu2(4096)
    np.random.seed(42)

    history = {'it': [], 'L': [], 'mart': []}
    
    # --- Variables pour sauvegarder le meilleur modèle sur la fin ---
    best_mart_recent = float('inf')
    best_u_weights = None
    best_h_weights = None

    for it in range(1, N_iter + 1):
        s1 = sample_mu1(bs)
        s2 = sample_mu2(bs)
        s2_pool = sample_mu2(K)

        # C-transform martingale
        phi, s2star = mart_c_transform(u_net, h_net, cost_fn, s1, s2_pool)

        # --- Gradient ∂L/∂θ_u par Danskin [5] ---
        u_net.forward(s2)
        u_net.backward(np.ones((bs, 1)))
        gu1 = {p: u_net.grads[p].copy() for p in u_net.params}

        u_net.forward(s2star)
        u_net.backward(-np.ones((bs, 1)))

        for p in u_net.params:
            u_net.grads[p] = gu1[p] + u_net.grads[p]
        u_net.step(lr_u, sign=1.0)  # descente

        # --- Gradient ∂L/∂θ_h par Danskin [5] ---
        residual = s2star - s1
        h_net.forward(s1)
        h_net.backward(-residual)
        h_net.step(lr_h, sign=1.0)  # descente

        # --- SAUVEGARDE DU MEILLEUR MODÈLE (meilleur erreur martingale) ---
        if it > N_iter - 1000:
            _, s2star_ev = mart_c_transform(u_net, h_net, cost_fn, s1_eval, s2_eval)
            current_mart = float(np.abs(s2star_ev - s1_eval).mean())
            if current_mart < best_mart_recent:
                best_mart_recent = current_mart
                best_u_weights = {p: getattr(u_net, p).copy() for p in u_net.params}
                best_h_weights = {p: getattr(h_net, p).copy() for p in h_net.params}

        # Évaluation
        if it % 500 == 0 or it == 1:
            phi_ev, s2star_ev = mart_c_transform(u_net, h_net, cost_fn, s1_eval, s2_eval)
            u_ev = u_net.forward(s2_eval)
            L_val = float(phi_ev.mean() + u_ev.mean())
            mart_err = float(np.abs(s2star_ev - s1_eval).mean())

            history['it'].append(it)
            history['L'].append(L_val)
            history['mart'].append(mart_err)

            # CORRECTION : Remplacer 200 par 500 pour que ça s'affiche bien !
            if it % 500 == 0 or it == 1:
                print(f"  {it:>6d} | L = {L_val:+.4f} | |mart| = {mart_err:.4f}")

    # --- RESTAURATION DU MEILLEUR MODÈLE ---
    if best_u_weights is not None:
        for p in u_net.params:
            setattr(u_net, p, best_u_weights[p])
            setattr(h_net, p, best_h_weights[p])
        print(f"\n[*] Restauration du meilleur modèle (1000 dernières itérations).")
        print(f"[*] Erreur martingale minimale (saut retenu) : {best_mart_recent:.4f}")

    return u_net, h_net, history


# visualisation

def plot_results(u_net, h_net, history, sample_mu1, sample_mu2, cost_fn,
                 title="MOT Semi-Dual", exact=None):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle(title, fontsize=14, fontweight='bold')

    # Convergence
    ax = axes[0]
    ax.plot(history['it'], history['L'], '#1f77b4', lw=1.5)
    if exact is not None:
        ax.axhline(exact, color='red', ls='--', lw=2, label=f'Exact = {exact}')
    last = np.mean(history['L'][-5:])
    ax.axhline(last, color='green', ls=':', lw=1.5,
               label=f'Final = {last:.4f}')
    ax.set_xlabel('Iterations'); ax.set_ylabel('$L(u,h)$')
    ax.set_title('Convergence', fontweight='bold')
    ax.legend(fontsize=8); ax.grid(True, alpha=0.2)

    # Transport plan
    ax = axes[1]
    np.random.seed(777)
    s1t = sample_mu1(3000); s2p = sample_mu2(5000)
    _, s2star = mart_c_transform(u_net, h_net, cost_fn, s1t, s2p)
    ax.scatter(s1t.flatten(), s2star.flatten(), s=3, alpha=0.2, c='#1f77b4')
    lims = [min(s1t.min(), s2star.min()), max(s1t.max(), s2star.max())]
    ax.plot(lims, lims, 'r--', lw=1.5, alpha=0.5, label='$s_2=s_1$')
    ax.set_xlabel('$S_1$'); ax.set_ylabel('$T(S_1)$')
    ax.set_title('Transport plan', fontweight='bold')
    ax.legend(); ax.grid(True, alpha=0.2)

    

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    # plt.savefig('mot_semidual.png', dpi=150, bbox_inches='tight')
    plt.show()


# =============================================================================
# 8. EXÉCUTION
# =============================================================================

if __name__ == '__main__':
    cost_fn = cost_quad            
    # cost_fn= cost_asian
    # cost_fn = cost_max
    # cost_fn = cost_barrier_option
    # cost_fn = cost  
    # cost_fn = cost_abs
    
    mesure1 = uni1
    mesure2 = uni2

    # mesure1 = gamma1
    # mesure2 = gamma2

    # mesure1 = log1
    # mesure2 = log2


    # --- Uniformes ---
    mu1 = lambda n: mesure1.rvs(size=(n, 1))
    mu2 = lambda n: mesure2.rvs(size=(n, 1))
    dist_name = "U[1,3] → U[0,4]"
    # dist_name = "gamma(a=10, scale=0.1) → gamma(a=2, scale=0.5)"
    # dist_name = f"lognorm(σ1={vol1}, σ2={vol2})"

    u_net, h_net, history = solve_mot(
        N_iter=5000,sample_mu1=mu1,
        sample_mu2=mu2,
        cost_fn=cost_fn, bs=128, K=512, lr_u=5e-4, lr_h=5e-4, H=32
    )

    last = np.mean(history['L'][-5:])
    

    plot_results(u_net, h_net, history, mu1, mu2, cost_fn)