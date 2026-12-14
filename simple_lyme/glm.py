"""Negative-binomial regression with a log link: the observation model of every model here.

    cases(t) ~ NegBin(mean mu(t), variance mu + alpha mu^2),   log mu(t) = offset(t) + X(t) beta

nb_fit          maximum-likelihood beta for a known dispersion alpha (iteratively reweighted
                least squares)
sparse_nb_fit   DD-SINDy's inner loop: the same regression, with the memory kernels dropped
                group by group when their coefficients are small (sequential thresholding)
nb_alpha_ml     maximum-likelihood alpha for given means
"""
import numpy as np
from scipy import optimize, special


def nb_loglik(y, mu, alpha):
    """Log likelihood of every observation."""
    mu = np.maximum(np.asarray(mu, float), 1e-9)
    r = 1.0/max(alpha, 1e-9)
    return (special.gammaln(y + r) - special.gammaln(r) - special.gammaln(y + 1)
            + r*np.log(r/(r + mu)) + y*np.log(mu/(r + mu)))


def nb_alpha_ml(y, mu):
    """Maximum-likelihood dispersion for given means."""
    y = np.asarray(y, float)
    f = lambda la: -np.sum(nb_loglik(y, mu, np.exp(la)))
    return float(np.exp(optimize.minimize_scalar(f, bounds=(-8, 3), method="bounded").x))


def nb_fit(y, X, offset, alpha, max_iter=100, tol=1e-10, return_cov=False):
    """Maximum-likelihood coefficients of log E[y] = offset + X beta (IRLS with step halving)."""
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    offset = np.asarray(offset, float)

    def loglik(b):
        mu = np.exp(np.clip(offset + X @ b, -30, 30))
        return float(np.sum(nb_loglik(y, mu, alpha))), mu

    beta = np.linalg.lstsq(X, np.log(y + 0.5) - offset, rcond=None)[0]     # starting values
    ll, mu = loglik(beta)
    for _ in range(max_iter):
        eta = np.log(mu)
        w = mu/(1.0 + alpha*mu)                       # IRLS weights of the NB log link
        z = eta - offset + (y - mu)/mu                # working response
        sw = np.sqrt(w)
        full = np.linalg.lstsq(X*sw[:, None], z*sw, rcond=None)[0]
        new, step = full, 1.0
        ll_new, mu_new = loglik(new)
        while ll_new < ll - 1e-9 and step > 1e-4:     # never accept a step that lowers the likelihood
            step /= 2
            new = beta + step*(full - beta)
            ll_new, mu_new = loglik(new)
        done = abs(ll_new - ll) < tol*(1.0 + abs(ll_new))
        beta, ll, mu = new, ll_new, mu_new
        if done:
            break
    if not return_cov:
        return beta, mu
    w = mu/(1.0 + alpha*mu)
    cov = np.linalg.pinv(X.T @ (X*w[:, None]))
    return beta, mu, cov


def sparse_nb_fit(y, Z, Theta, groups, offset, alpha, lam):
    """DD-SINDy's inner loop.

    Z      the baseline (intercept first, then the seasonal terms): never removed
    Theta  the memory library: one block of columns per driver (its kernel's basis coefficients)
    groups the driver each Theta column belongs to

    The library columns are standardised on these rows.  After every fit each driver whose
    standardised coefficients have a root-mean-square below `lam` is removed whole, and the
    model is refitted, until no driver is removed.  The coefficients are returned on the raw
    library scale (xi, zero for removed drivers) with the baseline coefficients gamma."""
    y = np.asarray(y, float)
    Z = np.asarray(Z, float)
    Theta = np.asarray(Theta, float).reshape(len(y), -1)
    groups = np.asarray(groups, dtype=object)
    nz = Z.shape[1]
    mean = Theta.mean(0) if Theta.size else np.zeros(0)
    sd = Theta.std(0) if Theta.size else np.zeros(0)
    keep = sd > 1e-12
    Ts = (Theta[:, keep] - mean[keep])/sd[keep]
    gk = groups[keep]
    active = np.ones(Ts.shape[1], bool)
    xi_s = np.zeros(Ts.shape[1])
    for _ in range(25):
        beta, mu = nb_fit(y, np.hstack([Z, Ts[:, active]]), offset, alpha)
        xi_s[:] = 0.0
        xi_s[active] = beta[nz:]
        if lam <= 0 or not active.any():
            break
        new = active.copy()
        for g in dict.fromkeys(gk):                   # each driver is one group
            m = (gk == g) & active
            if m.any() and np.sqrt(np.mean(xi_s[m]**2)) < lam:
                new[m] = False
        if (new == active).all():
            break
        active = new
    if not active.any():                              # every kernel removed: the baseline alone
        beta, mu = nb_fit(y, Z, offset, alpha)
        xi_s[:] = 0.0
    xi = np.zeros(Theta.shape[1])
    xi[keep] = xi_s/sd[keep]
    gamma = np.array(beta[:nz], float)
    gamma[0] -= float(np.sum(xi_s*mean[keep]/sd[keep]))     # undo the centring
    kept = list(dict.fromkeys(gk[xi_s != 0])) if len(gk) else []
    return dict(gamma=gamma, xi=xi, mu=mu, kept=kept)
