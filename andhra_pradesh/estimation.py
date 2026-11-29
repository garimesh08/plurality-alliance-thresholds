"""
Parameter estimation for the 2024 Andhra Pradesh election (Section 6).

Method 1: point estimation via absolute error minimization
Method 2: non-parametric constituency bootstrapping
Method 3: Bayesian posterior surface approximation
"""
import numpy as np
import scipy.stats as stats


def predict_seats(swing, tau_B, data):
    """Alliance seat tally under the threshold model T_BC(theta, tau)."""
    q_adj = np.clip(data['q'].values - swing, 0.0, 1.0)
    m_BC = np.clip(2.0 * tau_B - 1.0 + 2.0 * (1.0 - tau_B) * data['theta'].values, 0.0, None)
    T_BC = m_BC / (1.0 + m_BC)
    return int(np.sum(q_adj < T_BC))


# --- Method 1: Point Estimation via Absolute Error Minimization -------------
def estimate_point_parameters(df, obs_seats=164):
    best_loss = np.inf
    best_params = (0.0, 0.0)
    for s in np.linspace(0.05, 0.15, 50):
        for t in np.linspace(0.70, 1.0, 30):
            pred = predict_seats(s, t, df)
            loss = abs(pred - obs_seats)
            if loss < best_loss:
                best_loss = loss
                best_params = (s, t)
    return best_params, best_loss


# --- Method 2: Non-Parametric Constituency Bootstrapping --------------------
def bootstrap_parameter_confidence(df, obs_seats=164, n_bootstraps=500):
    np.random.seed(42)
    boot_swings, boot_taus = [], []
    for _ in range(n_bootstraps):
        df_boot = df.sample(frac=1.0, replace=True)
        min_err = np.inf
        opt_pair = (0.0, 0.0)
        for s in np.linspace(0.08, 0.15, 20):
            for t in np.linspace(0.70, 1.0, 15):
                err = abs(predict_seats(s, t, df_boot) - obs_seats)
                if err < min_err:
                    min_err = err
                    opt_pair = (s, t)
        boot_swings.append(opt_pair[0])
        boot_taus.append(opt_pair[1])

    s_ci = np.percentile(boot_swings, [2.5, 97.5])
    t_ci = np.percentile(boot_taus, [2.5, 97.5])
    return s_ci, t_ci


# --- Method 3: Bayesian Posterior Surface Approximation ---------------------
def compute_bayesian_posterior(df, obs_seats=164):
    swing_grid = np.linspace(0.08, 0.15, 40)
    tau_grid = np.linspace(0.70, 1.0, 40)
    posterior = np.zeros((len(swing_grid), len(tau_grid)))

    for i, s in enumerate(swing_grid):
        for j, t in enumerate(tau_grid):
            pred = predict_seats(s, t, df)
            log_lik = stats.norm.logpdf(obs_seats, loc=pred, scale=5.0)
            log_prior_s = stats.norm.logpdf(s, loc=0.10, scale=0.03)
            log_prior_t = stats.beta.logpdf(t, a=8, b=2)
            posterior[i, j] = np.exp(log_lik + log_prior_s + log_prior_t)

    posterior /= posterior.sum()
    map_s = swing_grid[np.argmax(posterior.sum(axis=1))]
    map_t = tau_grid[np.argmax(posterior.sum(axis=0))]
    return map_s, map_t, posterior
