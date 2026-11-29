"""
UK Tactical Transfer (tau) Estimation Engine (2019-2024), Section 9.2.

Treats the Conservatives as focal party A and Labour / Liberal Democrats as
the fragmented rival bloc (B, C); estimates the anti-Conservative swing and
the Labour-Lib Dem tactical transfer efficiency tau.
"""
import pandas as pd
import numpy as np
import scipy.stats as stats


def analyze_uk_tactical_voting(csv_2019_path):
    df = pd.read_csv(csv_2019_path)

    # Filter to Great Britain only (excluding Northern Ireland)
    df_gb = df[df['Country name'].isin(['England', 'Wales', 'Scotland'])].copy()

    # Define Universe: Con (Incumbent A), Lab (B), Lib Dem (C)
    tot = df_gb['Con'] + df_gb['Lab'] + df_gb['LD']
    df_gb['q'] = df_gb['Con'] / tot
    df_gb['B'] = df_gb['Lab'] / tot
    df_gb['C'] = df_gb['LD'] / tot

    df_gb['theta'] = (df_gb['B'] / (df_gb['B'] + df_gb['C'])).fillna(1.0)
    obs_alliance_seats = 483  # Actual 2024 (411 Lab + 72 LD)

    # 1. Point Estimation
    best_loss = np.inf
    best_s, best_t = 0, 0
    for s in np.linspace(0.10, 0.25, 50):
        for t in np.linspace(0.50, 1.0, 30):
            q_adj = np.clip(df_gb['q'].values - s, 0.0, 1.0)
            m = np.clip(2.0 * t - 1.0 + 2.0 * (1.0 - t) * df_gb['theta'].values, 0.0, None)
            T = m / (1.0 + m)
            pred = int(np.sum(q_adj < T))
            loss = abs(pred - obs_alliance_seats)
            if loss < best_loss:
                best_loss, best_s, best_t = loss, s, t

    print(f"Point Est -> Swing against Con: {best_s*100:.2f}%, Tactical Tau: {best_t:.3f}")

    # 2. Bayesian MAP Estimation
    swing_grid = np.linspace(0.10, 0.25, 40)
    tau_grid = np.linspace(0.50, 1.0, 40)
    posterior = np.zeros((len(swing_grid), len(tau_grid)))

    for i, s in enumerate(swing_grid):
        for j, t in enumerate(tau_grid):
            q_adj = np.clip(df_gb['q'].values - s, 0.0, 1.0)
            m = np.clip(2.0 * t - 1.0 + 2.0 * (1.0 - t) * df_gb['theta'].values, 0.0, None)
            pred = int(np.sum(q_adj < (m / (1.0 + m))))

            log_lik = stats.norm.logpdf(obs_alliance_seats, loc=pred, scale=10.0)
            log_prior_s = stats.norm.logpdf(s, loc=0.15, scale=0.05)
            log_prior_t = stats.beta.logpdf(t, a=7, b=3)
            posterior[i, j] = np.exp(log_lik + log_prior_s + log_prior_t)

    posterior /= posterior.sum()
    map_s = swing_grid[np.argmax(posterior.sum(axis=1))]
    map_t = tau_grid[np.argmax(posterior.sum(axis=0))]
    print(f"Bayes MAP -> Swing: {map_s*100:.2f}%, Tactical Tau: {map_t:.3f}")

    return best_s, best_t, map_s, map_t
