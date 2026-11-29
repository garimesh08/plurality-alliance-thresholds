"""
UK 2024 Retrospective Monte Carlo Forecast (vantage point: 2023), Section 9.3.

Anchored to the 2019 Great Britain baseline: Conservatives as focal party A,
Labour (B) and Liberal Democrats (C) as the rival bloc.
"""
import numpy as np


def run_uk_retrospective_forecast(df19_gb, mu_swing=0.12, sigma_state=0.03, sigma_local=0.05, n_sims=10000):
    np.random.seed(42)
    alliance_seats = np.zeros(n_sims, dtype=int)
    n_seats = len(df19_gb)

    # 2019 Baseline Universe: Incumbent A (Con), Rivals B (Lab) and C (LD)
    tot = df19_gb['Con'] + df19_gb['Lab'] + df19_gb['LD']
    q_base = (df19_gb['Con'] / tot).values
    b_base = (df19_gb['Lab'] / tot).values
    c_base = (df19_gb['LD'] / tot).values

    theta = b_base / (b_base + c_base)
    theta = np.nan_to_num(theta, nan=1.0)

    for i in range(n_sims):
        s_macro = np.random.normal(loc=mu_swing, scale=sigma_state)
        s_local = np.random.normal(loc=0.0, scale=sigma_local, size=n_seats)
        tau = np.random.beta(a=7, b=3)

        q_adj = np.clip(q_base - s_macro - s_local, 0.0, 1.0)
        m = np.clip(2.0 * tau - 1.0 + 2.0 * (1.0 - tau) * theta, 0.0, None)
        T = m / (1.0 + m)

        alliance_seats[i] = np.sum(q_adj < T)

    return alliance_seats
