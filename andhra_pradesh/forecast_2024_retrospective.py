"""
2024 retrospective "time-capsule" forecasts (vantage point: 2023), Section 8.1.

Uses only 2014-2019 information to forecast the 2024 TDP-JSP alliance result.
"""
import numpy as np


def run_retrospective_monte_carlo(df19, mu_swing=0.0559, sigma_state=0.03, sigma_local=0.045, n_sims=10000):
    """2024 Retrospective Parametric Monte Carlo."""
    np.random.seed(42)
    alliance_seats = np.zeros(n_sims, dtype=int)
    q_base = df19['q'].values
    theta = df19['theta'].values
    n_seats = len(df19)

    for i in range(n_sims):
        s_macro = np.random.normal(loc=mu_swing, scale=sigma_state)
        tau = np.random.beta(a=15, b=5)
        s_local = np.random.normal(loc=0.0, scale=sigma_local, size=n_seats)

        q_adj = np.clip(q_base - s_macro - s_local, 0.0, 1.0)
        m_BC = np.clip(2.0 * tau - 1.0 + 2.0 * (1.0 - tau) * theta, 0.0, None)
        T_BC = m_BC / (1.0 + m_BC)

        alliance_seats[i] = np.sum(q_adj < T_BC)

    return alliance_seats


def run_retrospective_transition_bootstrap(df14, df19, n_sims=10000):
    """2024 Retrospective Time-Capsule Transition Bootstrap."""
    np.random.seed(42)
    historical_inc_shifts = df19['TDP'].values - df14['TDP'].values
    historical_chal_shifts = df19['YSRCP'].values - df14['YSRCP'].values

    base_ysrcp = df19['YSRCP'].values
    base_alliance = df19['TDP'].values + df19['JSP'].values

    sim_alliance_seats = np.zeros(n_sims, dtype=int)
    for i in range(n_sims):
        boot_idx = np.random.choice(range(175), size=175, replace=True)
        sim_ysrcp = base_ysrcp + historical_inc_shifts[boot_idx]
        sim_alliance = base_alliance + historical_chal_shifts[boot_idx]
        sim_alliance_seats[i] = np.sum(sim_alliance > sim_ysrcp)

    return sim_alliance_seats
