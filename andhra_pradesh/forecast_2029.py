"""
2029 prospective forecasts for the Andhra Pradesh Assembly, Section 8.2.
"""
import numpy as np


def run_forward_2029_monte_carlo(df24, mu_swing=0.0817, sigma_state=0.03, sigma_local=0.051, n_sims=10000):
    """2029 Prospective Forward Parametric Monte Carlo Engine."""
    np.random.seed(42)
    ysrcp_seats = np.zeros(n_sims, dtype=int)
    base_Y = df24['base_Y'].values
    base_A = df24['base_A'].values
    n_seats = len(df24)

    for i in range(n_sims):
        s_macro = np.random.normal(loc=mu_swing, scale=sigma_state)
        s_local = np.random.normal(loc=0.0, scale=sigma_local, size=n_seats)

        y_sim = np.clip(base_Y + s_macro + s_local, 0.0, 1.0)
        a_sim = np.clip(base_A - s_macro - s_local, 0.0, 1.0)

        ysrcp_seats[i] = np.sum(y_sim > a_sim)

    return ysrcp_seats


def run_forward_2029_transition_bootstrap(df19, df24, n_sims=10000):
    """2029 Prospective Non-Parametric Transition Bootstrap."""
    np.random.seed(42)
    delta_inc_shifts = df24['YSRCP'].values - df19['YSRCP'].values
    delta_chal_shifts = df24['Alliance'].values - df19['Alliance'].values

    base_alliance_24 = df24['Alliance'].values
    base_ysrcp_24 = df24['YSRCP'].values

    ysrcp_seats_29 = np.zeros(n_sims, dtype=int)
    for i in range(n_sims):
        boot_idx = np.random.choice(range(175), size=175, replace=True)
        sim_alliance = base_alliance_24 + delta_inc_shifts[boot_idx]
        sim_ysrcp = base_ysrcp_24 + delta_chal_shifts[boot_idx]
        ysrcp_seats_29[i] = np.sum(sim_ysrcp > sim_alliance)

    return ysrcp_seats_29
