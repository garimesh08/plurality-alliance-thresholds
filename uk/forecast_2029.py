"""
UK 2029 Prospective Forward Monte Carlo Engine (Labour vs. The Right), Section 9.3.

Labour is focal party A; the right-wing opposition is split between the
Conservatives (B) and Reform UK (C).
"""
import numpy as np


def run_uk_2029_monte_carlo(df24_gb, mu_swing=0.05, sigma_state=0.02, sigma_local=0.05,
                            right_united=False, n_sims=10000):
    np.random.seed(42)
    labour_seats = np.zeros(n_sims, dtype=int)
    n_seats = len(df24_gb)

    # 2024 Baseline: Normalize universe to Lab (q), Con (B), and Reform UK (C)
    tot = df24_gb['Lab'] + df24_gb['Con'] + df24_gb['RUK']
    q_base = (df24_gb['Lab'] / tot).values
    b_base = (df24_gb['Con'] / tot).values
    c_base = (df24_gb['RUK'] / tot).values
    theta = (b_base / (b_base + c_base))
    theta = np.nan_to_num(theta, nan=1.0)

    for i in range(n_sims):
        # Draw macro swing away from Labour
        s_macro = np.random.normal(loc=mu_swing, scale=sigma_state)
        # Draw local constituency noise
        s_local = np.random.normal(loc=0.0, scale=sigma_local, size=n_seats)

        # Determine Right-Wing transfer efficiency (tau)
        if right_united:
            tau = 1.0  # Perfect electoral pact between Con and RUK
        else:
            tau = np.random.beta(a=7, b=3)  # Fractured status quo (mean ~0.7)

        q_adj = np.clip(q_base - s_macro - s_local, 0.0, 1.0)

        # Calculate plurality threshold for Labour
        m = np.clip(2.0 * tau - 1.0 + 2.0 * (1.0 - tau) * theta, 0.0, None)
        T = m / (1.0 + m)

        # Count retained seats
        labour_seats[i] = np.sum(q_adj > T)

    return labour_seats


if __name__ == "__main__":
    import pandas as pd
    import sys

    # Usage: python uk/forecast_2029.py data/uk_2024_gb.csv
    df24_gb = pd.read_csv(sys.argv[1])

    # Execute Scenarios (e.g., 5% Swing against Labour)
    seats_fractured = run_uk_2029_monte_carlo(df24_gb, mu_swing=0.05, right_united=False)
    seats_united = run_uk_2029_monte_carlo(df24_gb, mu_swing=0.05, right_united=True)
    print(f"Fractured Right: {seats_fractured.mean():.0f} +/- {seats_fractured.std():.0f} Labour seats")
    print(f"United Right:    {seats_united.mean():.0f} +/- {seats_united.std():.0f} Labour seats")
