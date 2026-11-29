# Fragmentation, Transfer Compatibility, and Majority-Safe Alliances under Plurality Rule

Code accompanying the paper *"Fragmentation, Transfer Compatibility, and Majority-Safe Alliances under Plurality Rule — Theory and Empirical Estimation in Andhra Pradesh (2014–2029) and the United Kingdom (2019–2029)"*.

All of the paper's results come from one constituency-level model. In each seat, the opposition alliance wins when the incumbent's (adjusted) vote share falls below the alliance-adjusted plurality threshold:

```
m_BC(θ, τ) = max{ 2τ − 1 + 2(1 − τ)θ , 0 }
T_BC(θ, τ) = m_BC / (1 + m_BC)
```

Here θ is opposition fragmentation and τ is vote-transfer efficiency between the allied parties.

## Repository structure

```
andhra_pradesh/
  data_prep.py                    # 2019 baseline: three-bloc normalisation, θ_s
  estimation.py                   # Section 6: point estimate, bootstrap CIs, Bayesian MAP
  forecast_2024_retrospective.py  # Section 8.1: 2024 "time-capsule" Monte Carlo + transition bootstrap
  forecast_2029.py                # Section 8.2: 2029 forward Monte Carlo + transition bootstrap
uk/
  tactical_transfer_2019_2024.py  # Section 9.2: Labour–Lib Dem tactical τ estimation
  forecast_2029.py                # Section 9.3: 2029 Labour vs. fractured/united Right
data/
  README.md                       # expected input CSV columns
```

| Paper section | File | Function |
|---|---|---|
| A.1 Data extraction & normalisation | `andhra_pradesh/data_prep.py` | `prepare_baseline_2019` |
| 6.1 Method 1 – point estimation | `andhra_pradesh/estimation.py` | `predict_seats`, `estimate_point_parameters` |
| 6.2 Method 2 – constituency bootstrap | `andhra_pradesh/estimation.py` | `bootstrap_parameter_confidence` |
| 6.3 Method 3 – Bayesian posterior | `andhra_pradesh/estimation.py` | `compute_bayesian_posterior` |
| 8.1 Retrospective Monte Carlo | `andhra_pradesh/forecast_2024_retrospective.py` | `run_retrospective_monte_carlo` |
| 8.1 Retrospective transition bootstrap | `andhra_pradesh/forecast_2024_retrospective.py` | `run_retrospective_transition_bootstrap` |
| 8.2.1 2029 Monte Carlo | `andhra_pradesh/forecast_2029.py` | `run_forward_2029_monte_carlo` |
| 8.2.2 2029 transition bootstrap | `andhra_pradesh/forecast_2029.py` | `run_forward_2029_transition_bootstrap` |
| 9.2 UK tactical transfer estimation | `uk/tactical_transfer_2019_2024.py` | `analyze_uk_tactical_voting` |
| 9.3 UK 2029 Monte Carlo | `uk/forecast_2029.py` | `run_uk_2029_monte_carlo` |

## Algorithm 1: Parametric Forward Monte Carlo engine

```
Input:  baseline D = {(q_s, θ_s)}, s = 1..M; iterations N; priors (μ_swing, σ_state, σ_local, α, β)
Output: simulated seat distribution S ∈ Z^N; probability of majority P_maj

S ← zeros(N)
for k = 1..N:
    s_state ~ N(μ_swing, σ_state²)
    τ       ~ Beta(α, β)
    ε       ~ N(0, σ_local² I_M)
    q_adj   ← clip(q − s_state − ε, 0, 1)
    m_BC    ← max{2τ − 1 + 2(1 − τ)θ, 0}
    T_BC    ← m_BC / (1 + m_BC)
    S[k]    ← Σ_s 1(q_adj[s] < T_BC[s])
P_maj ← (1/N) Σ_k 1(S[k] ≥ ⌈M/2⌉)
return S, P_maj
```

## Usage

```bash
pip install -r requirements.txt
```

```python
from andhra_pradesh.data_prep import prepare_baseline_2019
from andhra_pradesh.estimation import (estimate_point_parameters,
                                       bootstrap_parameter_confidence,
                                       compute_bayesian_posterior)

df19 = prepare_baseline_2019("data/ap_2019.csv")
(s_hat, tau_hat), loss = estimate_point_parameters(df19, obs_seats=164)
s_ci, tau_ci = bootstrap_parameter_confidence(df19)
map_s, map_tau, posterior = compute_bayesian_posterior(df19)
```

All stochastic routines seed NumPy's PRNG with `np.random.seed(42)`, so results are reproducible (see Section 10.2 of the paper).

## Data

The election-result CSVs are not included. See [`data/README.md`](data/README.md) for the columns each script expects.
