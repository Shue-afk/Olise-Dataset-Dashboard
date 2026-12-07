from __future__ import annotations
import numpy as np
import pandas as pd
from .model import solve_network

def solve_scenario(demand, facilities, lanes, params):
    return solve_network(
        demand, facilities, lanes,
        max_days=params.get("max_days"),
        rate_multiplier=params.get("rate_multiplier", 1.0),
        fixed_multiplier=params.get("fixed_multiplier", 1.0),
        capacity_multiplier=params.get("capacity_multiplier", 1.0),
        demand_multiplier=params.get("demand_multiplier", 1.0),
        closed_sites=params.get("closed_sites", []),
        forced_open_sites=params.get("forced_open_sites", []),
        min_open=params.get("min_open", 1),
        max_open=params.get("max_open"),
        time_limit=params.get("time_limit", 120),
        mip_gap=params.get("mip_gap", 0.0),
    )

def monte_carlo(demand, facilities, lanes, n_sims=30, cv=0.20,
                seed=42, distribution="Lognormal", max_days=8.0,
                rate_cv=0.0, capacity_cv=0.0):
    """Independent zone demand shocks; optional shared freight/capacity multipliers per run."""
    if n_sims < 1 or cv < 0 or rate_cv < 0 or capacity_cv < 0:
        raise ValueError("Simulation count must be positive and CV values non-negative.")
    rng = np.random.default_rng(seed)
    base_units = demand.units.to_numpy(dtype=float)
    rows = []
    for sim in range(1, n_sims + 1):
        if distribution == "Lognormal":
            s2 = np.log(1 + cv**2)
            mult = rng.lognormal(-0.5*s2, np.sqrt(s2), size=len(base_units))
        elif distribution == "Normal (truncated at zero)":
            mult = np.maximum(0.01, rng.normal(1.0, cv, size=len(base_units)))
        elif distribution == "Uniform":
            width = np.sqrt(3) * cv
            mult = rng.uniform(max(0.01, 1-width), 1+width, size=len(base_units))
        else:
            raise ValueError("Unsupported demand distribution.")
        sim_demand = demand.copy()
        sim_demand["units"] = np.maximum(1, np.rint(base_units * mult)).astype(int)
        rate_mult = max(0.05, rng.normal(1, rate_cv)) if rate_cv else 1.0
        cap_mult = max(0.05, rng.normal(1, capacity_cv)) if capacity_cv else 1.0
        result = solve_network(
            sim_demand, facilities, lanes, max_days=max_days,
            rate_multiplier=rate_mult, capacity_multiplier=cap_mult
        )
        rows.append({
            "simulation": sim, "status": result["status"],
            "total_cost": result.get("total", np.nan),
            "fixed_cost": result.get("fixed", np.nan),
            "variable_cost": result.get("variable", np.nan),
            "avg_proxy_lead_days": result.get("avg_lead_days", np.nan),
            "open_sites": ", ".join(result.get("opened", [])),
            "total_demand": int(sim_demand.units.sum()),
            "rate_multiplier": rate_mult, "capacity_multiplier": cap_mult,
            "reason": result.get("reason", "")
        })
    return pd.DataFrame(rows)
