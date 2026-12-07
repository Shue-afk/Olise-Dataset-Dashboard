from __future__ import annotations
import pandas as pd
import pulp

def solve_network(demand_df, facilities_df, lanes_df, *,
                  max_days=None, rate_multiplier=1.0, fixed_multiplier=1.0,
                  capacity_multiplier=1.0, demand_multiplier=1.0,
                  closed_sites=None, forced_open_sites=None,
                  min_open=1, max_open=None, relax_capacity=False,
                  time_limit=120, mip_gap=0.0, msg=False):
    """Facility-location MILP: minimize fixed + variable costs, serve every zone."""
    closed_sites = set(closed_sites or [])
    forced_open_sites = set(forced_open_sites or [])
    D, F, L = demand_df.copy(), facilities_df.copy(), lanes_df.copy()
    if D.empty or F.empty:
        return {"status": "Invalid", "reason": "Demand and facilities must be non-empty."}
    if D.zone.duplicated().any() or F.site.duplicated().any():
        return {"status": "Invalid", "reason": "Zone and site identifiers must be unique."}
    if closed_sites & forced_open_sites:
        return {"status": "Invalid", "reason": "A facility cannot be both forced open and closed."}
    unknown = (closed_sites | forced_open_sites) - set(F.site)
    if unknown:
        return {"status": "Invalid", "reason": f"Unknown facility names: {sorted(unknown)}"}
    if min_open < 0 or (max_open is not None and max_open < min_open):
        return {"status": "Invalid", "reason": "Facility-count limits are inconsistent."}

    D["units"] = pd.to_numeric(D.units, errors="coerce") * float(demand_multiplier)
    F["fixed_cost"] = pd.to_numeric(F.fixed_cost, errors="coerce") * float(fixed_multiplier)
    F["capacity"] = pd.to_numeric(F.capacity, errors="coerce") * float(capacity_multiplier)
    L["unit_cost"] = pd.to_numeric(L.unit_cost, errors="coerce") * float(rate_multiplier)
    if (D.units <= 0).any() or D.units.isna().any():
        return {"status": "Invalid", "reason": "Demand must be positive and numeric."}
    if (F.capacity <= 0).any() or F.capacity.isna().any() or (F.fixed_cost < 0).any():
        return {"status": "Invalid", "reason": "Facility capacities must be positive and fixed costs non-negative."}
    if (L.unit_cost < 0).any() or L.unit_cost.isna().any():
        return {"status": "Invalid", "reason": "Lane costs must be non-negative and numeric."}
    if "lead_time_days" not in L:
        return {"status": "Invalid", "reason": "Lane table needs lead_time_days."}

    sites, zones = F.site.tolist(), D.zone.tolist()
    d = D.set_index("zone").units.to_dict()
    fix = F.set_index("site").fixed_cost.to_dict()
    cap = F.set_index("site").capacity.to_dict()
    lane_index = L.set_index(["site", "zone"])
    missing_lanes = [(i, j) for i in sites for j in zones if (i, j) not in lane_index.index]
    if missing_lanes:
        return {"status": "Invalid", "reason": f"Missing {len(missing_lanes)} site-zone lane records."}
    cost = lane_index.unit_cost.to_dict()
    lead = lane_index.lead_time_days.to_dict()

    allowed = [(i, j) for i in sites for j in zones
               if (max_days is None or lead[(i, j)] <= float(max_days) + 1e-9)
               and i not in closed_sites]
    uncovered = [j for j in zones if not any((i, j) in allowed for i in sites)]
    if uncovered:
        return {"status": "Infeasible", "reason": f"{len(uncovered)} zones have no eligible facility under this service limit.",
                "uncovered": uncovered}

    model = pulp.LpProblem("Olist_Facility_Location", pulp.LpMinimize)
    y = pulp.LpVariable.dicts("open", sites, cat="Binary")
    x = pulp.LpVariable.dicts("ship", allowed, lowBound=0, cat="Continuous")
    model += (pulp.lpSum(fix[i] * y[i] for i in sites)
              + pulp.lpSum(cost[(i, j)] * x[(i, j)] for i, j in allowed))
    for j in zones:
        model += pulp.lpSum(x[(i, j)] for i in sites if (i, j) in x) == d[j]
    for i in sites:
        model += pulp.lpSum(x[(i, j)] for j in zones if (i, j) in x) <= (
            (max(float(D.units.sum()), cap[i]) if relax_capacity else cap[i]) * y[i]
        )
        if i in closed_sites:
            model += y[i] == 0
        if i in forced_open_sites:
            model += y[i] == 1
    model += pulp.lpSum(y[i] for i in sites) >= int(min_open)
    if max_open is not None:
        model += pulp.lpSum(y[i] for i in sites) <= int(max_open)

    solver = pulp.PULP_CBC_CMD(msg=msg, gapRel=float(mip_gap), timeLimit=int(time_limit))
    try:
        model.solve(solver)
    except Exception as e:
        return {"status": "SolverError", "reason": str(e)}
    status = pulp.LpStatus[model.status]
    if status != "Optimal":
        return {"status": status, "reason": "Solver did not return an optimal solution."}

    ship = pd.DataFrame(0.0, index=sites, columns=zones)
    for i, j in allowed:
        val = x[(i, j)].value()
        ship.loc[i, j] = 0.0 if val is None else float(val)
    opened = [i for i in sites if (y[i].value() or 0) > 0.5]
    fixed_total = sum(fix[i] for i in opened)
    variable_total = sum(cost[(i, j)] * ship.loc[i, j] for i, j in allowed)
    utilisation = pd.DataFrame({
        "units_shipped": ship.loc[opened].sum(axis=1),
        "capacity": [cap[i] for i in opened]
    })
    utilisation["utilisation_pct"] = 100 * utilisation.units_shipped / utilisation.capacity
    weighted_lead = sum(lead[(i, j)] * ship.loc[i, j] for i, j in allowed)
    avg_lead = weighted_lead / float(D.units.sum())
    total = float(fixed_total + variable_total)
    return {
        "status": status, "ship": ship, "opened": opened,
        "fixed": float(fixed_total), "variable": float(variable_total),
        "total": total, "utilisation": utilisation,
        "avg_lead_days": float(avg_lead), "allowed_lanes": len(allowed),
        "n_vars": len(model.variables()), "n_constraints": len(model.constraints),
        "demand": D, "facilities": F,
    }
