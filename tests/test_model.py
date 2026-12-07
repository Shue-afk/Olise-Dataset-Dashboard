import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import pandas as pd
from engine.model import solve_network

def test_small_network_solves():
    demand = pd.DataFrame([
        {"zone":"A","units":10,"lat":0.0,"lng":0.0},
        {"zone":"B","units":8,"lat":1.0,"lng":1.0},
    ])
    facilities = pd.DataFrame([
        {"site":"X","lat":0.0,"lng":0.0,"fixed_cost":10,"capacity":20},
        {"site":"Y","lat":1.0,"lng":1.0,"fixed_cost":10,"capacity":20},
    ])
    lanes = pd.DataFrame([
        {"site":"X","zone":"A","unit_cost":1.0,"lead_time_days":1.0},
        {"site":"X","zone":"B","unit_cost":5.0,"lead_time_days":5.0},
        {"site":"Y","zone":"A","unit_cost":5.0,"lead_time_days":5.0},
        {"site":"Y","zone":"B","unit_cost":1.0,"lead_time_days":1.0},
    ])
    result = solve_network(demand, facilities, lanes, max_days=6)
    assert result["status"] == "Optimal", result
    assert abs(result["ship"].sum(axis=0)["A"] - 10) < 1e-6
    assert abs(result["ship"].sum(axis=0)["B"] - 8) < 1e-6

if __name__ == "__main__":
    test_small_network_solves()
    print("Model smoke test passed.")
