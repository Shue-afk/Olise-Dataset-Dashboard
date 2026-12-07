# Notebook-to-dashboard method mapping

This dashboard is a separate application built from the supplied `Olist_Network_Design_5_Stages_Optimized.ipynb`.

| Notebook stage | Dashboard implementation |
|---|---|
| Stage 1 — Data collection and demand zones | `engine/data.py`: delivered orders for the selected month; postal-prefix geolocation aggregation; city-state demand nodes; no ML/clustering |
| Stage 2 — Optimization inputs | `engine/data.py`: demand-first/farthest-point candidate site selection; assumed fixed-cost/capacity tiers; freight-rate regression proxy; Haversine lane distances; lead-time proxy |
| Stage 3 — Formulate, solve and benchmark | `engine/model.py`: binary facility-opening variables, continuous shipment quantities, demand balance, facility capacity, fixed + variable cost, service eligibility |
| Stage 4 — Deterministic scenarios | Scenario laboratory: combine demand, freight, fixed-cost, capacity, service, facility closure/opening and facility-count settings |
| Stage 5 — Stochastic scenarios | `engine/scenarios.py`: Monte Carlo demand shocks with selectable distributions and optional freight/capacity uncertainty |

## Important differences and extensions

- The web app does not execute the notebook itself. It reuses and modularizes its data-preparation and optimization logic so the app can run independently of a Colab session.
- The web app supports editable candidate facility rows and editable site-to-zone lane costs and lead-time assumptions.
- The app does not include an emissions objective because the notebook does not provide a defensible emissions factor.
- The notebook's single-facility benchmark is not reproduced as an automatic dashboard KPI. The dashboard focuses on the service-constrained network and user-defined scenario comparisons; a like-for-like benchmark can be added once the project specifies the intended service and capacity rules.
- Model assumptions remain proxies. Freight charges are not warehouse transport tariffs; straight-line distance is not road distance; proxy lead time is not actual delivery performance.
