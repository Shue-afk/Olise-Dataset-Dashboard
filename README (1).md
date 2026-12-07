# Olist Warehouse Network Design Dashboard

Standalone enterprise-style Streamlit application based on the five-stage Olist Google Colab notebook.

## What it includes

- Upload and process the five Olist CSV files.
- Stage 1: delivered monthly demand aggregated by customer city + state; no ML or clustering.
- Stage 2: candidate-site selection using the notebook's demand-first, farthest-point geographic coverage heuristic; lane distances, freight proxy, and lead-time proxy.
- Stage 3: PuLP/CBC mixed-integer facility-location optimization, capacity constraints, demand fulfilment, fixed and variable cost, facility-count constraints, mandatory/closed sites.
- Stage 4: custom scenario builder and standard scenario comparison.
- Stage 5: Monte Carlo demand, optional freight and capacity uncertainty.
- Interactive Plotly maps and charts; CSV and ZIP exports.

## Run locally

Python 3.10+ is recommended.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

The browser will open the dashboard. Upload these five original files in **Data & assumptions**:

- `olist_orders_dataset.csv`
- `olist_order_items_dataset.csv`
- `olist_customers_dataset.csv`
- `olist_geolocation_dataset.csv`
- `olist_sellers_dataset.csv`

Choose a delivered-order month (default `2018-08`) and build the inputs.

## Deploy online with Streamlit Community Cloud

1. Create a GitHub repository and upload the contents of this project folder (not the ZIP file itself).
2. Go to https://share.streamlit.io/ and sign in with GitHub.
3. Select **Create app**, choose the repository, branch, and `app.py`.
4. Deploy. The app URL will be hosted by Streamlit.
5. Upload the five Olist CSV files through the dashboard after it starts.

No CSV data is bundled in this project. This keeps the repository small and avoids republishing the Olist dataset. The app processes uploads in memory; it does not permanently store the uploaded files.

### Important online deployment note

Streamlit Community Cloud runs the app on a hosted server. The app is not a static HTML page: the Python/PuLP solver executes on the server when a user clicks a solve button. A running app may restart or sleep depending on hosting policy; session data and uploaded data may need to be reloaded after a restart.

## Model interpretation and assumptions

The application preserves the core notebook method:

- City-state demand nodes using order-item counts.
- Geolocation rows averaged by postal prefix before joining.
- Candidate facilities chosen by highest-demand city first, then farthest-point coverage.
- Facility fixed costs and capacities use the notebook's assumed tiers.
- Freight rate is estimated from a linear fit of customer-facing freight charge against seller-to-customer Haversine distance, unless manually overridden.
- Lane cost = straight-line distance × freight-rate proxy.
- Lead-time proxy = handling days + straight-line distance / effective km per day.
- PuLP solves a binary facility opening / continuous shipment allocation model.

These are modelling assumptions, not measured facts about Olist's real warehouse network. The freight proxy is not a verified warehouse tariff. Haversine distance is not road distance. The lead-time measure is not actual promised or achieved delivery time. A single month is not an annual forecast. Monte Carlo distributions and volatility are user assumptions.

## Recommended demo flow

1. Upload files and build inputs.
2. Open **Executive overview** and solve the base network.
3. Open **Network designer**, change capacity or force/close a site and solve.
4. Open **Scenario laboratory**, run the standard suite and then a custom combination.
5. Open **Service analysis**, adjust proxy service threshold and inspect uncovered zones.
6. Open **Monte Carlo risk**, run 30–100 simulations.
7. Download the result ZIP from **Reports & exports**.

## Troubleshooting

- If CBC cannot be found, reinstall PuLP (`pip install --upgrade pulp`). PuLP 2.8+ normally includes a CBC executable for common platforms; otherwise configure an available solver.
- If no delivered orders exist for a selected month, choose a month with delivered orders.
- If freight regression cannot be estimated due to missing seller/customer coordinates, use the manual freight-rate override.
- If the service threshold makes zones unreachable, increase the proxy days or inspect candidate coverage.
- Large numbers of zones and candidates increase MILP solve time. Start with the notebook's 10 candidate facilities.

## Project structure

```text
olist_network_dashboard/
├── app.py
├── engine/
│   ├── __init__.py
│   ├── data.py
│   ├── model.py
│   └── scenarios.py
├── tests/
│   └── test_model.py
├── requirements.txt
└── README.md
```
