# Olist Warehouse Network Design Dashboard

A standalone, enterprise-style Streamlit application based on the supplied five-stage Olist warehouse network design notebook. The dashboard is independent of Google Colab and runs its Python optimization model on the Streamlit host.

## Features

- Upload and process the five Olist CSV files in the app.
- **Stage 1:** delivered monthly demand aggregated by customer city and state.
- **Stage 2:** candidate-site selection using the notebook's demand-first, farthest-point geographic coverage heuristic; lane freight and lead-time proxies.
- **Stage 3:** PuLP/CBC mixed-integer facility-location optimization with demand balance, capacity, fixed and variable costs, facility-count bounds, forced/closed sites, and service eligibility.
- **Stage 4:** custom scenario builder and standard scenario comparison.
- **Stage 5:** Monte Carlo demand shocks with optional freight-rate and capacity uncertainty.
- Interactive Plotly maps and charts, plus CSV and ZIP exports.

## Run locally

Python 3.10+ is recommended.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

In **Data & assumptions**, upload these five files:

- `olist_orders_dataset.csv`
- `olist_order_items_dataset.csv`
- `olist_customers_dataset.csv`
- `olist_geolocation_dataset.csv`
- `olist_sellers_dataset.csv`

Choose a delivered-order month (default `2018-08`) and build the inputs.

## Deploy on Streamlit Community Cloud

1. Push the contents of this repository to GitHub.
2. Go to <https://share.streamlit.io/> and sign in with GitHub.
3. Choose **Create app**, select this repository and the `main` branch.
4. Set **Main file path** to `app.py` and deploy.
5. Upload the five Olist CSV files through the dashboard once it starts.

The CSV dataset is not bundled in the repository. Files uploaded through the dashboard are processed in memory; the application does not persist the original uploads. Streamlit sessions can restart or sleep under hosting policies, in which case the files may need to be uploaded again. The optimization solver executes on the hosted server when a solve action is triggered.

## Model method and assumptions

The dashboard modularizes the notebook's logic rather than executing the notebook itself:

- Geolocation records are averaged by postal-code prefix before customer coordinates are joined.
- Demand is based on delivered orders in the selected month and order-item counts, grouped by customer city and state.
- Candidate facilities are selected by highest-demand city first, then farthest-point geographic coverage.
- Facility fixed costs and capacities use assumed tiers, not observed warehouse data.
- The freight-rate slope is estimated from customer-facing freight charges against seller-to-customer Haversine distance, unless manually overridden.
- Lane cost is straight-line distance multiplied by the freight-rate proxy.
- Lead-time proxy is handling days plus straight-line distance divided by effective km per day.
- PuLP solves a binary facility-opening and continuous shipment-allocation model.

**Interpret results cautiously.** Customer freight charges are not verified warehouse tariffs. Haversine distance is not road distance. Proxy lead time is not actual delivery performance. Assumed facility costs and capacities are not observed Olist facts. One selected month is not an annual forecast. Monte Carlo distributions and uncertainty levels are scenario assumptions.

## Suggested walkthrough

1. Upload data and build the optimization inputs.
2. Solve the base case in **Executive overview**.
3. Edit sites, demand or individual lanes in **Network designer**.
4. Compare scenarios in **Scenario laboratory**.
5. Inspect threshold-based demand-zone coverage in **Service analysis**.
6. Run demand/cost/capacity uncertainty in **Monte Carlo risk**.
7. Download inputs and results in **Reports & exports**.

## Troubleshooting

- If the solver cannot find CBC, reinstall dependencies with `pip install --upgrade pulp`.
- If a selected month has no delivered orders, choose a month with delivered orders.
- If there are too few geolocated seller-customer observations to fit freight rate, use the manual freight-rate override.
- If a service threshold leaves zones unreachable, increase the proxy days or review candidate-site coverage.
- Large numbers of zones and candidates increase MILP solve time. Start with 10 candidate sites.

## Project structure

```text
.
├── app.py
├── engine/
│   ├── __init__.py
│   ├── data.py
│   ├── model.py
│   └── scenarios.py
├── tests/
│   └── test_model.py
├── .streamlit/
│   └── config.toml
├── requirements.txt
├── NOTEBOOK_METHOD_MAPPING.md
└── README.md
```
