from __future__ import annotations
import io
import numpy as np
import pandas as pd

R_EARTH = 6371.0
REQUIRED = {
    "orders": "olist_orders_dataset.csv",
    "items": "olist_order_items_dataset.csv",
    "customers": "olist_customers_dataset.csv",
    "geolocation": "olist_geolocation_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
}

def haversine(lat1, lng1, lat2, lng2):
    lat1, lng1, lat2, lng2 = map(np.radians, [lat1, lng1, lat2, lng2])
    a = (np.sin((lat2-lat1)/2)**2
         + np.cos(lat1)*np.cos(lat2)*np.sin((lng2-lng1)/2)**2)
    return 2 * R_EARTH * np.arcsin(np.sqrt(np.clip(a, 0, 1)))

def read_uploaded_csvs(uploaded):
    """Read upload bytes keyed by canonical Olist filename."""
    missing = [name for name in REQUIRED.values() if name not in uploaded]
    if missing:
        raise ValueError("Missing required files: " + ", ".join(missing))
    frames = {}
    for key, filename in REQUIRED.items():
        source = uploaded[filename]
        if isinstance(source, (bytes, bytearray)):
            source = io.BytesIO(source)
        frames[key] = pd.read_csv(source)
    required_columns = {
        "orders": {"order_id", "customer_id", "order_status", "order_purchase_timestamp"},
        "items": {"order_id", "order_item_id", "seller_id", "freight_value"},
        "customers": {"customer_id", "customer_zip_code_prefix", "customer_city", "customer_state"},
        "geolocation": {"geolocation_zip_code_prefix", "geolocation_lat", "geolocation_lng"},
        "sellers": {"seller_id", "seller_zip_code_prefix"},
    }
    for key, columns in required_columns.items():
        missing_columns = columns - set(frames[key].columns)
        if missing_columns:
            raise ValueError(f"{REQUIRED[key]} is missing columns: {sorted(missing_columns)}")
    frames["orders"]["order_purchase_timestamp"] = pd.to_datetime(
        frames["orders"]["order_purchase_timestamp"], errors="coerce"
    )
    return frames

def build_inputs(frames, month="2018-08", n_candidates=10,
                 handling_days=1.0, effective_km_per_day=500.0,
                 fixed_cost_scale=1.0, capacity_scale=1.0,
                 freight_rate_override=None):
    orders = frames["orders"].copy()
    items = frames["items"].copy()
    customers = frames["customers"].copy()
    geo = frames["geolocation"].copy()
    sellers = frames["sellers"].copy()

    geo = geo[
        geo["geolocation_lat"].between(-34, 6)
        & geo["geolocation_lng"].between(-74, -34)
    ].copy()
    geo_agg = (geo.groupby("geolocation_zip_code_prefix")
        .agg(latitude=("geolocation_lat", "mean"),
             longitude=("geolocation_lng", "mean"))
        .reset_index())

    month_orders = orders[
        (orders.order_purchase_timestamp.dt.to_period("M").astype(str) == month)
        & (orders.order_status == "delivered")
    ].copy()
    if month_orders.empty:
        raise ValueError(f"No delivered orders found for {month}. Choose a month with data.")

    combined = (month_orders.merge(items, on="order_id", how="inner")
        .merge(customers, on="customer_id", how="inner")
        .merge(geo_agg, left_on="customer_zip_code_prefix",
               right_on="geolocation_zip_code_prefix", how="left"))
    missing_geo_rows = int(combined.latitude.isna().sum())
    z = combined.dropna(subset=["latitude", "longitude"]).copy()
    if z.empty:
        raise ValueError("No customer records have usable coordinates after joining geolocation.")

    demand = (z.groupby(["customer_city", "customer_state"], dropna=False)
        .agg(units=("order_item_id", "count"),
             lat=("latitude", "mean"),
             lng=("longitude", "mean"),
             orders=("order_id", "nunique"))
        .reset_index())
    demand["zone"] = (
        demand.customer_city.astype(str).str.strip().str.title()
        + " (" + demand.customer_state.astype(str) + ")"
    )
    demand = demand[["zone", "customer_city", "customer_state", "units", "orders", "lat", "lng"]]
    demand = demand.sort_values("units", ascending=False).reset_index(drop=True)
    if demand.zone.duplicated().any():
        raise ValueError("City/state labels are not unique after normalization; inspect source labels.")

    city = (z.groupby(["customer_city", "customer_state"])
        .agg(units=("order_item_id", "count"),
             lat=("latitude", "mean"), lng=("longitude", "mean"))
        .reset_index().sort_values("units", ascending=False).reset_index(drop=True))
    n_candidates = int(max(1, min(n_candidates, len(city))))
    chosen = [0]
    while len(chosen) < n_candidates:
        best_idx, best_min = None, -1.0
        for idx in range(len(city)):
            if idx in chosen:
                continue
            r = city.iloc[idx]
            min_d = min(float(haversine(r.lat, r.lng, city.iloc[j].lat, city.iloc[j].lng))
                        for j in chosen)
            if min_d > best_min:
                best_idx, best_min = idx, min_d
        chosen.append(best_idx)
    sites_raw = city.iloc[chosen].copy().reset_index(drop=True)
    sites_raw["site"] = (
        sites_raw.customer_city.astype(str).str.strip().str.title()
        + ", " + sites_raw.customer_state.astype(str)
    )

    def facility_tier(u):
        if u >= 1000: return (6000, 5000)
        if u >= 300: return (4500, 3000)
        if u >= 100: return (3500, 2000)
        return (3000, 1500)

    facilities = sites_raw[["site", "lat", "lng", "units"]].copy()
    facilities[["fixed_cost", "capacity"]] = facilities["units"].apply(
        lambda u: pd.Series(facility_tier(u))
    )
    facilities["fixed_cost"] = facilities.fixed_cost.astype(float) * float(fixed_cost_scale)
    facilities["capacity"] = facilities.capacity.astype(float) * float(capacity_scale)
    facilities = facilities[["site", "lat", "lng", "fixed_cost", "capacity"]].reset_index(drop=True)

    seller_geo = (sellers.merge(
        geo_agg, left_on="seller_zip_code_prefix",
        right_on="geolocation_zip_code_prefix", how="left"
    ).rename(columns={"latitude": "seller_lat", "longitude": "seller_lng"}))
    freight_obs = (combined.merge(
        seller_geo[["seller_id", "seller_lat", "seller_lng"]],
        on="seller_id", how="left"
    ).dropna(subset=["latitude", "longitude", "seller_lat", "seller_lng", "freight_value"]))
    freight_obs["distance_km"] = haversine(
        freight_obs.seller_lat, freight_obs.seller_lng,
        freight_obs.latitude, freight_obs.longitude
    )
    if freight_rate_override is not None:
        rate = float(freight_rate_override)
        freight_slope, freight_intercept = rate, np.nan
    elif len(freight_obs) >= 10 and freight_obs.distance_km.nunique() >= 2:
        freight_slope, freight_intercept = np.polyfit(
            freight_obs.distance_km, freight_obs.freight_value, 1
        )
        rate = max(float(freight_slope), 0.0001)
    else:
        raise ValueError("Not enough seller-customer geolocated freight observations to estimate a rate. Supply a manual rate.")
    if not np.isfinite(rate) or rate <= 0:
        raise ValueError("Estimated freight rate is not positive. Supply a positive manual rate.")

    dist = haversine(
        facilities.lat.to_numpy()[:, None], facilities.lng.to_numpy()[:, None],
        demand.lat.to_numpy()[None, :], demand.lng.to_numpy()[None, :]
    )
    lane_rows = []
    for i, f in facilities.iterrows():
        for j, d in demand.iterrows():
            km = float(dist[i, j])
            lane_rows.append({
                "site": f.site, "zone": d.zone, "distance_km": km,
                "unit_cost": km * rate,
                "lead_time_days": float(handling_days) + km / float(effective_km_per_day)
            })
    lanes = pd.DataFrame(lane_rows)

    metadata = {
        "month": month,
        "delivered_orders": int(month_orders.order_id.nunique()),
        "order_item_rows_before_geo_drop": int(len(combined)),
        "missing_customer_geo_rows": missing_geo_rows,
        "demand_units_retained": int(len(z)),
        "demand_zones": int(len(demand)),
        "candidate_sites": int(len(facilities)),
        "freight_observations": int(len(freight_obs)),
        "freight_rate": float(rate),
        "freight_regression_slope": float(freight_slope),
        "freight_regression_intercept": float(freight_intercept) if np.isfinite(freight_intercept) else None,
        "freight_distance_correlation": float(freight_obs.distance_km.corr(freight_obs.freight_value))
            if len(freight_obs) > 1 else None,
        "handling_days": float(handling_days),
        "effective_km_per_day": float(effective_km_per_day),
    }
    return demand, facilities, lanes, metadata, geo_agg
