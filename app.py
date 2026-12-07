from __future__ import annotations
import io, json, zipfile
from datetime import datetime
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from engine.data import REQUIRED, read_uploaded_csvs, build_inputs, haversine
from engine.model import solve_network
from engine.scenarios import solve_scenario, monte_carlo

st.set_page_config(page_title="Olist Network Design", page_icon="📦",
                   layout="wide", initial_sidebar_state="expanded")

# Enterprise styling
st.markdown("""
<style>
.block-container {padding-top: 1.3rem; padding-bottom: 2rem; max-width: 1600px;}
[data-testid="stMetric"] {background:#F4F7FB;border:1px solid #E1E8F0;padding:14px 16px;border-radius:12px;}
[data-testid="stSidebar"] {background:#101D32;}
[data-testid="stSidebar"] * {color:#EAF0F7;}
h1,h2,h3 {color:#172B4D;}
.small-note {color:#64748B;font-size:0.88rem;}
div.stButton > button {border-radius:8px;font-weight:600;}
</style>
""", unsafe_allow_html=True)

st.title("OLIST | Warehouse Network Design")
st.caption("Interactive facility-location optimization · Scenario planning · Service analysis · Stochastic risk")

# Session state
for key, default in {
    "demand": None, "facilities": None, "lanes": None, "meta": None,
    "result": None, "scenario_results": None, "mc_results": None,
    "month": "2018-08"
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

def money(v):
    return f"R$ {v:,.2f}"

def require_data():
    if st.session_state.demand is None:
        st.warning("Upload the five Olist CSV files in **Data & assumptions** to begin.")
        st.stop()

def result_row(name, res):
    return {
        "Scenario": name, "Status": res.get("status"),
        "Total cost (R$)": res.get("total", np.nan),
        "Fixed cost (R$)": res.get("fixed", np.nan),
        "Variable cost (R$)": res.get("variable", np.nan),
        "Open facilities": ", ".join(res.get("opened", [])),
        "Avg proxy lead time (days)": res.get("avg_lead_days", np.nan),
        "Reason": res.get("reason", "")
    }

# Sidebar navigation
page = st.sidebar.radio(
    "WORKSPACE",
    ["Executive overview", "Data & assumptions", "Network designer",
     "Scenario laboratory", "Service analysis", "Monte Carlo risk",
     "Reports & exports"],
    index=0
)
st.sidebar.markdown("---")
if st.session_state.demand is not None:
    st.sidebar.success("Data loaded")
    st.sidebar.caption(
        f"{len(st.session_state.demand):,} demand zones · "
        f"{len(st.session_state.facilities)} candidate sites"
    )
else:
    st.sidebar.info("Upload Olist CSVs to activate the workspace.")
st.sidebar.markdown("---")
st.sidebar.caption("Model: PuLP mixed-integer linear programming")
st.sidebar.caption("No machine-learning methods are used.")

if page == "Data & assumptions":
    st.header("Data & model assumptions")
    st.write("Upload the five original Olist CSVs. The application recreates the five-stage notebook workflow using city-state demand zones and the notebook's farthest-point candidate-site selection heuristic.")
    uploads = {}
    cols = st.columns(2)
    for idx, (key, filename) in enumerate(REQUIRED.items()):
        with cols[idx % 2]:
            f = st.file_uploader(filename, type=["csv"], key=f"upload_{key}")
            if f is not None:
                uploads[filename] = f.getvalue()
    st.markdown("#### Data preparation settings")
    c1, c2, c3 = st.columns(3)
    with c1:
        month = st.text_input("Delivered-order month (YYYY-MM)", value=st.session_state.month)
        n_candidates = st.number_input("Candidate facilities", min_value=1, max_value=50, value=10)
    with c2:
        handling_days = st.number_input("Handling days", min_value=0.0, max_value=10.0, value=1.0, step=0.25)
        km_day = st.number_input("Effective km/day (proxy)", min_value=50.0, max_value=1500.0, value=500.0, step=25.0)
    with c3:
        manual_rate = st.checkbox("Override freight-rate proxy")
        rate_value = st.number_input("Manual R$ per item-km", min_value=0.0001, value=0.0134, format="%.5f", disabled=not manual_rate)
    if st.button("Build / refresh optimization inputs", type="primary", use_container_width=True):
        if len(uploads) != 5:
            st.error("Upload all five required files before building inputs.")
        else:
            try:
                frames = read_uploaded_csvs(uploads)
                with st.spinner("Preparing demand zones, candidate facilities and lane costs..."):
                    D, F, L, meta, geo = build_inputs(
                        frames, month=month.strip(), n_candidates=int(n_candidates),
                        handling_days=float(handling_days), effective_km_per_day=float(km_day),
                        freight_rate_override=float(rate_value) if manual_rate else None
                    )
                st.session_state.demand, st.session_state.facilities = D, F
                st.session_state.lanes, st.session_state.meta = L, meta
                st.session_state.result = None
                st.session_state.scenario_results = None
                st.session_state.mc_results = None
                st.session_state.month = month.strip()
                st.success("Optimization inputs built successfully.")
            except Exception as e:
                st.exception(e)
    if st.session_state.meta:
        st.markdown("#### Data preparation diagnostics")
        meta = st.session_state.meta
        cols = st.columns(4)
        cols[0].metric("Delivered orders", f"{meta['delivered_orders']:,}")
        cols[1].metric("Demand units retained", f"{meta['demand_units_retained']:,}")
        cols[2].metric("Demand zones", f"{meta['demand_zones']:,}")
        cols[3].metric("Missing customer coordinates", f"{meta['missing_customer_geo_rows']:,}")
        st.json(meta)
        st.caption("Fixed costs and facility capacities are assumed tiers, not observed Olist warehouse facts. Freight slope is a customer-facing freight-charge proxy. Lead time is a straight-line-distance proxy, not actual delivery time.")
        with st.expander("Preview demand, facilities and lanes"):
            st.dataframe(st.session_state.demand, use_container_width=True)
            st.dataframe(st.session_state.facilities, use_container_width=True)
            st.dataframe(st.session_state.lanes.head(100), use_container_width=True)

elif page == "Executive overview":
    st.header("Executive overview")
    require_data()
    D, F, L = st.session_state.demand, st.session_state.facilities, st.session_state.lanes
    a,b,c,d = st.columns(4)
    a.metric("Monthly demand", f"{D.units.sum():,.0f}", "order-item units")
    b.metric("Demand zones", f"{len(D):,}")
    c.metric("Candidate facilities", f"{len(F)}")
    d.metric("Capacity / demand", f"{F.capacity.sum()/D.units.sum():.2f}x")
    if st.button("Optimize base network", type="primary"):
        with st.spinner("Solving facility-location MILP..."):
            st.session_state.result = solve_network(D,F,L,max_days=8.0)
    res = st.session_state.result
    if res:
        if res["status"] == "Optimal":
            x1,x2,x3,x4 = st.columns(4)
            x1.metric("Total monthly model cost", money(res["total"]))
            x2.metric("Facilities opened", str(len(res["opened"])))
            x3.metric("Fixed cost", money(res["fixed"]))
            x4.metric("Avg proxy lead time", f"{res['avg_lead_days']:.2f} days")
            st.success("Optimal solution found under the current assumptions.")
            st.write("**Open facilities:** " + " · ".join(res["opened"]))
            fig = px.scatter(D, x="lng", y="lat", size="units", color="customer_state",
                             hover_name="zone", hover_data={"units":True,"lng":False,"lat":False},
                             title="Demand geography — marker size represents demand")
            Fopen = F[F.site.isin(res["opened"])]
            fig.add_scatter(x=Fopen.lng, y=Fopen.lat, mode="markers+text",
                            text=Fopen.site, textposition="top center",
                            marker=dict(symbol="star", size=17, color="#E07A36",
                                        line=dict(width=1,color="white")),
                            name="Opened facilities")
            st.plotly_chart(fig, use_container_width=True)
            st.subheader("Facility utilization")
            st.dataframe(res["utilisation"].style.format({"units_shipped":"{:,.1f}","capacity":"{:,.0f}","utilisation_pct":"{:.1f}%"}), use_container_width=True)
            st.caption("Map points are city-state centroids; lines and distances are straight-line approximations.")
        else:
            st.error(f"{res['status']}: {res.get('reason','No solution')}")

elif page == "Network designer":
    st.header("Network designer")
    require_data()
    D, F, L = st.session_state.demand, st.session_state.facilities, st.session_state.lanes
    st.write("Edit candidate-site costs, capacities and coordinates; change individual zone demand; and optionally override individual transport lanes.")
    edited_F = st.data_editor(F, use_container_width=True, num_rows="dynamic",
        column_config={
            "site": st.column_config.TextColumn("Facility", required=True),
            "fixed_cost": st.column_config.NumberColumn("Monthly fixed cost (R$)", min_value=0.0),
            "capacity": st.column_config.NumberColumn("Monthly capacity (units)", min_value=1.0),
            "lat": st.column_config.NumberColumn("Latitude", min_value=-90.0, max_value=90.0),
            "lng": st.column_config.NumberColumn("Longitude", min_value=-180.0, max_value=180.0),
        }, key="facility_editor")
    edited_D = st.data_editor(D, use_container_width=True,
        disabled=["zone","lat","lng","customer_city","customer_state","orders"],
        column_config={"units": st.column_config.NumberColumn("Demand units", min_value=1.0)},
        key="demand_editor")
    # Regenerate the complete lane set from the current facility and demand editors.
    rate = float(st.session_state.meta["freight_rate"])
    handling = float(st.session_state.meta["handling_days"])
    speed = float(st.session_state.meta["effective_km_per_day"])
    lane_rows = []
    for _, facility in edited_F.iterrows():
        for _, zone in edited_D.iterrows():
            km = float(haversine(facility.lat, facility.lng, zone.lat, zone.lng))
            lane_rows.append({
                "site": facility.site, "zone": zone.zone,
                "distance_km": km, "unit_cost": km * rate,
                "lead_time_days": handling + km / speed
            })
    regenerated_L = pd.DataFrame(lane_rows)
    lane_editor_key = f"lane_editor_{len(edited_F)}_{len(edited_D)}_{hash(tuple(regenerated_L.distance_km.round(3).tolist()))}"
    with st.expander("Advanced: edit individual site-to-zone lanes", expanded=False):
        edited_L = st.data_editor(regenerated_L, use_container_width=True, num_rows="fixed",
            column_config={
                "site": st.column_config.TextColumn("Facility", disabled=True),
                "zone": st.column_config.TextColumn("Demand zone", disabled=True),
                "distance_km": st.column_config.NumberColumn("Distance (km)", min_value=0.0),
                "unit_cost": st.column_config.NumberColumn("Unit transport cost (R$)", min_value=0.0),
                "lead_time_days": st.column_config.NumberColumn("Proxy lead time (days)", min_value=0.0),
            }, key=lane_editor_key)
    c1,c2,c3 = st.columns(3)
    with c1:
        max_days = st.number_input("Maximum proxy lead time (days)", 1.0, 30.0, 8.0, 0.5)
        min_open = st.number_input("Minimum open facilities", 1, max(1,len(edited_F)), 1)
    with c2:
        max_open = st.number_input("Maximum open facilities (0 = no limit)", 0, max(1,len(edited_F)), 0)
        forced = st.multiselect("Force facilities open", edited_F.site.tolist())
    with c3:
        closed = st.multiselect("Close facilities", edited_F.site.tolist())
        rate_mult = st.slider("Additional freight multiplier", 0.25, 3.0, 1.0, 0.05)
    if st.button("Solve edited network", type="primary", use_container_width=True):
        if set(forced) & set(closed):
            st.error("A facility cannot be both forced open and closed.")
        elif edited_F.site.duplicated().any():
            st.error("Facility names must be unique.")
        else:
            with st.spinner("Solving edited network..."):
                result = solve_network(
                    edited_D, edited_F, edited_L, max_days=max_days,
                    min_open=int(min_open),
                    max_open=None if int(max_open)==0 else int(max_open),
                    forced_open_sites=forced, closed_sites=closed,
                    rate_multiplier=rate_mult
                )
            st.session_state.result = result
            if result["status"] == "Optimal":
                st.success(f"Optimal network cost: {money(result['total'])}")
                st.write("Open sites:", ", ".join(result["opened"]))
                st.dataframe(result["utilisation"], use_container_width=True)
                st.session_state.facilities = edited_F.copy()
                st.session_state.demand = edited_D.copy()
                st.session_state.lanes = edited_L.copy()
            else:
                st.error(f"{result['status']}: {result.get('reason')}")
                if result.get("uncovered"):
                    st.write("Uncovered zones:", result["uncovered"])

elif page == "Scenario laboratory":
    st.header("Scenario laboratory")
    require_data()
    D,F,L = st.session_state.demand, st.session_state.facilities, st.session_state.lanes
    st.write("Build a scenario by combining assumptions. Each run invokes the same PuLP optimization model.")
    with st.form("scenario_builder"):
        name = st.text_input("Scenario name", "Custom scenario")
        c1,c2,c3 = st.columns(3)
        with c1:
            demand_mult = st.slider("Demand multiplier",0.5,2.5,1.0,0.05)
            freight_mult = st.slider("Freight multiplier",0.25,3.0,1.0,0.05)
            fixed_mult = st.slider("Fixed-cost multiplier",0.25,3.0,1.0,0.05)
        with c2:
            capacity_mult = st.slider("Capacity multiplier",0.25,2.0,1.0,0.05)
            max_days = st.slider("Maximum proxy lead time (days)",1.0,30.0,8.0,0.5)
            min_open = st.number_input("Minimum facilities",1,len(F),1)
        with c3:
            max_open = st.number_input("Maximum facilities (0 = no limit)",0,len(F),0)
            closed = st.multiselect("Facility closures",F.site.tolist())
            forced = st.multiselect("Mandatory open facilities",F.site.tolist())
        submitted = st.form_submit_button("Run scenario", type="primary", use_container_width=True)
    if submitted:
        params = dict(demand_multiplier=demand_mult,rate_multiplier=freight_mult,
                      fixed_multiplier=fixed_mult,capacity_multiplier=capacity_mult,
                      max_days=max_days,min_open=int(min_open),
                      max_open=None if int(max_open)==0 else int(max_open),
                      closed_sites=closed,forced_open_sites=forced)
        if set(closed)&set(forced):
            st.error("A facility cannot be both closed and mandatory-open.")
        else:
            with st.spinner("Solving scenario..."):
                res = solve_scenario(D,F,L,params)
            row = result_row(name,res)
            if st.session_state.scenario_results is None:
                st.session_state.scenario_results = []
            st.session_state.scenario_results.append(row)
            st.session_state.result = res
            if res["status"] == "Optimal":
                st.success(f"{name}: {money(res['total'])}")
                st.write("Open facilities:", ", ".join(res["opened"]))
                st.dataframe(res["utilisation"], use_container_width=True)
            else:
                st.error(f"{res['status']}: {res.get('reason')}")
    st.markdown("#### Standard benchmark scenarios")
    if st.button("Run standard scenario suite"):
        definitions = [
            ("Base case", {}),
            ("Demand +20%", {"demand_multiplier":1.2}),
            ("Freight +20%", {"rate_multiplier":1.2}),
            ("Fixed cost +20%", {"fixed_multiplier":1.2}),
            ("Capacity -20%", {"capacity_multiplier":0.8}),
            ("Service 5 days", {"max_days":5.0}),
            ("Demand +20%, capacity -20%", {"demand_multiplier":1.2,"capacity_multiplier":0.8}),
        ]
        out=[]
        with st.spinner("Solving scenario suite..."):
            for label, params in definitions:
                p={"max_days":8.0, **params}
                r=solve_scenario(D,F,L,p)
                out.append(result_row(label,r))
        st.session_state.scenario_results = out
    if st.session_state.scenario_results:
        df=pd.DataFrame(st.session_state.scenario_results)
        if "Base case" in df.Scenario.values:
            base=df.loc[df.Scenario=="Base case","Total cost (R$)"].iloc[0]
            df["Cost change vs base (%)"]=(df["Total cost (R$)"]/base-1)*100 if pd.notna(base) and base else np.nan
        st.dataframe(df, use_container_width=True)
        valid=df[df.Status=="Optimal"]
        if not valid.empty:
            st.plotly_chart(px.bar(valid,x="Scenario",y="Total cost (R$)",color="Scenario",
                                   title="Scenario cost comparison"),use_container_width=True)
        st.download_button("Download scenario comparison CSV",df.to_csv(index=False).encode(),
                           "scenario_comparison.csv","text/csv")

elif page == "Service analysis":
    st.header("Service-level and lead-time analysis")
    require_data()
    D,F,L=st.session_state.demand,st.session_state.facilities,st.session_state.lanes
    c1,c2=st.columns(2)
    with c1:
        days=st.slider("Maximum proxy lead-time threshold (days)",1.0,30.0,8.0,0.5)
    with c2:
        kmday=st.slider("Effective travel speed (km/day proxy)",100,1200,500,25)
    # Recalculate proxy lead times from lane distance for the selected speed, keeping handling 1 day.
    L2=L.copy()
    L2["lead_time_days"]=1.0+L2.distance_km/kmday
    rows=[]
    for threshold in np.arange(1,30.1,1):
        eligible=L2[L2.lead_time_days<=threshold]
        covered=eligible.zone.nunique()
        rows.append({"Max proxy days":threshold,"Zones covered":covered,
                     "Coverage (%)":100*covered/len(D)})
    cov=pd.DataFrame(rows)
    st.plotly_chart(px.line(cov,x="Max proxy days",y="Coverage (%)",markers=True,
                            title="Demand-zone coverage versus service threshold"),use_container_width=True)
    eligible=L2[L2.lead_time_days<=days]
    zone_coverage=(eligible.groupby("zone").size().rename("Eligible facilities")
                   .reindex(D.zone,fill_value=0).reset_index())
    zone_coverage=zone_coverage.merge(D[["zone","units"]],on="zone")
    zone_coverage["Coverage status"]=np.where(zone_coverage["Eligible facilities"]>0,"Covered","Uncovered")
    st.metric("Zones covered",f"{(zone_coverage['Eligible facilities']>0).sum()} / {len(D)}")
    st.dataframe(zone_coverage.sort_values(["Coverage status","units"],ascending=[True,False]),
                 use_container_width=True)
    if st.button("Optimize at selected service threshold",type="primary"):
        res=solve_network(D,F,L2,max_days=float(days))
        st.session_state.result=res
        if res["status"]=="Optimal":
            st.success(f"Feasible network: {money(res['total'])}; weighted proxy lead time {res['avg_lead_days']:.2f} days")
            st.write("Opened:",", ".join(res["opened"]))
        else:
            st.error(f"{res['status']}: {res.get('reason')}")
            if res.get("uncovered"): st.write("Uncovered zones:",res["uncovered"])

elif page == "Monte Carlo risk":
    st.header("Stochastic network risk")
    require_data()
    D,F,L=st.session_state.demand,st.session_state.facilities,st.session_state.lanes
    with st.form("mc_form"):
        c1,c2,c3=st.columns(3)
        with c1:
            n=st.slider("Simulation runs",10,250,30,10)
            cv=st.slider("Demand uncertainty (CV)",0.0,0.8,0.2,0.05)
        with c2:
            distribution=st.selectbox("Demand distribution",["Lognormal","Normal (truncated at zero)","Uniform"])
            rate_cv=st.slider("Freight-rate uncertainty (CV)",0.0,0.5,0.0,0.05)
        with c3:
            cap_cv=st.slider("Capacity uncertainty (CV)",0.0,0.5,0.0,0.05)
            max_days=st.slider("Service limit (proxy days)",1.0,30.0,8.0,0.5)
        seed=st.number_input("Random seed",0,1000000,42)
        run=st.form_submit_button("Run Monte Carlo simulations",type="primary",use_container_width=True)
    if run:
        with st.spinner(f"Solving {n} optimization runs. This may take several minutes..."):
            st.session_state.mc_results=monte_carlo(
                D,F,L,n_sims=n,cv=cv,seed=int(seed),distribution=distribution,
                max_days=max_days,rate_cv=rate_cv,capacity_cv=cap_cv)
    if st.session_state.mc_results is not None:
        mc=st.session_state.mc_results
        feasible=mc[mc.status=="Optimal"]
        st.metric("Feasible / optimal simulations",f"{len(feasible)} / {len(mc)}",
                  f"{100*len(feasible)/len(mc):.1f}% feasibility")
        if not feasible.empty:
            a,b,c=st.columns(3)
            a.metric("Median cost",money(feasible.total_cost.median()))
            b.metric("5th percentile",money(feasible.total_cost.quantile(.05)))
            c.metric("95th percentile",money(feasible.total_cost.quantile(.95)))
            st.plotly_chart(px.histogram(feasible,x="total_cost",nbins=20,
                title="Distribution of optimized network cost (R$)"),use_container_width=True)
            freq=feasible.open_sites.str.split(", ").explode().value_counts().rename_axis("Facility").reset_index(name="Runs opened")
            st.plotly_chart(px.bar(freq,x="Facility",y="Runs opened",
                title="Facility opening frequency"),use_container_width=True)
        st.dataframe(mc,use_container_width=True)
        st.download_button("Download Monte Carlo results",mc.to_csv(index=False).encode(),
                           "monte_carlo_results.csv","text/csv")

elif page == "Reports & exports":
    st.header("Reports & exports")
    require_data()
    D,F,L=st.session_state.demand,st.session_state.facilities,st.session_state.lanes
    st.write("Download model inputs and any available optimization outputs.")
    if st.session_state.result and st.session_state.result.get("status")=="Optimal":
        res=st.session_state.result
        st.subheader("Latest optimization result")
        st.metric("Total modelled cost",money(res["total"]))
        st.download_button("Download shipment allocation",res["ship"].to_csv().encode(),
                           "shipment_allocation.csv","text/csv")
        st.download_button("Download facility utilization",res["utilisation"].to_csv().encode(),
                           "facility_utilisation.csv","text/csv")
    export_items={
        "demand_zones.csv":D,
        "candidate_facilities.csv":F,
        "lane_costs_and_leadtime.csv":L
    }
    if st.session_state.scenario_results:
        export_items["scenario_comparison.csv"]=pd.DataFrame(st.session_state.scenario_results)
    if st.session_state.mc_results is not None:
        export_items["monte_carlo_results.csv"]=st.session_state.mc_results
    if st.button("Prepare complete results ZIP",type="primary"):
        buf=io.BytesIO()
        with zipfile.ZipFile(buf,"w",zipfile.ZIP_DEFLATED) as zf:
            for filename,df in export_items.items():
                zf.writestr(filename,df.to_csv(index=False))
            zf.writestr("model_metadata.json",json.dumps(st.session_state.meta,indent=2))
            if st.session_state.result:
                res=st.session_state.result
                summary={k:res.get(k) for k in ["status","opened","fixed","variable","total","avg_lead_days","reason"]}
                zf.writestr("optimization_summary.json",json.dumps(summary,indent=2,default=str))
        st.download_button("Download project results ZIP",buf.getvalue(),
                           "olist_network_design_results.zip","application/zip")
    st.caption("The exported results reflect the currently loaded dataset and latest runs. Keep the assumptions and limitations with any submitted report.")

st.markdown("---")
st.markdown('<p class="small-note">Decision-support prototype. Freight charges, facility costs/capacities and lead-time assumptions are proxies. Validate road distances, actual tariffs, rents, handling costs and demand seasonality before operational use.</p>',unsafe_allow_html=True)
