"""Streamlit dashboard for Karachi homebuyers."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from housing_service import (
    DEFAULT_DB_PATH,
    find_similar_homes,
    query_all_listings,
    query_area_summary,
    query_empty_areas,
    run_housing_etl,
)

st.set_page_config(page_title="Karachi Home Finder", page_icon="🏠", layout="wide")
st.title("🏠 Karachi Home Finder")
st.write("Explore cleaned property listings and find homes closest to your requirements.")

if not DEFAULT_DB_PATH.exists():
    with st.spinner("Preparing the cleaned housing database..."):
        run_housing_etl()

homes = query_all_listings()
if homes.empty:
    st.error("No cleaned listings are available. Check the raw CSV files.")
    st.stop()

st.header("Find homes matching your needs")
with st.form("home_search"):
    col1, col2, col3 = st.columns(3)
    with col1:
        bedrooms = st.selectbox("Bedrooms", [2, 3, 4, 5], index=1)
    with col2:
        sqft = st.number_input(
            "Desired area (Sq Ft)", min_value=500, max_value=10000,
            value=1800, step=50
        )
    with col3:
        budget = st.number_input(
            "Maximum budget (PKR Crore)", min_value=0.1, max_value=100.0,
            value=4.0, step=0.1
        )
    top_n = st.slider("Homes to show", min_value=1, max_value=10, value=5)
    submitted = st.form_submit_button("Find closest homes", type="primary")

if submitted:
    matches = find_similar_homes(
        target_bedrooms=bedrooms,
        target_sqft=sqft,
        target_budget=budget,
        top_n=top_n,
    )
    st.subheader("Closest matching homes")
    st.caption("Match percentage is based on scaled similarity across bedrooms, area, and price; it is not a guarantee or property recommendation.")
    display_cols = [
        "listing_id", "title", "area_name", "bedrooms", "sqft",
        "price_crore", "match_pct"
    ]
    st.dataframe(matches[display_cols], use_container_width=True, hide_index=True)
    st.bar_chart(matches.set_index("listing_id")["match_pct"], y_label="Match (%)")

st.divider()
st.header("Neighborhood and market insights")

area_medians = homes.groupby("area_name", as_index=False)["price_crore"].median()
area_medians = area_medians.sort_values("price_crore", ascending=False)
fig1, ax1 = plt.subplots(figsize=(9, 4))
bars1 = ax1.bar(area_medians["area_name"], area_medians["price_crore"])
ax1.set_title("Median property price by neighborhood")
ax1.set_ylabel("Median price (PKR Crore)")
ax1.set_xlabel("Neighborhood")
ax1.set_ylim(bottom=0)
ax1.tick_params(axis="x", rotation=25)
ax1.bar_label(bars1, fmt="%.2f", padding=3)
fig1.tight_layout()
st.pyplot(fig1)
plt.close(fig1)
st.caption("How to read: Each bar shows the middle property price in that neighborhood. Taller bars indicate higher typical asking prices.")

bedroom_medians = homes.groupby("bedrooms", as_index=False)["price_crore"].median()
bedroom_order = [2, 3, 4, 5]
bedroom_medians = bedroom_medians.set_index("bedrooms").reindex(bedroom_order).dropna().reset_index()
fig2, ax2 = plt.subplots(figsize=(7, 4))
bars2 = ax2.bar(bedroom_medians["bedrooms"].astype(int).astype(str) + " Bed",
                bedroom_medians["price_crore"])
ax2.set_title("Median property price by bedroom count")
ax2.set_ylabel("Median price (PKR Crore)")
ax2.set_xlabel("Bedrooms")
ax2.set_ylim(bottom=0)
ax2.bar_label(bars2, fmt="%.2f", padding=3)
fig2.tight_layout()
st.pyplot(fig2)
plt.close(fig2)
st.caption("How to read: Compare the typical median price for 2-, 3-, 4-, and 5-bedroom homes. This helps show how prices change with bedroom count.")

fig3, ax3 = plt.subplots(figsize=(9, 5))
for area_name, group in homes.groupby("area_name"):
    ax3.scatter(group["sqft"], group["price_crore"], label=area_name, alpha=0.8)
ax3.set_title("Property size versus price")
ax3.set_xlabel("Area (Sq Ft)")
ax3.set_ylabel("Price (PKR Crore)")
ax3.legend(title="Neighborhood")
ax3.set_ylim(bottom=0)
fig3.tight_layout()
st.pyplot(fig3)
plt.close(fig3)
st.caption("How to read: Each dot is one home. Dots farther right are larger; dots higher up cost more. Colors identify neighborhoods.")

st.subheader("Neighborhoods with zero listings")
empty_areas = query_empty_areas()
if empty_areas.empty:
    st.success("Every neighborhood currently has at least one listing.")
else:
    st.dataframe(empty_areas, use_container_width=True, hide_index=True)
    st.caption("These neighborhoods exist in the area reference table but have no matching cleaned property listings.")

st.subheader("All cleaned listings")
st.dataframe(homes, use_container_width=True, hide_index=True)
