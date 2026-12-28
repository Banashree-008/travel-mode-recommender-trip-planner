# -*- coding: utf-8 -*-
"""
Created on Thu Sep 05 12:49:13 2026

@author: Banashree G Jois
"""

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

np.random.seed(42)

# ==========================================================
# PAGE CONFIG + CUSTOM CSS (colors, cards, fonts)
# ==========================================================
st.set_page_config(page_title="Travel Mode Recommender", page_icon="🧭", layout="wide")

st.markdown("""
<style>
.main { background: linear-gradient(180deg,#fdf6f0 0%, #f4faff 100%); }
.big-title {
    font-size: 42px; font-weight: 800;
    background: -webkit-linear-gradient(45deg,#ff5f6d,#ffc371,#36d1dc,#5b86e5);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    text-align: center; padding-bottom: 0px;
}
.subtitle { text-align:center; color:#555; font-size:17px; margin-bottom:25px;}
.place-card {
    background: white; border-radius: 14px; padding: 14px 18px;
    margin-bottom: 10px; box-shadow: 0 2px 8px rgba(0,0,0,0.08);
    border-left: 6px solid #5b86e5;
}
.stat-card {
    border-radius: 14px; padding: 16px; text-align:center; color:white;
    font-weight:600; box-shadow: 0 2px 8px rgba(0,0,0,0.12);
}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="big-title">🧭 Travel Mode Recommender & Trip Planner</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Tell us where you\'re going — we\'ll plan the days, '
            'pick your food, and predict the best way to get there 🚆✈️🚗</div>', unsafe_allow_html=True)

CATEGORY_ICON = {
    "Beach": "🏖️", "Historical": "🏛️", "Nature": "🌿",
    "Shopping": "🛍️", "Leisure": "🌅"
}
MODE_ICON = {"Flight": "✈️", "Train": "🚆", "Bus": "🚌", "Car": "🚗"}

# ==========================================================
# 1. BUILD + TRAIN MODEL (cached so it trains only once)
# ==========================================================
@st.cache_resource
def train_model():
    n = 600
    distance = np.random.randint(20, 2500, n)
    budget = np.random.randint(1000, 50000, n)
    days = np.random.randint(1, 15, n)
    travelers = np.random.randint(1, 6, n)

    modes = []
    for d, b in zip(distance, budget):
        budget_per_km = b / (d + 1)
        if d < 150:
            mode = "Car" if budget_per_km > 25 else "Bus"
        elif d < 600:
            mode = "Bus" if budget_per_km < 8 else "Train"
        else:
            mode = "Flight" if budget_per_km > 18 else "Train"
        if np.random.rand() < 0.05:
            mode = np.random.choice(["Car", "Bus", "Train", "Flight"])
        modes.append(mode)

    df = pd.DataFrame({"distance_km": distance, "budget_per_person": budget,
                        "num_days": days, "num_travelers": travelers, "travel_mode": modes})

    le = LabelEncoder()
    df["travel_mode_encoded"] = le.fit_transform(df["travel_mode"])
    X = df[["distance_km", "budget_per_person", "num_days", "num_travelers"]]
    y = df["travel_mode_encoded"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    scaler = StandardScaler()
    X_train_s, X_test_s = scaler.fit_transform(X_train), scaler.transform(X_test)

    model = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42)
    model.fit(X_train_s, y_train)
    acc = accuracy_score(y_test, model.predict(X_test_s))
    return model, scaler, le, acc

model, scaler, le, accuracy = train_model()

# ==========================================================
# 2. PLACES DATASET
# ==========================================================
@st.cache_data
def load_places():
    data = [
        ["Goa", "Baga Beach", "Beach", 3, 0, 4.5, "Goan Fish Curry", 560],
        ["Goa", "Fort Aguada", "Historical", 2, 100, 4.3, "Goan Fish Curry", 560],
        ["Goa", "Dudhsagar Falls", "Nature", 4, 400, 4.6, "Goan Fish Curry", 560],
        ["Goa", "Anjuna Flea Market", "Shopping", 2, 0, 4.2, "Goan Fish Curry", 560],
        ["Goa", "Basilica of Bom Jesus", "Historical", 1, 0, 4.4, "Goan Fish Curry", 560],

        ["Manali", "Solang Valley", "Nature", 4, 300, 4.6, "Himachali Dham", 1300],
        ["Manali", "Hadimba Temple", "Historical", 1, 0, 4.4, "Himachali Dham", 1300],
        ["Manali", "Rohtang Pass", "Nature", 5, 550, 4.7, "Himachali Dham", 1300],
        ["Manali", "Old Manali", "Leisure", 2, 0, 4.3, "Himachali Dham", 1300],
        ["Manali", "Vashisht Hot Springs", "Nature", 2, 50, 4.1, "Himachali Dham", 1300],

        ["Jaipur", "Amber Fort", "Historical", 3, 200, 4.7, "Dal Baati Churma", 1180],
        ["Jaipur", "Hawa Mahal", "Historical", 1, 50, 4.5, "Dal Baati Churma", 1180],
        ["Jaipur", "City Palace", "Historical", 2, 300, 4.4, "Dal Baati Churma", 1180],
        ["Jaipur", "Nahargarh Fort", "Historical", 2, 100, 4.3, "Dal Baati Churma", 1180],
        ["Jaipur", "Johari Bazaar", "Shopping", 2, 0, 4.2, "Dal Baati Churma", 1180],

        ["Kerala", "Alleppey Backwaters", "Nature", 5, 1500, 4.8, "Kerala Sadya", 700],
        ["Kerala", "Munnar Tea Gardens", "Nature", 4, 100, 4.7, "Kerala Sadya", 700],
        ["Kerala", "Fort Kochi", "Historical", 3, 0, 4.4, "Kerala Sadya", 700],
        ["Kerala", "Periyar Wildlife Sanctuary", "Nature", 4, 500, 4.5, "Kerala Sadya", 700],
        ["Kerala", "Kovalam Beach", "Beach", 3, 0, 4.3, "Kerala Sadya", 700],

        ["Coorg", "Abbey Falls", "Nature", 2, 20, 4.3, "Pandi Curry (Pork)", 250],
        ["Coorg", "Raja's Seat", "Nature", 1, 15, 4.2, "Pandi Curry (Pork)", 250],
        ["Coorg", "Dubare Elephant Camp", "Nature", 3, 200, 4.5, "Pandi Curry (Pork)", 250],
        ["Coorg", "Namdroling Monastery", "Historical", 2, 0, 4.4, "Pandi Curry (Pork)", 250],
        ["Coorg", "Coffee Plantation Walk", "Nature", 2, 100, 4.1, "Pandi Curry (Pork)", 250],

        ["Ooty", "Ooty Lake", "Nature", 2, 30, 4.2, "Nilgiri Style Tea & Varkey", 270],
        ["Ooty", "Botanical Garden", "Nature", 2, 30, 4.3, "Nilgiri Style Tea & Varkey", 270],
        ["Ooty", "Doddabetta Peak", "Nature", 2, 20, 4.4, "Nilgiri Style Tea & Varkey", 270],
        ["Ooty", "Nilgiri Mountain Railway", "Historical", 3, 300, 4.6, "Nilgiri Style Tea & Varkey", 270],
        ["Ooty", "Pykara Falls", "Nature", 2, 20, 4.3, "Nilgiri Style Tea & Varkey", 270],
    ]
    return pd.DataFrame(data, columns=["destination", "place", "category", "avg_time_hrs",
                                        "entry_fee", "rating", "food_specialty", "distance_from_blr_km"])

places_df = load_places()

# ==========================================================
# 3. SIDEBAR — MODEL PERFORMANCE
# ==========================================================
with st.sidebar:
    st.markdown("### 🤖 Model Performance")
    st.metric("Test Accuracy", f"{accuracy*100:.2f}%", delta="Target: 80%")
    st.progress(min(accuracy, 1.0))
    st.caption("RandomForestClassifier trained on distance, budget, "
               "days & travelers to predict travel mode.")
    st.markdown("---")
    st.markdown("### 🗂️ Destinations covered")
    for d in places_df["destination"].unique():
        st.write(f"• {d}")

# ==========================================================
# 4. INPUT FORM
# ==========================================================
st.markdown("### ✏️ Plan Your Trip")
c1, c2, c3, c4 = st.columns(4)
with c1:
    destination = st.selectbox("📍 Destination", sorted(places_df["destination"].unique()))
with c2:
    days = st.slider("📅 Number of days", 1, 10, 4)
with c3:
    budget = st.number_input("💰 Budget per person (Rs.)", min_value=1000, max_value=200000,
                              value=25000, step=1000)
with c4:
    travelers = st.number_input("🧑‍🤝‍🧑 Travelers", min_value=1, max_value=10, value=2)

generate = st.button("🚀 Generate My Trip Plan", use_container_width=True)

# ==========================================================
# 5. GENERATE + DISPLAY ITINERARY
# ==========================================================
if generate:
    dest_places = places_df[places_df["destination"] == destination].copy()
    dest_places = dest_places.sort_values("rating", ascending=False).reset_index(drop=True)

    itinerary = {d: [] for d in range(1, days + 1)}
    hours_left = {d: 7.5 for d in range(1, days + 1)}
    day_ptr = 1
    total_fee = 0
    for _, row in dest_places.iterrows():
        if day_ptr > days:
            break
        if hours_left[day_ptr] < row["avg_time_hrs"]:
            day_ptr += 1
            if day_ptr > days:
                break
        if hours_left[day_ptr] >= row["avg_time_hrs"]:
            itinerary[day_ptr].append(row)
            hours_left[day_ptr] -= row["avg_time_hrs"]
            total_fee += row["entry_fee"]

    distance = dest_places["distance_from_blr_km"].iloc[0]
    input_features = pd.DataFrame([[distance, budget, days, travelers]],
        columns=["distance_km", "budget_per_person", "num_days", "num_travelers"])
    pred_mode = le.inverse_transform(model.predict(scaler.transform(input_features)))[0]
    food = dest_places["food_specialty"].iloc[0]

    st.balloons()
    st.markdown(f"## 🎉 Your {days}-Day Trip to {destination}")

    # ---- top stat cards ----
    s1, s2, s3, s4 = st.columns(4)
    colors = ["#5b86e5", "#36d1dc", "#ff9966", "#43cea2"]
    stats = [
        (f"{MODE_ICON.get(pred_mode,'')} {pred_mode}", "Recommended Travel"),
        (f"🍽️ {food}", "Must-try Food"),
        (f"📏 {distance} km", "Distance from Bengaluru"),
        (f"₹{total_fee} / ₹{budget}", "Entry Fees / Budget"),
    ]
    for col, color, (val, label) in zip([s1, s2, s3, s4], colors, stats):
        col.markdown(f"""<div class="stat-card" style="background:{color};">
                        <div style="font-size:20px">{val}</div>
                        <div style="font-size:13px; opacity:0.9">{label}</div></div>""",
                     unsafe_allow_html=True)

    st.markdown("")
    if total_fee > budget:
        st.warning(f"⚠️ Estimated entry fees (₹{total_fee}) exceed your budget. Consider skipping a few paid spots.")
    else:
        st.success(f"✅ Budget looks good — ₹{budget - total_fee} left for food, stay & local travel.")

    st.markdown("### 🗓️ Day-wise Itinerary")
    tabs = st.tabs([f"Day {d}" for d in range(1, days + 1)])
    for d, tab in zip(range(1, days + 1), tabs):
        with tab:
            if not itinerary[d]:
                st.info("🧘 Free day / travel & rest day")
            for row in itinerary[d]:
                icon = CATEGORY_ICON.get(row["category"], "📍")
                st.markdown(f"""<div class="place-card">
                    <b>{icon} {row['place']}</b> — {row['category']}<br>
                    ⏱️ ~{row['avg_time_hrs']} hrs &nbsp;|&nbsp; 🎫 Rs.{row['entry_fee']} &nbsp;|&nbsp; ⭐ {row['rating']}
                    </div>""", unsafe_allow_html=True)

    with st.expander("📊 See model confusion matrix / performance details"):
        st.write(f"Overall test accuracy: **{accuracy*100:.2f}%**")
        st.caption("Trained on a synthetic dataset of distance, budget, days & travelers → travel mode.")
else:
    st.info("👆 Fill in your trip details above and click **Generate My Trip Plan**.")
