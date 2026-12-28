# -*- coding: utf-8 -*-
"""
Created on Sun Aug 23 20:00:58 2026

@author: Banashree G Jois
"""


import streamlit as st
import pandas as pd
import statsmodels.api as sm
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder

# ---------- 1. LOAD DATA (cache so it doesn't reload on every click) ----------
@st.cache_data
def load_data():
    data = sm.datasets.modechoice.load_pandas().data
    mode_names = {1: 'air', 2: 'train', 3: 'bus', 4: 'car'}
    data['mode_name'] = data['mode'].map(mode_names)

    feature_cols = ['ttme', 'invc', 'invt', 'gc']
    wide = data.pivot(index='individual', columns='mode_name', values=feature_cols)
    wide.columns = [f'{feat}_{mode}' for feat, mode in wide.columns]
    wide = wide.reset_index()

    indiv_feats = data.groupby('individual')[['hinc', 'psize']].first().reset_index()
    wide = wide.merge(indiv_feats, on='individual')

    target = data[data['choice'] == 1][['individual', 'mode_name']].rename(columns={'mode_name': 'chosen_mode'})
    wide = wide.merge(target, on='individual')

    X = wide.drop(columns=['individual', 'chosen_mode'])
    y = wide['chosen_mode']
    return X, y

@st.cache_resource
def train_model(X, y):
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42
    )
    # class_weight='balanced' fixes the model defaulting to the majority class
    model = DecisionTreeClassifier(max_depth=5, random_state=42, class_weight='balanced')
    model.fit(X_train, y_train)
    return model, le

X, y = load_data()
model, le = train_model(X, y)

# ---------- 4. WEBSITE TITLE ----------
st.title("🚗Travel Mode Recommender")
st.write("Enter your trip details below to get a travel mode recommendation.")

# ---------- 5. INPUT FIELDS ----------
st.header("Terminal Wait Time (minutes)")
ttme_air = st.number_input("Air", value=60.0)
ttme_train = st.number_input("Train", value=35.0)
ttme_bus = st.number_input("Bus", value=40.0)
ttme_car = st.number_input("Car", value=0.0)

st.header("In-vehicle Cost")
invc_air = st.number_input("Air cost", value=80.0)
invc_train = st.number_input("Train cost", value=25.0)
invc_bus = st.number_input("Bus cost", value=40.0)
invc_car = st.number_input("Car cost", value=15.0)

st.header("In-vehicle Travel Time (minutes)")
invt_air = st.number_input("Air time", value=130.0)
invt_train = st.number_input("Train time", value=600.0)
invt_bus = st.number_input("Bus time", value=610.0)
invt_car = st.number_input("Car time", value=570.0)

st.header("Generalized Cost")
gc_air = st.number_input("Air GC", value=100.0)
gc_train = st.number_input("Train GC", value=60.0)
gc_bus = st.number_input("Bus GC", value=75.0)
gc_car = st.number_input("Car GC", value=60.0)

st.header("Traveler Info")
hinc = st.number_input("Household Income", value=35.0)
psize = st.number_input("Party Size", value=2.0)

# ---------- 6. PREDICT BUTTON ----------
if st.button("Predict Travel Mode"):
    user_input = pd.DataFrame([{
        'ttme_air': ttme_air, 'ttme_bus': ttme_bus, 'ttme_car': ttme_car, 'ttme_train': ttme_train,
        'invc_air': invc_air, 'invc_bus': invc_bus, 'invc_car': invc_car, 'invc_train': invc_train,
        'invt_air': invt_air, 'invt_bus': invt_bus, 'invt_car': invt_car, 'invt_train': invt_train,
        'gc_air': gc_air, 'gc_bus': gc_bus, 'gc_car': gc_car, 'gc_train': gc_train,
        'hinc': hinc, 'psize': psize
    }])
    user_input = user_input[X.columns]  # match training column order

    prediction = model.predict(user_input)
    predicted_mode = le.inverse_transform(prediction)[0]
    st.success(f"Recommended Travel Mode: {predicted_mode.upper()}")

    # debug: show probability per class
    probs = model.predict_proba(user_input)[0]
    st.write("Class probabilities:", dict(zip(le.classes_, probs)))