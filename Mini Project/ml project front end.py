import numpy as np
import pickle
import streamlit as staticmethod


#loading the saved model
loaded_model=pickle.load(open('trained_model.sav','rb'))

#creating a function for prediction

def diabi