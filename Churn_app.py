#importing Required Libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st 
import joblib

#Reading Churn_dataset
Data=pd.read_excel("churn_dataset.xlsx")
st.title("Customer Churn Prediction") 
st.write(Data.head(10))

#Reading Model
Model=joblib.load("Gaussian_Model.pkl")

age = st.number_input("Enter Age:", min_value=18, max_value=100, value=30)
tenure = st.number_input("Enter Tenure (months):", min_value=0, max_value=120, value=12)
gender = st.selectbox("Select Gender:", ["Male", "Female"])

gender_num=1 if gender =="Male" else 0

features = np.array([[age, tenure, gender_num]])
prediction = Model.predict(features)
probability = Model.predict_proba(features)

st.write("Prediction:", "Churn" if prediction[0]==1 else "No Churn")
st.write("Probability:", probability)
