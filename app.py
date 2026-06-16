import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from dotenv import load_dotenv
from groq import Groq
import shap
import streamlit as st

load_dotenv()
client=Groq(api_key=os.getenv("GROQ_API_KEY"))

st.set_page_config(page_title='ChurNex',page_icon="⚠️",layout="wide")

#Load and preprocess data
@st.cache_resource
def load_model():
    df=pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

    df=df.drop('customerID', axis=1)
    df['TotalCharges']=pd.to_numeric(df["TotalCharges"],errors='coerce')
    df['TotalCharges']=df['TotalCharges'].fillna(df['TotalCharges'].median())

    binary_columns=['Partner', 'Dependents', 'PhoneService', 'PaperlessBilling','Churn', 'gender']
    
    le=LabelEncoder()
    for col in binary_columns:
        df[col]=le.fit_transform(df[col])

    df=pd.get_dummies(df,columns=['MultipleLines', 'InternetService','OnlineSecurity', 'OnlineBackup','DeviceProtection', 'TechSupport','StreamingTV', 'StreamingMovies','Contract', 'PaymentMethod'])

    x=df.drop('Churn', axis=1)
    y=df['Churn']

    scaler=StandardScaler()
    x_scaled=scaler.fit_transform(x)

    x_train, x_test, y_train, y_test= train_test_split(x_scaled, y, test_size=0.2, random_state=42)
    rf_model=RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(x_train,y_train)

    explainer=shap.TreeExplainer(rf_model)

    return df, rf_model, explainer, scaler, x.columns
df, rf_model, explainer, scaler, feature_names=load_model()

#Genarate agent briefing
def generate_agent_briefing(customer_data_sclaed, shap_values_customer):

    shap_df=pd.DataFrame({
        'Feature':feature_names,
        'SHAP Values':shap_values_customer
    }).sort_values('SHAP Values', ascending=False)

    top_reasons=shap_df.head()

    prediction=rf_model.predict(customer_data_sclaed)[0]
    probability=rf_model.predict_proba(customer_data_sclaed)[0][1]

    prompt= f"""
    You are a customer retention assistant for a telecom company. 

    A customer has been flagged by our AI system. 
    Churn Risk:{"HIGH RISK - WILL CHURN" if prediction==1 else "LOW RISK - WILL STAY"}
    Churn Probability: {round(probability*100, 1)}%

    Top reasons driving this prediction:
    {top_reasons.to_string()}

    Based on these factors, generate a professional briefing for the human retention agent that includes:
    1. A one line summary of the customer's situation
    2. Top 3 specific reasons why this customer is at risk
    3. Three specific retention strategies the agent can offer
    4. Suggested tone for the conversation

    Keep it concise and actionable. 
    """
    response=client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}]
    )
    return prediction, probability,response.choices[0].message.content
print("Function defined!")

#Streamlit UI
st.title("ChurNex⚠")
st.markdown("Predict churn. Understand why. Retain smater.")

st.divider()

col1, col2, col3= st.columns(3)

with col1:
    st.subheader("Customer Info")
    gender= st.selectbox("Gender",["Male", "Female","Other"])
    senior_citizen= st.selectbox("Senior Citizen",["No" ,"Yes"])
    partner= st.selectbox("Partner",["Yes", "No"])
    dependents=st.selectbox("Dependents", ["Yes", "No"])
    tenure = st.slider("Tenure (Months)", 0, 72, 12)

with col2:
    st.subheader("Services")
    phone_service = st.selectbox("Phone Service", ["Yes", "No"])
    multiple_lines = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])
    internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
    online_security = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
    online_backup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])

with col3:
    st.subheader("Billing")
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
    payment_method = st.selectbox("Payment Method", ["Electronic check", "Mailed check","Bank transfer (automatic)","Credit card (automatic)"])
    monthly_charges = st.slider("Monthly Charges ($)", 18, 120, 65)
    total_charges = st.slider("Total Charges ($)", 0, 8000, 1000)

st.divider()

if st.button("🔍 Generate Briefing", type="primary"):
    with st.spinner("Analyzing customer data..."):
        
        input_data = {
            'gender': 1 if gender == "Male" else 0,
            'SeniorCitizen': 1 if senior_citizen == "Yes" else 0,
            'Partner': 1 if partner == "Yes" else 0,
            'Dependents': 1 if dependents == "Yes" else 0,
            'tenure': tenure,
            'PhoneService': 1 if phone_service == "Yes" else 0,
            'PaperlessBilling': 1 if paperless_billing == "Yes" else 0,
            'MonthlyCharges': monthly_charges,
            'TotalCharges': total_charges,
        }
        input_df = pd.DataFrame([input_data])
        
        for col in feature_names:
            if col not in input_df.columns:
                input_df[col] = 0
        
        input_df = input_df[feature_names]
        
        multi_val = f"MultipleLines_{multiple_lines}"
        internet_val = f"InternetService_{internet_service}"
        security_val = f"OnlineSecurity_{online_security}"
        backup_val = f"OnlineBackup_{online_backup}"
        contract_val = f"Contract_{contract}"
        payment_val = f"PaymentMethod_{payment_method}"
        
        for val in [multi_val, internet_val, security_val, backup_val, contract_val, payment_val]:
            if val in input_df.columns:
                input_df[val] = 1
        
        input_scaled = scaler.transform(input_df)
        shap_vals = explainer.shap_values(input_scaled)
        shap_customer = shap_vals[0, :, 1]
        
        prediction, probability, briefing = generate_agent_briefing(input_scaled, shap_customer)

        if prediction==1:
            st.error(f"⚠️ HIGH RISK- {round(probability*100, 1)}%Churn Probability")
        else:
            st.success(f"✅ LOW RISK- {round(probability*100, 1)}%Churn Probability")
        
        st.subheader("Agent Briefing")
        st.markdown(briefing)