import streamlit as st
import pandas as pd
import plotly.express as px
import fitz  # PyMuPDF for PDF text extraction
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE

# ✅ Load datasets
events_df = pd.read_excel("Events.xlsx", sheet_name="Events")
drug_rating_df = pd.read_excel("Drug Rating.xlsx")
drug_interaction_df = pd.read_excel("Drug Interaction.xlsx")
diabetes_df = pd.read_csv("Diabetes.csv")

# ✅ Fix column names in drug_rating_df
drug_rating_df.rename(columns={'7': 'DrugName'}, inplace=True)

# ✅ Ensure DrugName consistency across all datasets
for df in [events_df, drug_rating_df]:
    df["DrugName"] = df["DrugName"].astype(str).str.lower().str.strip()

# ✅ Convert drug_interaction_df index to string if merging on index
drug_interaction_df.index = drug_interaction_df.index.astype(str)

# ✅ Extract Generic Drug Names before merging
# ✅ Debugging Step: Confirm DrugName Exists
print("Columns in drug_rating_df:", drug_rating_df.columns)  
print(drug_rating_df.head())  # View a few rows  

# ✅ Ensure DrugName column is formatted correctly before extraction
if "DrugName" in drug_rating_df.columns:
    drug_rating_df["DrugName"] = drug_rating_df["DrugName"].astype(str).str.lower().str.strip()
    drug_rating_df["GenericDrugName"] = drug_rating_df["DrugName"].str.extract(r"\((.*?)\)").str.lower().str.strip()
else:
    raise KeyError("⚠️ 'DrugName' column missing in drug_rating_df! Check dataset structure.")

# ✅ Merge Data Safely
merged_df = events_df.merge(drug_rating_df, on="GenericDrugName", how="left")\
                     .merge(drug_interaction_df, left_on="GenericDrugName", right_index=True, how="left")

# ✅ Debugging: Ensure GenericDrugName exists
print("Columns in merged_df:", merged_df.columns)  # Confirm correct columns
print(merged_df["GenericDrugName"].unique())  # Verify extracted drug names

# ✅ Patient Data Input
st.title("AI-Driven Medical Assistant 🏥")
st.sidebar.header("Enter Patient Details")
age = st.sidebar.number_input("Age", min_value=1, max_value=120, step=1)
glucose_level = st.sidebar.number_input("Glucose Level (mg/dL)", min_value=50, max_value=300, step=1)
blood_pressure = st.sidebar.number_input("Blood Pressure (mmHg)", min_value=50, max_value=200, step=1)
insulin = st.sidebar.number_input("Insulin Level (µU/mL)", min_value=0, max_value=500, step=1)
diabetes_pedigree = st.sidebar.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=2.5, step=0.1)
skin_thickness = st.sidebar.number_input("Skin Thickness (mm)", min_value=0, max_value=99, step=1)
symptoms = st.sidebar.text_area("Describe Your Symptoms")

# ✅ Diagnosis Based on Symptoms
possible_conditions = merged_df[merged_df["Reactions"].str.contains(symptoms, case=False, na=False)]["Advent Event"]
if possible_conditions.empty:
    if "thirst" in symptoms.lower() or "urination" in symptoms.lower():
        possible_conditions = ["Type 2 Diabetes Mellitus"]
    else:
        possible_conditions = ["No condition detected"]
possible_conditions = [str(condition) for condition in possible_conditions]

st.subheader("🩺 Possible Medical Conditions Based on Symptoms")
st.write("Possible Conditions:", possible_conditions)

# ✅ Filter Drugs Based on Diabetes Risk & Condition Diagnosis
if "GenericDrugName" in merged_df.columns:
    if diabetes_pedigree > 0.5 or any("type 2 diabetes mellitus" in condition.lower() for condition in possible_conditions):
        filtered_drugs = merged_df[merged_df['GenericDrugName'].str.contains(
            "metformin|insulin|glipizide|glyburide|pioglitazone|rosiglitazone|sitagliptin|linagliptin|canagliflozin|dapagliflozin|empagliflozin|liraglutide|semaglutide|exenatide|acarbose|miglitol",
            case=False, na=False)]
    else:
        filtered_drugs = pd.DataFrame()  # Empty DataFrame if no matching drugs found
else:
    st.error("⚠️ GenericDrugName column missing in merged_df!")

# ✅ Debugging: Print to verify drug recommendations
print("Filtered Drugs:", filtered_drugs)

if st.button("Get Drug Recommendations"):
    if not filtered_drugs.empty:
        st.success("Recommended Drugs:")
        st.write(filtered_drugs[['GenericDrugName', 'Reactions', 'Advent Event']])
    else:
        st.warning("⚠️ No drugs matched. Check dataset merging and drug names!")

# ✅ Train ML Model for Diabetes Risk Prediction
important_features = ["Age", "Glucose", "BloodPressure", "Insulin", "DiabetesPedigreeFunction", "SkinThickness"]
X_diabetes = diabetes_df[important_features]
y_diabetes = diabetes_df["Outcome"]

smote = SMOTE(sampling_strategy=0.8, random_state=42)
X_diabetes_resampled, y_diabetes_resampled = smote.fit_resample(X_diabetes, y_diabetes)

X_diabetes_train, X_diabetes_test, y_diabetes_train, y_diabetes_test = train_test_split(
    X_diabetes_resampled, y_diabetes_resampled, test_size=0.2, random_state=42, stratify=y_diabetes_resampled)

scaler = StandardScaler()
X_diabetes_train_scaled = scaler.fit_transform(X_diabetes_train)
X_diabetes_test_scaled = scaler.transform(X_diabetes_test)

diabetes_model = RandomForestClassifier(n_estimators=100, class_weight="balanced")
diabetes_model.fit(X_diabetes_train_scaled, y_diabetes_train)

# ✅ Use Patient Inputs for Prediction
patient_data = pd.DataFrame([[age, glucose_level, blood_pressure, insulin, diabetes_pedigree, skin_thickness]],
                            columns=important_features)
patient_data_scaled = scaler.transform(patient_data)
diabetes_risk_prob = diabetes_model.predict_proba(patient_data_scaled)[:, 1]  # Probability of Diabetes
risk_percentage = diabetes_risk_prob[0] * 100  # Convert to percentage

st.sidebar.metric("Diabetes Risk Prediction", f"{risk_percentage:.2f}%")

if st.sidebar.button("🔍 Process Data"):
    patient_data_scaled = scaler.transform(patient_data)
    diabetes_risk_prob = diabetes_model.predict_proba(patient_data_scaled)[:, 1]  # Probability of Diabetes
    risk_percentage = diabetes_risk_prob[0] * 100  # Convert to percentage
    st.sidebar.metric("Diabetes Risk Prediction", f"{risk_percentage:.2f}%")

st.subheader("📊 Patient Health Trends")
fig = px.histogram(diabetes_df, x="Age", color="Outcome", title="Age vs. Diabetes Risk")
st.plotly_chart(fig, use_container_width=True)

fig2 = px.scatter(diabetes_df, x="Glucose", y="Outcome", color="Outcome", title="Glucose Level vs. Diabetes Risk")
st.plotly_chart(fig2, use_container_width=True)
