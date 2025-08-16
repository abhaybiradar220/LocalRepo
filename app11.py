import streamlit as st
import pandas as pd
import plotly.express as px
import fitz  # PyMuPDF for PDF text extraction
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from reportlab.pdfgen import canvas
import io
from reportlab.lib.pagesizes import letter
from reportlab.lib.colors import navy, red, green
from imblearn.over_sampling import SMOTE

# Load datasets
events_df = pd.read_excel("Events.xlsx", sheet_name="Events")
drug_rating_df = pd.read_excel("Drug Rating.xlsx")
drug_interaction_df = pd.read_excel("Drug Interaction.xlsx")
diabetes_df = pd.read_csv("Diabetes.csv")

# Fix column names in drug_rating_df
drug_rating_df.rename(columns={'7': 'DrugName'}, inplace=True)

# Ensure DrugName consistency across all datasets
for df in [events_df, drug_rating_df]:
    df["DrugName"] = df["DrugName"].astype(str)

# Convert drug_interaction_df index to string if merging on index
drug_interaction_df.index = drug_interaction_df.index.astype(str)

# Title & Introduction
st.title("AI-Driven Medical Assistant 🏥")
st.markdown("**Providing AI-powered personalized medical recommendations** based on patient attributes & historical data.")

# Patient Data Input
st.sidebar.header("Enter Patient Details")
age = st.sidebar.number_input("Age", min_value=1, max_value=120, step=1)
gender = st.sidebar.selectbox("Gender", ["Male", "Female"])
weight = st.sidebar.number_input("Weight (kg)", min_value=30, max_value=200, step=1)
height = st.sidebar.number_input("Height (cm)", min_value=100, max_value=250, step=1)
glucose_level = st.sidebar.number_input("Glucose Level (mg/dL)", min_value=50, max_value=300, step=1)
blood_pressure = st.sidebar.number_input("Blood Pressure (mmHg)", min_value=50, max_value=200, step=1)
insulin = st.sidebar.number_input("Insulin Level (µU/mL)", min_value=0, max_value=500, step=1)
diabetes_pedigree = st.sidebar.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=2.5, step=0.1)
skin_thickness = st.sidebar.number_input("Skin Thickness (mm)", min_value=0, max_value=99, step=1)  # ✅ Newly Added

previous_hospital_visit = st.sidebar.selectbox("Previous Hospital Visits?", ["Yes", "No"])
medication_history = st.sidebar.text_area("List Previous Medications Taken")
allergies = st.sidebar.text_area("Any Known Allergies?")
symptoms = st.sidebar.text_area("Describe Your Symptoms")

# Upload Previous Hospital Visit Report (PDF)
uploaded_pdf = st.file_uploader("Upload Previous Hospital Visit Report (PDF)", type=["pdf"])

hospital_history_text = ""  # Default empty text
if uploaded_pdf:
    with fitz.open(stream=uploaded_pdf.read(), filetype="pdf") as doc:
        hospital_history_text = "\n".join([page.get_text() for page in doc])
    st.text_area("Extracted Hospital Visit History", hospital_history_text, height=150)
# ✅ Step 1: Verify "DrugName" exists in the DataFrame
if "DrugName" not in drug_rating_df.columns:
    raise KeyError("⚠️ 'DrugName' column is missing in drug_rating_df! Check dataset structure.")

# ✅ Step 2: Convert "DrugName" to string format
drug_rating_df["DrugName"] = drug_rating_df["DrugName"].astype(str)  # Convert to string

# ✅ Step 3: Apply `.str.extract()` safely
drug_rating_df["GenericDrugName"] = drug_rating_df["DrugName"].str.extract(r"\((.*?)\)", expand=False)
drug_rating_df["GenericDrugName"] = drug_rating_df["GenericDrugName"].str.lower().str.strip()

# ✅ Step 4: Debugging—Print first few rows
print(drug_rating_df.head())  # Verify "GenericDrugName" extraction worked correctly

# ✅ Extract generic drug names before merging
drug_rating_df["GenericDrugName"] = drug_rating_df["DrugName"].str.extract(r"\((.*?)\)").str.lower().str.strip()
events_df["GenericDrugName"] = events_df["DrugName"].str.extract(r"\((.*?)\)").str.lower().str.strip()
drug_interaction_df["GenericDrugName"] = drug_interaction_df.index.str.extract(r"\((.*?)\)").str.lower().str.strip()

# Merge Data Safely
merged_df = events_df.merge(drug_rating_df, on="GenericDrugName", how="left")\
                     .merge(drug_interaction_df, left_on="GenericDrugName", right_index=True, how="left")
print(merged_df.columns)  # Make sure "GenericDrugName" is present
print(merged_df["GenericDrugName"].unique())  # Verify its contents

# Medical Condition Diagnosis Based on Symptoms
possible_conditions = merged_df[merged_df["Reactions"].str.contains(symptoms, case=False, na=False)]["Advent Event"]

if possible_conditions.empty:
    if "thirst" in symptoms.lower() or "urination" in symptoms.lower():
        possible_conditions = ["Type 2 Diabetes Mellitus"]
    else:
        possible_conditions = ["No condition detected"]

possible_conditions = [str(condition) for condition in possible_conditions]

if symptoms:
    st.subheader("🩺 Possible Medical Conditions Based on Symptoms")
    st.write("Possible Conditions:", possible_conditions)

# Filter Data Based on Patient Inputs 

# ✅ Extract only generic drug names from brand names (Fix inconsistent formatting)
merged_df["GenericDrugName"] = merged_df["DrugName"].str.extract(r"\((.*?)\)").str.lower().str.strip()

# ✅ Ensure diabetes risk is correctly linked to drug recommendations
if diabetes_risk_prob[0] > 50 or any("type 2 diabetes mellitus" in condition.lower() for condition in possible_conditions):
    filtered_drugs = merged_df[merged_df['GenericDrugName'].str.contains("metformin|insulin|glipizide|glyburide|pioglitazone|rosiglitazone|sitagliptin|linagliptin|canagliflozin|dapagliflozin|empagliflozin|liraglutide|semaglutide|exenatide|acarbose|miglitol", case=False, na=False)]
else:
    filtered_drugs = pd.DataFrame()  # Empty DataFrame if no matching drugs found

# ✅ Debugging: Print to verify drugs are found
print(filtered_drugs)  # 🔍 Check if drugs are present

if st.button("Get Drug Recommendations"):
    if not filtered_drugs.empty:
        st.success("Recommended Drugs:")
        st.write(filtered_drugs[['GenericDrugName', 'Reactions', 'Advent Event']])
    else:
        st.error("⚠️ No drugs matched the condition. Check if drug names are correctly stored!")

# Train ML Model for Diabetes Risk Prediction
important_features = ["Age", "Glucose", "BMI", "BloodPressure", "Insulin", "DiabetesPedigreeFunction", "SkinThickness"]
X_diabetes = diabetes_df[important_features]
y_diabetes = diabetes_df["Outcome"]

# Apply SMOTE to balance dataset
smote = SMOTE(sampling_strategy=0.8, random_state=42)
X_diabetes_resampled, y_diabetes_resampled = smote.fit_resample(X_diabetes, y_diabetes)

# Split dataset
X_diabetes_train, X_diabetes_test, y_diabetes_train, y_diabetes_test = train_test_split(
    X_diabetes_resampled, y_diabetes_resampled, test_size=0.2, random_state=42, stratify=y_diabetes_resampled)

# Scale features
scaler = StandardScaler()
X_diabetes_train_scaled = scaler.fit_transform(X_diabetes_train)
X_diabetes_test_scaled = scaler.transform(X_diabetes_test)

# Train ML Model
diabetes_model = RandomForestClassifier(n_estimators=100, class_weight="balanced")
diabetes_model.fit(X_diabetes_train_scaled, y_diabetes_train)

# Use Patient Inputs for Prediction
patient_data = pd.DataFrame([[age, glucose_level, weight / (height/100)**2,  # BMI calculation
                              blood_pressure, insulin, diabetes_pedigree, skin_thickness]],  # ✅ Now using all features
                            columns=important_features)

# Scale patient input
patient_data_scaled = scaler.transform(patient_data)

# Use `.predict_proba()` for correct diabetes risk calculation
diabetes_risk_prob = diabetes_model.predict_proba(patient_data_scaled)[:, 1]  # Probability of Diabetes
risk_percentage = diabetes_risk_prob[0] * 100  # Convert to percentage

# Display Corrected Risk Prediction
st.sidebar.metric("Diabetes Risk Prediction", f"{risk_percentage:.2f}%")

# ✅ Add a "Submit" button at the end of the sidebar
submit_button = st.sidebar.button("🔍 Process Data")

# ✅ Only run predictions when the user presses the button
if submit_button:
    # 🩺 Run the prediction model only AFTER clicking the button
    # ✅ Use Patient Inputs for Prediction
    patient_data = pd.DataFrame([[age, glucose_level, weight / (height/100)**2,  # BMI calculation
                                  blood_pressure, insulin, diabetes_pedigree, skin_thickness]],
                                columns=important_features)

    # ✅ Scale patient input
    patient_data_scaled = scaler.transform(patient_data)

    # ✅ Use `.predict_proba()` Instead of `.mean()`
    diabetes_risk_prob = diabetes_model.predict_proba(patient_data_scaled)[:, 1]  # Probability of Diabetes
    risk_percentage = diabetes_risk_prob[0] * 100  # Convert to percentage

    # ✅ Display Corrected Risk Prediction
    st.sidebar.metric("Diabetes Risk Prediction", f"{risk_percentage:.2f}%")


st.subheader("📊 Patient Health Trends")

fig = px.histogram(diabetes_df, x="Age", color="Outcome", title="Age vs. Diabetes Risk")
st.plotly_chart(fig, use_container_width=True)

fig2 = px.scatter(diabetes_df, x="Glucose", y="Outcome", color="Outcome", title="Glucose Level vs. Diabetes Risk")
st.plotly_chart(fig2, use_container_width=True)
if st.button("Download Consultation Report"):
    buffer = io.BytesIO()
    c = canvas.Canvas(buffer, pagesize=letter)

    # ✅ Title Header
    c.setFont("Helvetica-Bold", 18)
    c.setFillColor(navy)
    c.drawString(200, 750, "Consultation Report")

    # ✅ Section Divider
    c.setFillColor(red)
    c.drawString(100, 730, "-------------------------------------------")

    # ✅ Patient Information
    c.setFillColor(navy)
    c.setFont("Helvetica-Bold", 14)
    c.drawString(100, 710, "Patient Details")
    c.setFont("Helvetica", 12)
    c.setFillColor(green)
    c.drawString(100, 690, f"Age: {age} years, Gender: {gender}")
    c.drawString(100, 670, f"Weight: {weight} kg, Height: {height} cm")
    c.drawString(100, 650, f"Glucose Level: {glucose_level} mg/dL")
    c.drawString(100, 630, f"Blood Pressure: {blood_pressure} mmHg")
    c.drawString(100, 610, f"Skin Thickness: {skin_thickness} mm")
    c.drawString(100, 590, f"Insulin Level: {insulin} µU/mL")
    c.drawString(100, 570, f"Diabetes Pedigree Function: {diabetes_pedigree}")

    # ✅ Hospital Visit History
    c.setFillColor(navy)
    c.drawString(100, 550, "Hospital Visit History")
    c.setFillColor(green)
    c.drawString(100, 530, hospital_history_text[:300])

    # ✅ Symptoms & Diagnosis
    c.setFillColor(navy)
    c.drawString(100, 510, "Symptoms & Diagnosis")
    c.setFillColor(green)
    c.drawString(100, 490, f"Symptoms: {symptoms}")
    c.drawString(100, 470, f"Possible Conditions: {', '.join(possible_conditions)}")

    # ✅ Prescribed Drugs
    prescribed_drugs = [str(drug) for drug in filtered_df['DrugName'].unique()]
    c.setFillColor(navy)
    c.drawString(100, 450, "Prescribed Medications")
    c.setFillColor(green if prescribed_drugs else red)
    c.drawString(100, 430, f"Recommended Drugs: {', '.join(prescribed_drugs)}" if prescribed_drugs else "No medications recommended.")

    c.save()
    buffer.seek(0)

    # ✅ ✅ Add a visible download button at the end
    st.download_button(label="⬇️ Download Consultation Report", 
                       data=buffer.getvalue(), 
                       file_name="Consultation_Report.pdf", 
                       mime="application/pdf")

