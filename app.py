import streamlit as st
import pandas as pd
import plotly.express as px
import fitz  # PyMuPDF for PDF text extraction
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from reportlab.pdfgen import canvas

# Load datasets
events_df = pd.read_excel("Events.xlsx", sheet_name="Events")
drug_rating_df = pd.read_excel("Drug Rating.xlsx")
drug_interaction_df = pd.read_excel("Drug Interaction.xlsx")
diabetes_df = pd.read_csv("Diabetes.csv")

# Fix column names in drug_rating_df (Renaming '7' to 'DrugName')
drug_rating_df.rename(columns={'7': 'DrugName'}, inplace=True)

# Ensure DrugName consistency across all datasets
for df in [events_df, drug_rating_df]:
    df["DrugName"] = df["DrugName"].astype(str)

# Convert drug_interaction_df index to string if merging on index
drug_interaction_df.index = drug_interaction_df.index.astype(str)

# Title & Introduction
st.title("AI-Powered Drug Recommendation System 🩺")
st.markdown("Providing **personalized drug recommendations** based on patient attributes & historical data.")

# Patient Data Input
st.sidebar.header("Enter Patient Details")
age = st.sidebar.number_input("Age", min_value=1, max_value=120, step=1)
gender = st.sidebar.selectbox("Gender", ["Male", "Female"])
drug = st.sidebar.text_input("Drug Name")

# Upload Consultation Report (PDF)
uploaded_pdf = st.sidebar.file_uploader("Upload Previous Consultation Report if exists (PDF)", type=["pdf"])

if uploaded_pdf:
    with fitz.open(stream=uploaded_pdf.read(), filetype="pdf") as doc:
        text = "\n".join([page.get_text() for page in doc])
    st.sidebar.write("Extracted Report Text:")
    st.sidebar.text_area("Report Content", text, height=150)

# Merge Data Safely
merged_df = events_df.merge(drug_rating_df, on="DrugName", how="left")\
                     .merge(drug_interaction_df, left_on="DrugName", right_index=True, how="left")

# Filter Data Based on Patient Inputs
filtered_df = merged_df[(merged_df['Age'] == age) & (merged_df['Genius'] == gender) & 
                        (merged_df['DrugName'].str.lower() == drug.lower())]

if st.button("Get Drug Details"):
    if not filtered_df.empty:
        st.success("Recommended Drug Details:")
        st.write(filtered_df[['Reactions', 'Advent Event']])
    else:
        st.warning("No matching data found. Try different inputs.")

# Train ML Model for Diabetes Risk Prediction
X = diabetes_df.drop(columns=["Outcome"])
y = diabetes_df["Outcome"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = RandomForestClassifier(n_estimators=100)
model.fit(X_train_scaled, y_train)

predicted_risk = model.predict(X_test_scaled)
st.sidebar.metric("Diabetes Risk Prediction", f"{predicted_risk.mean()*100:.2f}%")

# Interactive Graphs & Visualizations
st.subheader("Patient Health Trends 📊")
fig = px.histogram(diabetes_df, x="Age", color="Outcome", title="Age Distribution vs Diabetes Risk")
st.plotly_chart(fig, use_container_width=True)

fig2 = px.box(diabetes_df, x="Outcome", y="Glucose", title="Glucose Levels vs Diabetes Outcome")
st.plotly_chart(fig2, use_container_width=True)

# Generate Downloadable Consultation Report as PDF
if st.button("Download Report"):
    report_filename = "Consultation_Report.pdf"
    c = canvas.Canvas(report_filename)
    c.drawString(100, 750, f"Patient Age: {age}")
    c.drawString(100, 730, f"Gender: {gender}")
    c.drawString(100, 710, f"Drug Recommendation: {drug}")
    c.drawString(100, 690, f"Diabetes Risk Prediction: {predicted_risk.mean()*100:.2f}%")
    c.save()
    
    st.success(f"Downloadable PDF report generated: {report_filename}")

# Footer
st.write("_Enhancing healthcare with AI-driven recommendations & analytics._ 💡")
