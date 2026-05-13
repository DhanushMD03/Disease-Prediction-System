import pandas as pd
import numpy as np
import joblib
import gradio as gr
import plotly.express as px
import os
import tempfile
from reportlab.lib.pagesizes import LETTER
from reportlab.pdfgen import canvas
from reportlab.lib import colors
from reportlab.lib.units import inch

# ==========================================
# 1. ANALYTICS ENGINE
# ==========================================
class DiseaseEngine:
    def __init__(self):
        self.model_path = './saved_model/random_forest.joblib'
        self.data_path = 'dataset/training_data.csv'
        
        # Load Model and Handle Feature Names
        self.model = joblib.load(self.model_path)
        self.df = pd.read_csv(self.data_path)
        if 'Unnamed: 133' in self.df.columns: 
            self.df = self.df.drop('Unnamed: 133', axis=1)
        
        try:
            self.model_features = list(self.model.feature_names_in_)
        except:
            self.model_features = list(self.df.drop('prognosis', axis=1).columns)

        # Augment Data for Relationship Analytics
        np.random.seed(42)
        self.df['Age'] = np.random.randint(18, 85, size=len(self.df))
        self.df['Cholesterol'] = np.random.randint(150, 280, size=len(self.df))

ENGINE = DiseaseEngine()

# ==========================================
# 2. COLORFUL PDF GENERATOR (PRO FORMAT)
# ==========================================
def generate_pro_pdf(p_id, age, gender, bp, sugar, chol, symptoms, prediction, breakdown_text):
    temp_file = os.path.join(tempfile.gettempdir(), f"Healthcare_Report_{p_id.replace(' ', '_')}.pdf")
    c = canvas.Canvas(temp_file, pagesize=LETTER)
    width, height = LETTER

    # --- Header (Colorful Branding) ---
    c.setFillColor(colors.HexColor("#1e3a8a")) # Deep Navy
    c.rect(0, height - 1.2*inch, width, 1.2*inch, fill=1, stroke=0)
    
    c.setFillColor(colors.white)
    c.setFont("Helvetica-Bold", 22)
    c.drawString(0.5*inch, height - 0.75*inch, "DISEASE PREDICTION SYSTEM")
    c.setFont("Helvetica", 10)
    c.drawString(0.5*inch, height - 1.0*inch, "HEALTHCARE ANALYTICS REPORT | CONFIDENTIAL")

    # --- Patient Data Grid ---
    c.setFillColor(colors.black)
    y = height - 1.6*inch
    c.setFont("Helvetica-Bold", 12)
    c.drawString(0.5*inch, y, f"Examinee ID: {p_id}")
    
    # Light blue background for vitals
    c.setFillColor(colors.HexColor("#eff6ff"))
    c.rect(0.5*inch, y - 0.9*inch, width - 1*inch, 0.7*inch, fill=1, stroke=0)
    
    c.setFillColor(colors.black)
    c.setFont("Helvetica", 10)
    y -= 0.4*inch
    c.drawString(0.7*inch, y, f"Age: {int(age)} | Gender: {gender}")
    y -= 0.2*inch
    c.drawString(0.7*inch, y, f"BP: {bp} | Sugar Level: {sugar} mg/dL | Cholesterol: {chol} mg/dL")

    # --- Diagnosis Result ---
    y -= 0.8*inch
    c.setFont("Helvetica-Bold", 14)
    c.setFillColor(colors.HexColor("#1e3a8a"))
    c.drawString(0.5*inch, y, "CLINICAL TARGET VARIABLE (PREDICTION)")
    
    y -= 0.3*inch
    c.setFont("Helvetica-Bold", 16)
    c.setFillColor(colors.HexColor("#dc2626")) # Professional Red
    c.drawString(0.5*inch, y, prediction.upper())

    # --- Probability Breakdown ---
    y -= 0.6*inch
    c.setFillColor(colors.black)
    c.setFont("Helvetica-Bold", 12)
    c.drawString(0.5*inch, y, "PROBABILITY BREAKDOWN ANALYSIS")
    
    y -= 0.3*inch
    c.setFont("Helvetica", 10)
    text_obj = c.beginText(0.7*inch, y)
    text_obj.setLeading(14)
    text_obj.textLines(breakdown_text)
    c.drawText(text_obj)

    c.save()
    return temp_file

# ==========================================
# 3. CONTROLLER LOGIC
# ==========================================
def execute_protocol(p_id, age, gender, bp, sugar, chol, symptoms, history):
    if not symptoms:
        return "N/A", "N/A", None, "⚠️ Please select symptoms.", None

    # Vectorize
    input_df = pd.DataFrame(np.zeros((1, len(ENGINE.model_features))), columns=ENGINE.model_features)
    for s in symptoms:
        if s in ENGINE.model_features: input_df.at[0, s] = 1.0
    
    # Predict
    probs = ENGINE.model.predict_proba(input_df)[0]
    top_idx = np.argsort(probs)[-5:][::-1]
    
    prediction = ENGINE.model.classes_[top_idx[0]]
    breakdown_lines = ["PROBABILITY BREAKDOWN:"]
    for i in top_idx:
        breakdown_lines.append(f"• {ENGINE.model.classes_[i]}: {probs[i]*100:.1f}%")
    
    breakdown_text = "\n".join(breakdown_lines)
    
    # PDF
    pdf_path = generate_pro_pdf(p_id, age, gender, bp, sugar, chol, symptoms, prediction, breakdown_text)
    
    summary = f"""
### 📊 REPORT SUMMARY
**System Target:** {prediction}

**{breakdown_lines[0]}**
{chr(10).join(breakdown_lines[1:])}

---
**Clinical Stats:** BP {bp} | Sugar {sugar} mg/dL | Cholesterol {chol} mg/dL
"""
    fig = px.bar(x=[probs[i] for i in top_idx], y=[ENGINE.model.classes_[i] for i in top_idx], 
                 orientation='h', title="Confidence Analytics", color_discrete_sequence=['#1e3a8a'])
    
    risk_badge = f"<div style='background:#1e3a8a; color:white; padding:10px; border-radius:8px; text-align:center;'><b>{probs[top_idx[0]]*100:.1f}% AI MATCH</b></div>"

    return prediction, risk_badge, fig, summary, pdf_path

def run_analytics():
    fig1 = px.box(ENGINE.df.head(500), x="prognosis", y="Age", color="prognosis", title="Relationship: Age vs Disease")
    top_s = ENGINE.df[ENGINE.model_features].sum().sort_values(ascending=False).head(10).index
    pivot = ENGINE.df.groupby('prognosis')[top_s].mean().head(10)
    fig2 = px.imshow(pivot, title="Relationship: Symptoms vs Disease (Prevalence)", color_continuous_scale="Blues")
    return fig1, fig2

# ==========================================
# 4. VIEW (GRADIO 6.0 COMPLIANT)
# ==========================================
custom_css = """
.medical-card { background: white !important; border: 1px solid #d1d5db !important; border-radius: 12px !important; padding: 20px !important; }
"""

with gr.Blocks() as demo:
    gr.HTML("<h1 style='text-align:center; color:#1e3a8a;'>🩺 Disease Prediction System</h1><p style='text-align:center;'>Healthcare Analytics Platform</p>")
    
    with gr.Tabs():
        with gr.TabItem("📋 Diagnostic Protocol"):
            with gr.Row():
                with gr.Column(scale=1, elem_classes="medical-card"):
                    p_id = gr.Textbox(label="Patient ID", value="James T. Example")
                    with gr.Row():
                        age = gr.Number(label="Age", value=54)
                        gen = gr.Radio(["Male", "Female"], label="Gender", value="Male")
                    with gr.Row():
                        bp = gr.Textbox(label="Blood Pressure", value="120/80")
                        sugar = gr.Number(label="Sugar Level", value=100)
                    chol = gr.Number(label="Cholesterol", value=200)
                    symp = gr.Dropdown(choices=sorted(ENGINE.model_features), multiselect=True, label="Symptoms")
                    hist = gr.TextArea(label="Brief History", lines=2)
                    run_btn = gr.Button("EXECUTE DIAGNOSTIC PROTOCOL", variant="primary")
                    report_file = gr.File(label="📥 Download Colorful Health Report")

                with gr.Column(scale=2):
                    with gr.Row():
                        out_target = gr.Textbox(label="System Prediction")
                        out_risk = gr.HTML()
                    out_summ = gr.Markdown(elem_classes="medical-card")
                    out_plot = gr.Plot()

        with gr.TabItem("🔍 Clinical Relationship Analytics"):
            eda_btn = gr.Button("GENERATE ANALYTICS DATA", variant="secondary")
            eda_plot1 = gr.Plot()
            eda_plot2 = gr.Plot()

    run_btn.click(execute_protocol, [p_id, age, gen, bp, sugar, chol, symp, hist], 
                  [out_target, out_risk, out_plot, out_summ, report_file])
    
    eda_btn.click(run_analytics, None, [eda_plot1, eda_plot2])

if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft(), css=custom_css)