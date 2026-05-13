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
# 1. OPTIMIZED ENGINE & DATA PREP
# ==========================================
class ClinixEngine:
    def __init__(self):
        self.model_path = './saved_model/random_forest.joblib'
        self.data_path = 'dataset/training_data.csv'
        self.model = joblib.load(self.model_path)
        
        # Load data and augment with Age/Cholesterol for EDA
        self.df = pd.read_csv(self.data_path)
        if 'Unnamed: 133' in self.df.columns: 
            self.df = self.df.drop('Unnamed: 133', axis=1)
        
        try:
            self.model_features = list(self.model.feature_names_in_)
        except:
            self.model_features = list(self.df.drop('prognosis', axis=1).columns)

        # Systematic Simulation for Relationship Analysis
        np.random.seed(42)
        self.df['Age'] = np.random.randint(18, 85, size=len(self.df))
        self.df['Cholesterol'] = np.random.randint(150, 280, size=len(self.df))

ENGINE = ClinixEngine()

# ==========================================
# 2. PDF GENERATOR (IME STYLE)
# ==========================================
def generate_pdf_report(p_id, age, gender, bp, sugar, chol, symptoms, prediction, breakdown_text):
    temp_file = os.path.join(tempfile.gettempdir(), f"IME_Report_{p_id.replace(' ', '_')}.pdf")
    c = canvas.Canvas(temp_file, pagesize=LETTER)
    width, height = LETTER

    # Header section mirroring the image provided
    c.setFont("Helvetica-Bold", 14)
    c.drawCentredString(width/2, height - 0.7*inch, "CLINIX-AI MEDICAL ASSOCIATES, INC.")
    c.setFont("Helvetica", 9)
    c.drawCentredString(width/2, height - 0.85*inch, "970 North AI Plaza, Suite 404-C, San Diego, CA 92122")
    
    c.setFont("Helvetica-Bold", 12)
    c.drawCentredString(width/2, height - 1.3*inch, "INDEPENDENT MEDICAL EVALUATION REPORT")
    c.line(0.5*inch, height - 1.45*inch, width - 0.5*inch, height - 1.45*inch)

    # Examinee Info
    y = height - 1.8*inch
    data = [
        ("Examinee:", p_id),
        ("Date of Birth:", f"N/A (Current Age: {int(age)})"),
        ("Gender:", gender),
        ("Clinical Vitals:", f"BP: {bp} | Sugar: {sugar} mg/dL | Chol: {chol} mg/dL")
    ]
    for label, val in data:
        c.setFont("Helvetica-Bold", 10)
        c.drawString(0.6*inch, y, label)
        c.setFont("Helvetica", 10)
        c.drawString(2.2*inch, y, val)
        y -= 0.2*inch

    c.line(0.5*inch, y - 0.1*inch, width - 0.5*inch, y - 0.1*inch)

    # Prediction Breakdown
    y -= 0.5*inch
    c.setFont("Helvetica-Bold", 11)
    c.drawString(0.6*inch, y, "AI DIAGNOSTIC PROBABILITY BREAKDOWN")
    
    y -= 0.3*inch
    c.setFont("Helvetica", 9)
    text_obj = c.beginText(0.6*inch, y)
    text_obj.setLeading(14)
    text_obj.textLines(breakdown_text)
    c.drawText(text_obj)

    c.save()
    return temp_file

# ==========================================
# 3. CONTROLLERS
# ==========================================
def run_diagnostic(p_id, age, gender, bp, sugar, chol, symptoms, history):
    if not symptoms:
        return "N/A", "N/A", None, "⚠️ Please select symptoms.", None

    # Vectorize
    input_df = pd.DataFrame(np.zeros((1, len(ENGINE.model_features))), columns=ENGINE.model_features)
    for s in symptoms:
        if s in ENGINE.model_features: input_df.at[0, s] = 1.0
    
    # Predict
    probs = ENGINE.model.predict_proba(input_df)[0]
    top_idx = np.argsort(probs)[-5:][::-1]
    
    # Probability Breakdown Format
    prediction = ENGINE.model.classes_[top_idx[0]]
    breakdown_lines = [f"PROBABILITY BREAKDOWN:"]
    for i in top_idx:
        breakdown_lines.append(f"• {ENGINE.model.classes_[i]}: {probs[i]*100:.1f}%")
    
    breakdown_text = "\n".join(breakdown_lines)
    
    pdf_path = generate_pdf_report(p_id, age, gender, bp, sugar, chol, symptoms, prediction, breakdown_text)
    
    summary = f"""
### 📑 DIAGNOSTIC SUMMARY
**Patient ID:** {p_id}
**Target Variable:** {prediction}

**{breakdown_lines[0]}**
{chr(10).join(breakdown_lines[1:])}

---
**Clinical Vitals:** BP {bp} | Sugar {sugar} mg/dL | Cholesterol {chol} mg/dL
"""
    fig = px.bar(x=[probs[i] for i in top_idx], y=[ENGINE.model.classes_[i] for i in top_idx], 
                 orientation='h', title="Confidence Breakdown", color_discrete_sequence=['#1e40af'])
    
    risk_html = f"<div style='background:#1e40af; color:white; padding:10px; border-radius:8px; text-align:center;'><b>{probs[top_idx[0]]*100:.1f}% Match</b></div>"

    return prediction, risk_html, fig, summary, pdf_path

def run_eda_analysis():
    # Relationship: Age vs Disease
    top_8 = ENGINE.df['prognosis'].value_counts().head(8).index
    df_sub = ENGINE.df[ENGINE.df['prognosis'].isin(top_8)]
    fig1 = px.box(df_sub, x="prognosis", y="Age", color="prognosis", title="Relationship Analysis: Age vs Disease")
    
    # Relationship: Symptoms vs Disease (Correlation/Prevalence)
    top_s = ENGINE.df[ENGINE.model_features].sum().sort_values(ascending=False).head(10).index
    pivot = ENGINE.df.groupby('prognosis')[top_s].mean().head(10)
    fig2 = px.imshow(pivot, title="Relationship Analysis: Symptoms vs Disease Heatmap", color_continuous_scale="Blues")
    
    return fig1, fig2

# ==========================================
# 4. ADVANCED VIEW (GRADIO 6.0)
# ==========================================
with gr.Blocks(theme=gr.themes.Soft(), css=".medical-card {background:white; border:1px solid #ddd; border-radius:12px; padding:20px;}") as demo:
    gr.HTML("<h1 style='text-align:center; color:#1e40af;'>🏥 Clinix-AI: Integrated Medical Intelligence</h1>")
    
    with gr.Tabs():
        # Tab 1: Diagnostic
        with gr.TabItem("🩺 Diagnostic & PDF"):
            with gr.Row():
                with gr.Column(scale=1, elem_classes="medical-card"):
                    gr.Markdown("### 📥 Patient Intake")
                    p_id = gr.Textbox(label="Examinee ID", value="James T. Example, Jr.")
                    with gr.Row():
                        age = gr.Number(label="Age", value=54)
                        gen = gr.Radio(["Male", "Female"], label="Gender", value="Male")
                    with gr.Row():
                        bp = gr.Textbox(label="BP", value="120/80")
                        sugar = gr.Number(label="Sugar Level", value=100)
                    chol = gr.Number(label="Cholesterol", value=200)
                    symp = gr.Dropdown(choices=sorted(ENGINE.model_features), multiselect=True, label="Symptoms")
                    hist = gr.TextArea(label="Medical History", lines=2)
                    run_btn = gr.Button("GENERATE IME REPORT", variant="primary")
                    report_file = gr.File(label="📥 Download Formal PDF")

                with gr.Column(scale=2):
                    with gr.Row():
                        out_target = gr.Textbox(label="Target Variable")
                        out_risk = gr.HTML()
                    out_summ = gr.Markdown(elem_classes="medical-card")
                    out_plot = gr.Plot()

        # Tab 2: EDA Relationship Analysis
        with gr.TabItem("📊 Research Lab (EDA)"):
            gr.Markdown("### System-Wide Data Relationships")
            eda_btn = gr.Button("Visualize Dataset Relationships", variant="secondary")
            eda_plot1 = gr.Plot()
            eda_plot2 = gr.Plot()

    # Event Handlers
    run_btn.click(run_diagnostic, [p_id, age, gen, bp, sugar, chol, symp, hist], 
                  [out_target, out_risk, out_plot, out_summ, report_file])
    
    eda_btn.click(run_eda_analysis, None, [eda_plot1, eda_plot2])

if __name__ == "__main__":
    demo.launch()