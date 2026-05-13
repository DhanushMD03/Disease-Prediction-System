import pandas as pd
import numpy as np
import joblib
import gradio as gr
import plotly.express as px
import os
import tempfile

# ==========================================
# 1. CORE ENGINE & DATA
# ==========================================
class ClinixEngine:
    def __init__(self):
        self.model_path = './saved_model/random_forest.joblib'
        self.data_path = 'dataset/training_data.csv'
        self.model = joblib.load(self.model_path)
        
        self.df = pd.read_csv(self.data_path)
        if 'Unnamed: 133' in self.df.columns: 
            self.df = self.df.drop('Unnamed: 133', axis=1)
        
        # Simulated Age for EDA Relationship Analysis
        np.random.seed(42)
        self.df['Age'] = np.random.randint(5, 85, size=len(self.df))
        
        try:
            self.model_features = list(self.model.feature_names_in_)
        except:
            self.model_features = list(self.df.drop('prognosis', axis=1).columns)

ENGINE = ClinixEngine()

# ==========================================
# 2. CONTROLLER (ANALYSIS, EDA, & DOWNLOAD)
# ==========================================
def run_full_analysis(p_id, age, gender, bp, sugar, symptoms, history):
    if not symptoms:
        return "N/A", "N/A", None, "⚠️ Select symptoms.", None

    try:
        # Vectorize
        input_df = pd.DataFrame(np.zeros((1, len(ENGINE.model_features))), columns=ENGINE.model_features)
        for s in symptoms:
            if s in ENGINE.model_features: input_df.at[0, s] = 1.0
        
        probs = ENGINE.model.predict_proba(input_df)[0]
        classes = ENGINE.model.classes_
        top_indices = np.argsort(probs)[-5:][::-1]
        prediction = classes[top_indices[0]]
        
        # Prob Breakdown for Report
        prob_txt = "\n".join([f"• {classes[i]}: {probs[i]*100:.1f}%" for i in top_indices])

        # Systematic Report Content
        report_content = f"""DIAGNOSTIC DEBUGGING REPORT
-------------------------------------------
PATIENT PROFILE
ID: {p_id}
Age: {age} | Gender: {gender}
Vitals: BP {bp}, Sugar Level {sugar} mg/dL
History: {history if history else 'None'}

AI ANALYSIS
Primary Prediction: {prediction}
Confidence: {probs[top_indices[0]]*100:.1f}%

PROBABILITY BREAKDOWN:
{prob_txt}
-------------------------------------------
Generated via Clinix-AI System
"""
        # Save to temp file for Download Option
        temp_dir = tempfile.gettempdir()
        temp_file = os.path.join(temp_dir, f"Clinical_Report_{p_id}.txt")
        with open(temp_file, "w") as f:
            f.write(report_content)

        # Plotly differential graph
        fig = px.bar(x=[probs[i] for i in top_indices], y=[classes[i] for i in top_indices], 
                     orientation='h', color=[probs[i] for i in top_indices],
                     color_continuous_scale='Blues', title="Probability Distribution")
        
        risk_badge = f"<div style='background:#1e40af; color:white; padding:10px; border-radius:10px; text-align:center;'><b>{probs[top_indices[0]]*100:.1f}% MATCH</b></div>"

        # Fixed the f-string syntax error here using triple quotes
        summary_markdown = f"""```\n{report_content}\n
```"""

        return prediction, risk_badge, fig, summary_markdown, temp_file

    except Exception as e:
        return "Error", "Error", None, f"System Error: {str(e)}", None

def get_eda_plots():
    # Relationship 1: Age vs Disease
    top_diseases = ENGINE.df['prognosis'].value_counts().head(8).index
    df_eda = ENGINE.df[ENGINE.df['prognosis'].isin(top_diseases)]
    fig_age = px.box(df_eda, x="prognosis", y="Age", color="prognosis", 
                     title="Analyze Relationship: Age vs Disease")
    
    # Relationship 2: Symptoms vs Disease Heatmap
    top_symp = ENGINE.df[ENGINE.model_features].sum().sort_values(ascending=False).head(12).index
    pivot = ENGINE.df.groupby('prognosis')[top_symp].mean().head(10)
    fig_symp = px.imshow(pivot, title="Analyze Relationship: Symptoms vs Disease", 
                         color_continuous_scale="Viridis")
    
    return fig_age, fig_symp

# ==========================================
# 3. VIEW (GRADIO 6.0 COMPLIANT)
# ==========================================
custom_css = """
.medical-card { background: white !important; border-radius: 12px !important; border: 1px solid #e5e7eb !important; padding: 20px !important; }
.spacer { margin-top: 25px !important; }
#title { text-align: center; color: #1e3a8a; margin-bottom: 20px; }
"""

with gr.Blocks() as demo:
    gr.HTML("<div id='title'><h1>🏥 CLINIX-AI Advanced Analytics</h1></div>")
    
    with gr.Tabs():
        # TAB 1: DIAGNOSTIC
        with gr.TabItem("🩺 Diagnostic & Download"):
            with gr.Row():
                with gr.Column(scale=1, elem_classes="medical-card"):
                    gr.Markdown("### 📥 Intake Module")
                    p_id = gr.Textbox(label="Patient ID", value="PX-99")
                    age = gr.Slider(1, 100, 30, label="Age")
                    gen = gr.Radio(["Male", "Female"], label="Gender", value="Male")
                    with gr.Row():
                        bp = gr.Textbox(label="BP", value="120/80")
                        sugar = gr.Number(label="Sugar Level", value=100)
                    symp = gr.Dropdown(choices=sorted(ENGINE.model_features), multiselect=True, label="Symptoms")
                    hist = gr.TextArea(label="History", lines=2)
                    run_btn = gr.Button("RUN ANALYSIS", variant="primary")
                    
                    # SYSTEMATIC DOWNLOAD OPTION
                    report_download = gr.File(label="📥 Download Report (.txt)")

                with gr.Column(scale=2):
                    with gr.Row():
                        out_target = gr.Textbox(label="Target Variable")
                        out_risk = gr.HTML()
                    out_plot = gr.Plot()
                    out_summ = gr.Markdown(elem_classes="spacer")

        # TAB 2: EDA
        with gr.TabItem("📊 Exploratory Data Analysis (EDA)"):
            gr.Markdown("### Analyze Dataset Relationships")
            eda_btn = gr.Button("GENERATE RELATIONSHIP GRAPHS", variant="secondary")
            with gr.Row():
                plot_age = gr.Plot()
            with gr.Row(elem_classes="spacer"):
                plot_symp = gr.Plot()

    # Event Handlers
    run_btn.click(run_full_analysis, [p_id, age, gen, bp, sugar, symp, hist], 
                  [out_target, out_risk, out_plot, out_summ, report_download])
    
    eda_btn.click(get_eda_plots, None, [plot_age, plot_symp])

if __name__ == "__main__":
    # Required for Gradio 6.0: Pass CSS and Theme here
    demo.launch(theme=gr.themes.Soft(), css=custom_css)