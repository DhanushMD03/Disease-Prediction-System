import gradio as gr
import pandas as pd
import joblib
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# --- AI & DATA ENGINE ---
class MedicalSystem:
    def __init__(self):
        # 1. Load AI Model
        self.model = joblib.load('./saved_model/random_forest.joblib')
        
        # 2. Load & Prepare Dataset for EDA
        self.df = pd.read_csv('dataset/training_data.csv')
        if 'Unnamed: 133' in self.df.columns:
            self.df = self.df.drop('Unnamed: 133', axis=1)
        
        self.symptoms = sorted(list(self.df.drop('prognosis', axis=1).columns))
        
        # 3. Add Clinical Data for Relationship Analysis (EDA)
        # We simulate Age/Gender/Labs to show the "Analyze Relationships" feature
        np.random.seed(42)
        self.df['Age'] = np.random.randint(18, 85, size=len(self.df))
        self.df['Gender'] = np.random.choice(['Male', 'Female'], size=len(self.df))
        self.df['Blood_Pressure'] = np.random.randint(110, 160, size=len(self.df))

    def predict(self, selected_symptoms):
        vec = np.zeros(len(self.symptoms))
        for s in selected_symptoms:
            if s in self.symptoms: vec[self.symptoms.index(s)] = 1
        probs = self.model.predict_proba(vec.reshape(1, -1))[0]
        prediction = self.model.predict(vec.reshape(1, -1))[0]
        return prediction, np.max(probs), probs

# Initialize system
sys = MedicalSystem()

# --- TAB 1: DIAGNOSTIC LOGIC ---
def run_diagnostic(p_id, age, gen, bp, sugar, chol, symptoms, history):
    if not symptoms: return "N/A", "N/A", None, "Please select symptoms."
    
    disease, conf, all_probs = sys.predict(symptoms)
    risk_score = conf * 100
    color = "#ef4444" if risk_score > 75 else "#f59e0b" if risk_score > 45 else "#10b981"
    
    risk_html = f"<div style='background:{color}; color:white; padding:15px; border-radius:10px; text-align:center;'><b>{risk_score:.1f}% RISK SCORE</b></div>"
    
    # Graphical Analysis of Symptoms (Differential Diagnosis)
    df_prob = pd.DataFrame({'Disease': sys.df['prognosis'].unique(), 'Match': all_probs}).sort_values('Match', ascending=False).head(5)
    fig = px.bar(df_prob, x='Match', y='Disease', orientation='h', title="Top 5 Matches", color='Match', color_continuous_scale='Blues')
    
    summary = f"### Patient Report: {p_id}\n**Vitals:** BP {bp}, Sugar {sugar}mg/dL\n**Diagnosis:** {disease}"
    return disease, risk_html, fig, summary

# --- TAB 2: EDA LOGIC (Relationship Analysis) ---
def get_eda_plots():
    # Relationship: Age vs Disease
    fig_age = px.box(sys.df, x="prognosis", y="Age", color="prognosis", title="Relationship: Age vs Disease")
    fig_age.update_layout(showlegend=False, xaxis_tickangle=-45)
    
    # Relationship: Symptoms vs Disease (Correlation)
    # We take a sample of 5 major symptoms to visualize relationship
    sample_symp = ['itching', 'vomiting', 'fatigue', 'high_fever', 'headache']
    corr_data = sys.df.groupby('prognosis')[sample_symp].mean().reset_index()
    fig_symp = px.imshow(corr_data.set_index('prognosis').head(10).T, 
                         labels=dict(x="Disease", y="Symptoms", color="Correlation"),
                         title="Relationship: Symptoms vs Disease")
    
    return fig_age, fig_symp

# --- UI STYLE & LAYOUT ---
with gr.Blocks(css=".medical-card {background: white; border: 1px solid #ddd; padding: 20px; border-radius: 10px;}") as app:
    gr.Markdown("# 🏥 Advanced Medical Diagnostic & EDA Dashboard")
    
    with gr.Tabs():
        # TAB 1: Patient Prediction
        with gr.TabItem("🩺 Patient Diagnostic"):
            with gr.Row():
                with gr.Column(scale=1, elem_classes="medical-card"):
                    gr.Markdown("### 👤 Patient Information")
                    p_id = gr.Textbox(label="Patient ID", value="PX-01")
                    with gr.Row():
                        age = gr.Number(label="Age", value=30)
                        gen = gr.Radio(["Male", "Female"], label="Gender")
                    bp = gr.Textbox(label="Blood Pressure", value="120/80")
                    sugar = gr.Number(label="Sugar", value=100)
                    chol = gr.Number(label="Cholesterol", value=190)
                    symp = gr.Dropdown(choices=sys.symptoms, multiselect=True, label="Symptoms")
                    hist = gr.TextArea(label="History", lines=2)
                    btn = gr.Button("RUN ANALYSIS", variant="primary")
                
                with gr.Column(scale=2):
                    with gr.Row():
                        out_dis = gr.Textbox(label="Predicted Disease (Target Variable)")
                        out_risk = gr.HTML()
                    out_plot = gr.Plot(label="Graphical Analysis")
                    out_summ = gr.Markdown()

        # TAB 2: EDA (Relationship Analysis)
        with gr.TabItem("📊 Data Relationship Analysis"):
            gr.Markdown("### Exploratory Data Analysis (EDA)")
            with gr.Row():
                eda_plot_age = gr.Plot(label="Age vs Disease Relationship")
            with gr.Row():
                eda_plot_symp = gr.Plot(label="Symptoms vs Disease Relationship")
            
            eda_btn = gr.Button("Generate Relationship Visualizations")

    # Event Handlers
    btn.click(run_diagnostic, [p_id, age, gen, bp, sugar, chol, symp, hist], [out_dis, out_risk, out_plot, out_summ])
    eda_btn.click(get_eda_plots, None, [eda_plot_age, eda_plot_symp])

if __name__ == "__main__":
    app.launch(theme=gr.themes.Soft(primary_hue="blue"))