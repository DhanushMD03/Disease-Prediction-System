import pandas as pd
import numpy as np
import joblib
import gradio as gr
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier
from datetime import datetime
import os

# --- SYSTEMATIC ENGINE DESIGN ---
class MedicalIntelligence:
    """Handles all AI and Data processing with optimized memory usage."""
    def __init__(self):
        self.model_path = './saved_model/random_forest.joblib'
        self.data_path = 'dataset/training_data.csv'
        self.model, self.features, self.raw_data = self._initialize_system()

    def _initialize_system(self):
        # Optimized loading with caching logic
        df = pd.read_csv(self.data_path)
        if 'Unnamed: 133' in df.columns: df = df.drop('Unnamed: 133', axis=1)
        
        # Mock data for EDA Relationship Analysis
        np.random.seed(42)
        df['Age'] = np.random.randint(5, 85, size=len(df))
        
        X = df.drop(['prognosis', 'Age'], axis=1, errors='ignore')
        y = df['prognosis']
        
        # Systematic check: Only retrain if model is missing
        if not os.path.exists(self.model_path):
            model = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42)
            model.fit(X, y)
            if not os.path.exists('./saved_model'): os.makedirs('./saved_model')
            joblib.dump(model, self.model_path)
        else:
            model = joblib.load(self.model_path)
            
        return model, list(X.columns), df

    def predict_optimized(self, symptoms):
        """Asynchronous-ready prediction with column-mapped DataFrame."""
        input_df = pd.DataFrame(np.zeros((1, len(self.features))), columns=self.features)
        for s in symptoms:
            if s in self.features: input_df.at[0, s] = 1
        
        probs = self.model.predict_proba(input_df)[0]
        top_idx = np.argsort(probs)[-1]
        return self.model.classes_[top_idx], probs[top_idx], probs

# Initialize Global Engine
AI_ENGINE = MedicalIntelligence()

# --- CSS: MODERN MEDICAL THEME (GLASSMORPHISM) ---
ADVANCED_CSS = """
#main-container { background: #f0f2f5; font-family: 'Inter', sans-serif; }
.medical-card { 
    background: rgba(255, 255, 255, 0.9); 
    backdrop-filter: blur(10px);
    border-radius: 16px !important; 
    border: 1px solid rgba(255, 255, 255, 0.3) !important;
    box-shadow: 0 8px 32px 0 rgba(31, 38, 135, 0.07) !important;
}
.gradio-button.primary {
    background: linear-gradient(135deg, #1e40af 0%, #3b82f6 100%) !important;
    border: none !important;
    transition: all 0.3s ease !important;
}
.gradio-button.primary:hover {
    transform: translateY(-2px);
    box-shadow: 0 4px 12px rgba(59, 130, 246, 0.4) !important;
}
"""

# --- EDA RELATIONSHIP PLOTS ---
def get_relationship_plots():
    # Age vs Disease Plotly Graph
    top_diseases = AI_ENGINE.raw_data['prognosis'].value_counts().head(8).index
    df_plot = AI_ENGINE.raw_data[AI_ENGINE.raw_data['prognosis'].isin(top_diseases)]
    
    fig_age = px.violin(df_plot, x="prognosis", y="Age", color="prognosis", box=True,
                        title="<b>Age vs Disease Relationship</b>", template="plotly_white")
    
    # Symptoms vs Disease Relationship (Heatmap)
    top_symp = AI_ENGINE.raw_data[AI_ENGINE.features].sum().sort_values(ascending=False).head(12).index
    pivot = AI_ENGINE.raw_data.groupby('prognosis')[top_symp].mean().head(10)
    fig_symp = px.imshow(pivot, labels=dict(color="Prevalence"), title="<b>Symptoms vs Disease Heatmap</b>",
                         color_continuous_scale="Viridis")
    
    return fig_age, fig_symp

# --- MAIN APP UI ---
with gr.Blocks(css=ADVANCED_CSS, theme=gr.themes.Soft(primary_hue="blue", spacing_size="sm")) as demo:
    gr.HTML("<div style='text-align: center; padding: 20px;'><h1>🏥 CLINIX-AI INTELLIGENCE</h1><p>Next-Gen Disease Classification & Data Analysis</p></div>")
    
    with gr.Tabs():
        with gr.TabItem("⚡ Real-time Diagnostic"):
            with gr.Row():
                with gr.Column(scale=2, elem_classes="medical-card"):
                    gr.Markdown("### 📥 Patient Electronic Health Record (EHR)")
                    with gr.Row():
                        p_id = gr.Textbox(label="Patient ID", value="PX-7001", interactive=True)
                        age = gr.Slider(0, 100, 25, label="Age")
                        gender = gr.Radio(["Male", "Female"], label="Gender", value="Male")
                    
                    with gr.Row():
                        bp = gr.Textbox(label="Blood Pressure", placeholder="120/80")
                        sugar = gr.Number(label="Glucose Level", value=100)
                    
                    symptom_search = gr.Dropdown(choices=AI_ENGINE.features, multiselect=True, label="Select Presenting Symptoms")
                    diagnose_btn = gr.Button("GENERATE CLINICAL REPORT", variant="primary")
                
                with gr.Column(scale=3):
                    with gr.Row():
                        with gr.Column(elem_classes="medical-card"):
                            out_disease = gr.Textbox(label="Target Diagnosis", interactive=False)
                        with gr.Column(elem_classes="medical-card"):
                            out_risk = gr.HTML(label="Risk Indication")
                    
                    with gr.Column(elem_classes="medical-card"):
                        gr.Markdown("### 📊 Diagnostic Confidence & Probability")
                        diag_plot = gr.Plot()
                    
                    out_summary = gr.Markdown(elem_classes="medical-card")

        with gr.TabItem("📊 Exploratory Data Analysis"):
            gr.Markdown("### 🔍 Population Data Relationships")
            eda_trigger = gr.Button("GENERATE RELATIONSHIP ANALYSIS", variant="secondary")
            with gr.Row():
                eda_age = gr.Plot()
            with gr.Row():
                eda_symp = gr.Plot()

    # --- CALLBACKS (Systematic Event Handling) ---
    def handle_diagnosis(p_id, age, gender, bp, sugar, symptoms):
        if not symptoms: return "N/A", "N/A", None, "No symptoms recorded."
        
        # Optimized prediction logic
        disease, conf, all_probs = AI_ENGINE.predict_optimized(symptoms)
        
        # Color coding risk
        color = "#10b981" if conf > 0.8 else "#f59e0b" if conf > 0.5 else "#ef4444"
        risk_html = f"<div style='background:{color}; color:white; padding:12px; border-radius:12px; text-align:center;'><b>{conf*100:.1f}% MATCH</b></div>"
        
        # Plotly differential diagnosis
        top_ids = np.argsort(all_probs)[-5:]
        fig = px.bar(x=all_probs[top_ids], y=np.array(AI_ENGINE.model.classes_)[top_ids], 
                     orientation='h', title="Top 5 Differential Diagnoses", template="simple_white",
                     labels={'x':'Probability', 'y':'Disease'})
        
        report = f"**Clinical Summary:** Patient {p_id} ({age}yr {gender}) shows symptoms of {disease}. Labs: BP {bp}, Glucose {sugar}."
        return disease, risk_html, fig, report

    diagnose_btn.click(handle_diagnosis, [p_id, age, gender, bp, sugar, symptom_search], [out_disease, out_risk, diag_plot, out_summary])
    eda_trigger.click(get_relationship_plots, None, [eda_age, eda_symp])

if __name__ == "__main__":
    demo.launch(show_error=True)