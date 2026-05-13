import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import joblib
import gradio as gr
import plotly.express as px
import plotly.graph_objects as go
import os

# ==========================================
# 1. THE AUTOMATIC MODEL FIX (SYNCING BRAIN)
# ==========================================
def train_and_sync():
    print("Initializing System & Training Model...")
    df = pd.read_csv('dataset/training_data.csv')
    if 'Unnamed: 133' in df.columns:
        df = df.drop('Unnamed: 133', axis=1)
    
    # Simulate Age and Gender for EDA purposes
    np.random.seed(42)
    df['Age'] = np.random.randint(5, 85, size=len(df))
    df['Gender'] = np.random.choice(['Male', 'Female'], size=len(df))
    
    X = df.drop(['prognosis', 'Age', 'Gender'], axis=1, errors='ignore')
    y = df['prognosis']
    
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)
    
    if not os.path.exists('./saved_model'): os.makedirs('./saved_model')
    joblib.dump(model, './saved_model/random_forest.joblib')
    
    return model, list(X.columns), df

# Load Engine
model, symptoms_list, full_dataset = train_and_sync()

# ==========================================
# 2. EDA LOGIC: ANALYZE RELATIONSHIPS
# ==========================================
def run_relationship_analysis():
    # --- Relationship 1: Age vs Disease ---
    # We take a subset of common diseases for clarity
    subset_diseases = full_dataset['prognosis'].value_counts().head(10).index
    df_subset = full_dataset[full_dataset['prognosis'].isin(subset_diseases)]
    
    fig_age = px.box(
        df_subset, 
        x="prognosis", 
        y="Age", 
        color="prognosis",
        title="<b>Analyze Relationship: Age vs Disease</b>",
        labels={'prognosis': 'Disease Type', 'Age': 'Patient Age'},
        points="all" # Shows individual data points
    )
    fig_age.update_layout(showlegend=False, xaxis_tickangle=-45)

    # --- Relationship 2: Symptoms vs Disease ---
    # We create a correlation heatmap for the top 10 symptoms and top 10 diseases
    top_10_symp = full_dataset[symptoms_list].sum().sort_values(ascending=False).head(10).index
    pivot_table = full_dataset.groupby('prognosis')[top_10_symp].mean().head(10)
    
    fig_symp = px.imshow(
        pivot_table,
        labels=dict(x="Symptoms", y="Disease", color="Prevalence"),
        x=top_10_symp,
        y=pivot_table.index,
        title="<b>Analyze Relationship: Symptoms vs Disease (Heatmap)</b>",
        color_continuous_scale='YlGnBu'
    )
    
    return fig_age, fig_symp

# ==========================================
# 3. DIAGNOSTIC LOGIC
# ==========================================
def predict_disease(p_id, age, gender, bp, sugar, symptoms):
    if not symptoms: return "N/A", "N/A", None, "Select symptoms."

    input_df = pd.DataFrame(np.zeros((1, len(symptoms_list))), columns=symptoms_list)
    for s in symptoms:
        if s in symptoms_list: input_df.at[0, s] = 1
            
    prediction = model.predict(input_df)[0]
    probs = model.predict_proba(input_df)[0]
    conf = np.max(probs) * 100

    color = "#ef4444" if conf > 75 else "#f59e0b" if conf > 45 else "#10b981"
    risk_html = f"<div style='background:{color}; color:white; padding:15px; border-radius:10px; text-align:center;'><b>{conf:.1f}% Match</b></div>"

    fig = px.bar(x=[conf], y=[prediction], orientation='h', range_x=[0, 100], title="Prediction Confidence")
    summary = f"### Patient {p_id} Report\nTarget Variable: **{prediction}**"
    
    return prediction, risk_html, fig, summary

# ==========================================
# 4. STYLISH INTERFACE
# ==========================================
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🏥 Advanced Medical Analytics & Diagnostic System")
    
    with gr.Tabs():
        # Tab 1: Live Patient Prediction
        with gr.TabItem("🩺 Diagnostic Dashboard"):
            with gr.Row():
                with gr.Column(scale=1):
                    p_id = gr.Textbox(label="Patient ID", value="PX-101")
                    age_in = gr.Number(label="Age", value=25)
                    gen_in = gr.Radio(["Male", "Female"], label="Gender")
                    bp_in = gr.Textbox(label="BP (Sys/Dia)", value="120/80")
                    sug_in = gr.Number(label="Sugar Level", value=100)
                    sym_in = gr.Dropdown(choices=symptoms_list, multiselect=True, label="Symptoms")
                    btn_run = gr.Button("RUN DIAGNOSIS", variant="primary")
                
                with gr.Column(scale=2):
                    with gr.Row():
                        out_target = gr.Textbox(label="Disease (Target Variable)")
                        out_risk = gr.HTML(label="Risk Indication")
                    out_plot = gr.Plot()
                    out_summ = gr.Markdown()

        # Tab 2: Exploratory Data Analysis (EDA)
        with gr.TabItem("📊 Exploratory Data Analysis (EDA)"):
            gr.Markdown("### Analyze Dataset Relationships & Visualizations")
            eda_btn = gr.Button("🔄 Generate Relationship Visualizations", variant="secondary")
            
            with gr.Row():
                plot_age_disease = gr.Plot() # Age vs Disease
            with gr.Row():
                plot_symp_disease = gr.Plot() # Symptoms vs Disease

    # Connections
    btn_run.click(predict_disease, [p_id, age_in, gen_in, bp_in, sug_in, sym_in], [out_target, out_risk, out_plot, out_summ])
    eda_btn.click(run_relationship_analysis, None, [plot_age_disease, plot_symp_disease])

if __name__ == "__main__":
    demo.launch()