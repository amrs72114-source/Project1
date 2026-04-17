import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, roc_curve, accuracy_score, f1_score
)

# ─────────────────────────────────────────────
# Page Config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Exam Score Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# Custom CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Sora:wght@300;400;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

  html, body, [class*="css"] { font-family: 'Sora', sans-serif; }

  .stApp { background: #0d1117; color: #e6edf3; }

  /* Sidebar */
  section[data-testid="stSidebar"] {
    background: #161b22;
    border-right: 1px solid #30363d;
  }
  section[data-testid="stSidebar"] * { color: #e6edf3 !important; }

  /* Cards */
  .metric-card {
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 12px;
    padding: 20px 24px;
    text-align: center;
    transition: border-color 0.2s;
  }
  .metric-card:hover { border-color: #58a6ff; }
  .metric-card .value {
    font-size: 2rem; font-weight: 700;
    font-family: 'JetBrains Mono', monospace;
    color: #58a6ff;
  }
  .metric-card .label {
    font-size: 0.78rem; color: #8b949e;
    text-transform: uppercase; letter-spacing: 0.08em; margin-top: 4px;
  }

  /* Result banners */
  .result-pass {
    background: linear-gradient(135deg, #0d3321, #145a32);
    border: 1px solid #2ecc71; border-radius: 16px;
    padding: 32px; text-align: center;
  }
  .result-fail {
    background: linear-gradient(135deg, #3d0c0c, #641212);
    border: 1px solid #e74c3c; border-radius: 16px;
    padding: 32px; text-align: center;
  }
  .result-emoji { font-size: 3.5rem; }
  .result-label { font-size: 2rem; font-weight: 700; margin: 8px 0 4px; }
  .result-sub   { font-size: 0.9rem; color: #8b949e; }

  /* Section headers */
  .section-header {
    font-size: 0.72rem; font-weight: 600; letter-spacing: 0.12em;
    text-transform: uppercase; color: #58a6ff;
    margin: 24px 0 12px; padding-bottom: 6px;
    border-bottom: 1px solid #21262d;
  }

  /* Prob bar */
  .prob-bar-wrap { background: #21262d; border-radius: 8px; overflow: hidden; height: 10px; margin: 6px 0; }
  .prob-bar-fill-pass { height: 100%; background: linear-gradient(90deg, #2ecc71, #27ae60); border-radius: 8px; transition: width 0.5s ease; }
  .prob-bar-fill-fail { height: 100%; background: linear-gradient(90deg, #e74c3c, #c0392b); border-radius: 8px; transition: width 0.5s ease; }

  div[data-testid="stSlider"] > div { color: #e6edf3; }
  .stSelectbox label, .stSlider label { color: #8b949e !important; font-size: 0.82rem !important; }
  h1, h2, h3 { color: #e6edf3; }
  .stTabs [data-baseweb="tab"] { color: #8b949e; }
  .stTabs [aria-selected="true"] { color: #58a6ff !important; border-bottom-color: #58a6ff !important; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# Encoding helpers
# ─────────────────────────────────────────────
ORDINAL = {
    'Parental_Involvement':       {'Low': 0, 'Medium': 1, 'High': 2},
    'Access_to_Resources':        {'Low': 0, 'Medium': 1, 'High': 2},
    'Motivation_Level':           {'Low': 0, 'Medium': 1, 'High': 2},
    'Attendance_Group':           {'<60%': 0, '60-75%': 1, '75-85%': 2, '>85%': 3},
}
BINARY = {
    'Extracurricular_Activities': {'No': 0, 'Yes': 1},
    'Learning_Disabilities':      {'No': 0, 'Yes': 1},
    'Gender':                     {'Female': 0, 'Male': 1},
}

def encode_student(raw: dict, feature_cols) -> pd.DataFrame:
    enc = raw.copy()
    for col, m in {**ORDINAL, **BINARY}.items():
        enc[col] = m[enc[col]]
    peer = enc.pop('Peer_Influence')
    enc['Peer_Influence_Neutral']  = 1 if peer == 'Neutral'  else 0
    enc['Peer_Influence_Positive'] = 1 if peer == 'Positive' else 0
    return pd.DataFrame([enc])[feature_cols]

# ─────────────────────────────────────────────
# Model Training (cached)
# ─────────────────────────────────────────────
@st.cache_resource(show_spinner="Training models on your data…")
def train_pipeline(path: str):
    df = pd.read_csv(path)
    df['Target'] = (df['Exam_Score'] >= 65).astype(int)
    df.drop(columns=['Exam_Score', 'Pass_Fail', 'Pass_Fail_Label'], inplace=True)

    for col, m in {**ORDINAL, **BINARY}.items():
        df[col] = df[col].map(m)
    df = pd.get_dummies(df, columns=['Peer_Influence'], drop_first=True)

    X = df.drop(columns=['Target'])
    y = df['Target']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Decision Tree':       DecisionTreeClassifier(max_depth=6, random_state=42),
        'Random Forest':       RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42, n_jobs=-1),
        'Gradient Boosting':   GradientBoostingClassifier(n_estimators=200, max_depth=5, learning_rate=0.05, random_state=42),
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = {}
    for name, model in models.items():
        Xtr = X_train_sc if name == 'Logistic Regression' else X_train
        Xte = X_test_sc  if name == 'Logistic Regression' else X_test
        model.fit(Xtr, y_train)
        preds  = model.predict(Xte)
        probas = model.predict_proba(Xte)[:, 1]
        cv_s   = cross_val_score(model, Xtr, y_train, cv=cv, scoring='accuracy')
        results[name] = dict(
            model=model, preds=preds, probas=probas,
            acc=accuracy_score(y_test, preds),
            f1=f1_score(y_test, preds),
            auc=roc_auc_score(y_test, probas),
            cv_mean=cv_s.mean(), cv_std=cv_s.std(),
            cm=confusion_matrix(y_test, preds),
            report=classification_report(y_test, preds, target_names=['Fail', 'Pass'], output_dict=True),
            Xte=Xte,
        )
    return results, scaler, X.columns.tolist(), X_train, X_test, y_train, y_test, y

# ─────────────────────────────────────────────
# Sidebar — data upload & model select
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🎓 Exam Predictor")
    st.markdown("---")
    uploaded = st.file_uploader("Upload cleaned_data.csv", type="csv")
    st.markdown("---")
    st.markdown('<div class="section-header">Model Selection</div>', unsafe_allow_html=True)
    MODEL_NAMES = ['Logistic Regression', 'Decision Tree', 'Random Forest', 'Gradient Boosting']
    chosen_model = st.selectbox("Active model", MODEL_NAMES, index=0)
    st.markdown("---")
    st.markdown('<div style="font-size:0.75rem;color:#8b949e;">Pass threshold: Exam Score ≥ 65</div>', unsafe_allow_html=True)

# ─────────────────────────────────────────────
# Guard: need data
# ─────────────────────────────────────────────
if uploaded is None:
    st.markdown("""
    <div style="text-align:center;padding:80px 0;">
      <div style="font-size:4rem;">📂</div>
      <h2 style="color:#58a6ff;margin:16px 0 8px;">Upload your dataset to begin</h2>
      <p style="color:#8b949e;">Drop <code>cleaned_data.csv</code> in the sidebar to train models and start predicting.</p>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

# Save uploaded file temporarily
import tempfile, os
with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
    tmp.write(uploaded.getvalue())
    tmp_path = tmp.name

results, scaler, feature_cols, X_train, X_test, y_train, y_test, y_all = train_pipeline(tmp_path)

# ─────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────
st.markdown("# 🎓 Exam Pass/Fail Classifier")
st.markdown('<p style="color:#8b949e;margin-top:-12px;">Predict whether a student passes (score ≥ 65) using machine learning</p>', unsafe_allow_html=True)
st.markdown("---")

# ─────────────────────────────────────────────
# Tabs
# ─────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["🔮  Predict", "📊  Model Performance", "📈  Data Insights"])

# ══════════════════════════════════════════════
# TAB 1 — PREDICT
# ══════════════════════════════════════════════
with tab1:
    st.markdown("### Enter Student Details")
    st.markdown('<p style="color:#8b949e;font-size:0.85rem;">Adjust the fields below and click Predict.</p>', unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown('<div class="section-header">Academic</div>', unsafe_allow_html=True)
        hours       = st.slider("Hours Studied / week", 1, 44, 20)
        attendance  = st.slider("Attendance (%)", 60, 100, 85)
        prev_scores = st.slider("Previous Scores", 40, 100, 70)
        tutoring    = st.slider("Tutoring Sessions / month", 0, 8, 2)

    with c2:
        st.markdown('<div class="section-header">Lifestyle</div>', unsafe_allow_html=True)
        sleep    = st.slider("Sleep Hours / night", 4, 10, 7)
        physical = st.slider("Physical Activity (hrs/week)", 0, 6, 3)
        extra    = st.selectbox("Extracurricular Activities", ['Yes', 'No'])
        stress   = st.slider("Stress Proxy", 0.07, 0.84, 0.45, step=0.01,
                             help="Composite stress score (0=low, 0.84=high)")

    with c3:
        st.markdown('<div class="section-header">Environment</div>', unsafe_allow_html=True)
        parental  = st.selectbox("Parental Involvement",  ['Low', 'Medium', 'High'], index=2)
        resources = st.selectbox("Access to Resources",   ['Low', 'Medium', 'High'], index=1)
        motivation= st.selectbox("Motivation Level",      ['Low', 'Medium', 'High'], index=2)
        peer      = st.selectbox("Peer Influence",        ['Positive', 'Neutral', 'Negative'])
        ld        = st.selectbox("Learning Disabilities", ['No', 'Yes'])
        gender    = st.selectbox("Gender",                ['Male', 'Female'])

    # Attendance group auto-derive
    if attendance < 60:   att_grp = '<60%'
    elif attendance < 75: att_grp = '60-75%'
    elif attendance < 85: att_grp = '75-85%'
    else:                 att_grp = '>85%'

    st.markdown("---")
    predict_btn = st.button("🔮 Predict", use_container_width=True, type="primary")

    if predict_btn:
        raw = dict(
            Hours_Studied=hours, Attendance=attendance, Parental_Involvement=parental,
            Access_to_Resources=resources, Extracurricular_Activities=extra,
            Sleep_Hours=sleep, Previous_Scores=prev_scores, Motivation_Level=motivation,
            Tutoring_Sessions=tutoring, Peer_Influence=peer, Physical_Activity=physical,
            Learning_Disabilities=ld, Gender=gender, Stress_Proxy=stress,
            Attendance_Group=att_grp,
        )
        input_df = encode_student(raw, feature_cols)
        model = results[chosen_model]['model']
        if chosen_model == 'Logistic Regression':
            inp = scaler.transform(input_df)
        else:
            inp = input_df

        pred  = model.predict(inp)[0]
        proba = model.predict_proba(inp)[0]
        pass_p, fail_p = proba[1]*100, proba[0]*100

        r1, r2, r3 = st.columns([2, 1, 1])
        with r1:
            if pred == 1:
                st.markdown(f"""
                <div class="result-pass">
                  <div class="result-emoji">✅</div>
                  <div class="result-label" style="color:#2ecc71;">PASS</div>
                  <div class="result-sub">Student is predicted to pass the exam</div>
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="result-fail">
                  <div class="result-emoji">❌</div>
                  <div class="result-label" style="color:#e74c3c;">FAIL</div>
                  <div class="result-sub">Student is predicted to fail the exam</div>
                </div>""", unsafe_allow_html=True)

        with r2:
            st.markdown('<div class="metric-card"><div class="value" style="color:#2ecc71;">{:.1f}%</div><div class="label">Pass Probability</div></div>'.format(pass_p), unsafe_allow_html=True)
        with r3:
            st.markdown('<div class="metric-card"><div class="value" style="color:#e74c3c;">{:.1f}%</div><div class="label">Fail Probability</div></div>'.format(fail_p), unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(f"""
        <div style="background:#161b22;border:1px solid #30363d;border-radius:12px;padding:20px;">
          <div style="font-size:0.75rem;color:#8b949e;text-transform:uppercase;letter-spacing:0.1em;margin-bottom:12px;">Confidence Breakdown</div>
          <div style="display:flex;justify-content:space-between;margin-bottom:4px;">
            <span style="font-size:0.85rem;color:#2ecc71;">Pass</span>
            <span style="font-family:'JetBrains Mono',monospace;color:#2ecc71;">{pass_p:.1f}%</span>
          </div>
          <div class="prob-bar-wrap"><div class="prob-bar-fill-pass" style="width:{pass_p}%"></div></div>
          <div style="display:flex;justify-content:space-between;margin:10px 0 4px;">
            <span style="font-size:0.85rem;color:#e74c3c;">Fail</span>
            <span style="font-family:'JetBrains Mono',monospace;color:#e74c3c;">{fail_p:.1f}%</span>
          </div>
          <div class="prob-bar-wrap"><div class="prob-bar-fill-fail" style="width:{fail_p}%"></div></div>
          <div style="margin-top:16px;font-size:0.75rem;color:#8b949e;">Model: {chosen_model}</div>
        </div>
        """, unsafe_allow_html=True)

# ══════════════════════════════════════════════
# TAB 2 — MODEL PERFORMANCE
# ══════════════════════════════════════════════
with tab2:
    st.markdown("### Model Comparison")

    # Summary metric cards
    cols = st.columns(4)
    metrics_order = ['Accuracy', 'F1 Score', 'ROC-AUC', 'CV Accuracy']
    for i, (name, r) in enumerate(results.items()):
        highlight = "color:#f0c040;" if name == chosen_model else ""
        with cols[i]:
            st.markdown(f"""
            <div class="metric-card" style="{'border-color:#f0c040;' if name==chosen_model else ''}">
              <div style="font-size:0.7rem;color:#8b949e;text-transform:uppercase;letter-spacing:0.1em;margin-bottom:8px;">
                {name}{'  ★' if name==chosen_model else ''}
              </div>
              <div style="{highlight}font-family:'JetBrains Mono',monospace;">
                <div style="font-size:1.3rem;font-weight:700;">{r['acc']*100:.1f}%</div>
                <div style="font-size:0.75rem;color:#8b949e;margin:2px 0;">Accuracy</div>
                <div style="font-size:1.1rem;">{r['auc']*100:.1f}%</div>
                <div style="font-size:0.75rem;color:#8b949e;margin:2px 0;">ROC-AUC</div>
                <div style="font-size:1.1rem;">{r['f1']*100:.1f}%</div>
                <div style="font-size:0.75rem;color:#8b949e;">F1 Score</div>
              </div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    BG = '#0d1117'
    plt.rcParams.update({'text.color': '#e6edf3', 'axes.labelcolor': '#8b949e',
                         'xtick.color': '#8b949e', 'ytick.color': '#8b949e'})

    fig, axes = plt.subplots(1, 3, figsize=(18, 5), facecolor=BG)

    # — ROC curves
    ax = axes[0]
    ax.set_facecolor(BG)
    colors = ['#58a6ff', '#f0c040', '#2ecc71', '#e74c3c']
    for (name, r), c in zip(results.items(), colors):
        fpr, tpr, _ = roc_curve(y_test, r['probas'])
        lw = 2.5 if name == chosen_model else 1.2
        ax.plot(fpr, tpr, color=c, lw=lw, label=f"{name} ({r['auc']:.3f})",
                alpha=1.0 if name == chosen_model else 0.5)
    ax.plot([0,1],[0,1], 'w--', lw=0.8, alpha=0.3)
    ax.set_xlabel('False Positive Rate'); ax.set_ylabel('True Positive Rate')
    ax.set_title('ROC Curves', color='#e6edf3', fontweight='bold')
    ax.legend(fontsize=8, facecolor='#161b22', edgecolor='#30363d', labelcolor='#e6edf3')
    for spine in ax.spines.values(): spine.set_edgecolor('#30363d')

    # — Confusion matrix (chosen model)
    ax = axes[1]
    ax.set_facecolor(BG)
    cm = results[chosen_model]['cm']
    cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100
    sns.heatmap(cm_pct, annot=True, fmt='.1f', cmap='Blues',
                xticklabels=['Fail','Pass'], yticklabels=['Fail','Pass'],
                ax=ax, linewidths=0.5, cbar=False,
                annot_kws={'color': '#e6edf3', 'fontsize': 13})
    ax.set_title(f'Confusion Matrix\n({chosen_model})', color='#e6edf3', fontweight='bold')
    ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')

    # — Feature importance (best tree model)
    best_tree = max(
        {n: r for n, r in results.items() if n != 'Logistic Regression'},
        key=lambda n: results[n]['auc']
    )
    ax = axes[2]
    ax.set_facecolor(BG)
    imp = results[best_tree]['model'].feature_importances_
    feat_s = pd.Series(imp, index=feature_cols).sort_values().tail(10)
    colors_fi = ['#58a6ff' if v == feat_s.max() else '#30363d' for v in feat_s.values]
    ax.barh(feat_s.index, feat_s.values, color=colors_fi, edgecolor='none')
    ax.set_title(f'Feature Importance\n({best_tree})', color='#e6edf3', fontweight='bold')
    ax.set_xlabel('Importance')
    for spine in ax.spines.values(): spine.set_edgecolor('#30363d')

    fig.tight_layout(pad=2)
    st.pyplot(fig)
    plt.close(fig)

    # Classification report table
    st.markdown("### Classification Report")
    report = results[chosen_model]['report']
    rdf = pd.DataFrame(report).T.iloc[:2].round(3)
    rdf.index = ['Fail (0)', 'Pass (1)']
    st.dataframe(rdf[['precision','recall','f1-score','support']].style.format({
        'precision': '{:.3f}', 'recall': '{:.3f}', 'f1-score': '{:.3f}', 'support': '{:.0f}'
    }).background_gradient(cmap='Blues', subset=['precision','recall','f1-score']), use_container_width=True)

# ══════════════════════════════════════════════
# TAB 3 — DATA INSIGHTS
# ══════════════════════════════════════════════
with tab3:
    st.markdown("### Dataset Overview")
    df_raw = pd.read_csv(tmp_path)

    c1, c2, c3, c4 = st.columns(4)
    for col, val, label in [
        (c1, len(df_raw),                          "Total Students"),
        (c2, int((df_raw['Exam_Score']>=65).sum()), "Passing Students"),
        (c3, int((df_raw['Exam_Score']<65).sum()),  "Failing Students"),
        (c4, f"{df_raw['Exam_Score'].mean():.1f}",  "Mean Exam Score"),
    ]:
        with col:
            col.markdown(f'<div class="metric-card"><div class="value">{val}</div><div class="label">{label}</div></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    fig2, axes2 = plt.subplots(1, 3, figsize=(18, 4.5), facecolor=BG)
    plt.rcParams.update({'text.color': '#e6edf3'})

    # Exam score distribution
    ax = axes2[0]; ax.set_facecolor(BG)
    ax.hist(df_raw['Exam_Score'], bins=30, color='#58a6ff', alpha=0.8, edgecolor='none')
    ax.axvline(65, color='#e74c3c', lw=2, linestyle='--', label='Pass threshold (65)')
    ax.set_xlabel('Exam Score'); ax.set_ylabel('Count')
    ax.set_title('Exam Score Distribution', color='#e6edf3', fontweight='bold')
    ax.legend(facecolor='#161b22', edgecolor='#30363d', labelcolor='#e6edf3')
    for spine in ax.spines.values(): spine.set_edgecolor('#30363d')

    # Hours studied vs exam score
    ax = axes2[1]; ax.set_facecolor(BG)
    pass_mask = df_raw['Exam_Score'] >= 65
    ax.scatter(df_raw.loc[~pass_mask, 'Hours_Studied'], df_raw.loc[~pass_mask, 'Exam_Score'],
               alpha=0.4, s=15, color='#e74c3c', label='Fail')
    ax.scatter(df_raw.loc[pass_mask,  'Hours_Studied'], df_raw.loc[pass_mask,  'Exam_Score'],
               alpha=0.4, s=15, color='#2ecc71', label='Pass')
    ax.axhline(65, color='#f0c040', lw=1.5, linestyle='--')
    ax.set_xlabel('Hours Studied'); ax.set_ylabel('Exam Score')
    ax.set_title('Hours Studied vs Exam Score', color='#e6edf3', fontweight='bold')
    ax.legend(facecolor='#161b22', edgecolor='#30363d', labelcolor='#e6edf3')
    for spine in ax.spines.values(): spine.set_edgecolor('#30363d')

    # Attendance vs pass rate
    ax = axes2[2]; ax.set_facecolor(BG)
    grp_order = ['<60%', '60-75%', '75-85%', '>85%']
    pass_rates = [df_raw.loc[df_raw['Attendance_Group']==g, 'Exam_Score'].ge(65).mean()*100
                  for g in grp_order]
    bars = ax.bar(grp_order, pass_rates, color=['#e74c3c','#e67e22','#f0c040','#2ecc71'],
                  edgecolor='none', width=0.5)
    for bar, val in zip(bars, pass_rates):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+1,
                f'{val:.0f}%', ha='center', color='#e6edf3', fontsize=10)
    ax.set_xlabel('Attendance Group'); ax.set_ylabel('Pass Rate (%)')
    ax.set_title('Pass Rate by Attendance Group', color='#e6edf3', fontweight='bold')
    ax.set_ylim(0, 110)
    for spine in ax.spines.values(): spine.set_edgecolor('#30363d')

    fig2.tight_layout(pad=2)
    st.pyplot(fig2)
    plt.close(fig2)

    with st.expander("📄 Show raw data sample"):
        st.dataframe(df_raw.head(20), use_container_width=True)

os.unlink(tmp_path)
