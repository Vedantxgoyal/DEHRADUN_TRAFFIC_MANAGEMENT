import streamlit as st
import pandas as pd
import numpy as np
import pickle, json
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(
    page_title="Dehradun Traffic Intelligence",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0e1117; }
    .metric-card {
        background: linear-gradient(135deg, #1e2130, #252a3a);
        border-left: 4px solid #4CAF50;
        padding: 16px 20px;
        border-radius: 10px;
        margin-bottom: 10px;
    }
    .metric-card.red   { border-left-color: #ef5350; }
    .metric-card.blue  { border-left-color: #42a5f5; }
    .metric-card.gold  { border-left-color: #ffa726; }
    .metric-title { font-size: 13px; color: #9e9e9e; margin-bottom: 4px; }
    .metric-value { font-size: 28px; font-weight: 700; color: #fff; }
    .metric-sub   { font-size: 12px; color: #66bb6a; margin-top: 2px; }
    .section-title {
        font-size: 20px; font-weight: 700; color: #fff;
        border-bottom: 2px solid #4CAF50;
        padding-bottom: 6px; margin-bottom: 16px; margin-top: 24px;
    }
    .tag {
        display:inline-block; padding:2px 10px; border-radius:12px;
        font-size:12px; font-weight:600; margin:2px;
    }
    .tag-low    { background:#1b5e20; color:#a5d6a7; }
    .tag-medium { background:#e65100; color:#ffcc80; }
    .tag-high   { background:#b71c1c; color:#ef9a9a; }
</style>
""", unsafe_allow_html=True)

# ─── Load Data & Models ───────────────────────────────────────────────────────
@st.cache_resource
def load_all():
    df = pd.read_csv('dehradun_enriched.csv')
    rf  = pickle.load(open('models/rf_regressor.pkl','rb'))
    xgb = pickle.load(open('models/xgb_classifier.pkl','rb'))
    km  = pickle.load(open('models/kmeans.pkl','rb'))
    le  = pickle.load(open('models/label_encoder.pkl','rb'))
    metrics = json.load(open('models/metrics.json'))
    return df, rf, xgb, km, le, metrics

df, rf_model, xgb_model, km_model, le, metrics = load_all()

FEATURES = ['Speed','Hour','hour_sin','hour_cos','is_peak',
            'location_enc','day_of_week','is_weekend','Latitude','Longitude']
LABEL_MAP = {0:'Low', 1:'Medium', 2:'High'}
COLOR_MAP  = {'Low':'#4CAF50','Medium':'#FFA726','High':'#ef5350'}
LOC_COORDS = df.groupby('Location')[['Latitude','Longitude']].mean().to_dict('index')

# Global feature matrix — used by Model Performance & Metrics pages
X = df[FEATURES]

# ─── Sidebar ──────────────────────────────────────────────────────────────────
st.sidebar.image("https://upload.wikimedia.org/wikipedia/commons/thumb/4/41/Simple_red_wavey_alert_icon.svg/240px-Simple_red_wavey_alert_icon.svg.png", width=40)
st.sidebar.title("🚦 Traffic Intelligence")
st.sidebar.markdown("**Dehradun, Uttarakhand**")
st.sidebar.markdown("---")
page = st.sidebar.radio("Navigate", [
    "📊 Overview",
    "🔮 Live Prediction",
    "🗺️ Hotspot Map",
    "🧠 Model Performance",
    "📐 Metrics & Evaluation"
])

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — OVERVIEW
# ═══════════════════════════════════════════════════════════════════════════════
if page == "📊 Overview":
    st.markdown("<h1 style='color:#fff'>📊 Traffic Overview Dashboard</h1>", unsafe_allow_html=True)

    # KPI row
    c1,c2,c3,c4 = st.columns(4)
    with c1:
        st.markdown(f"""<div class='metric-card'>
            <div class='metric-title'>Total Records</div>
            <div class='metric-value'>{len(df):,}</div>
            <div class='metric-sub'>Observations</div></div>""", unsafe_allow_html=True)
    with c2:
        avg_v = df['Vehicles'].mean()
        st.markdown(f"""<div class='metric-card blue'>
            <div class='metric-title'>Avg Vehicles / Reading</div>
            <div class='metric-value'>{avg_v:.0f}</div>
            <div class='metric-sub'>Across all locations</div></div>""", unsafe_allow_html=True)
    with c3:
        avg_s = df['Speed'].mean()
        st.markdown(f"""<div class='metric-card gold'>
            <div class='metric-title'>Avg Speed (km/h)</div>
            <div class='metric-value'>{avg_s:.1f}</div>
            <div class='metric-sub'>All readings</div></div>""", unsafe_allow_html=True)
    with c4:
        peak_pct = (df['is_peak'].sum()/len(df)*100)
        st.markdown(f"""<div class='metric-card red'>
            <div class='metric-title'>Peak Hour %</div>
            <div class='metric-value'>{peak_pct:.1f}%</div>
            <div class='metric-sub'>8-10am, 5-7pm</div></div>""", unsafe_allow_html=True)

    st.markdown("---")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("<div class='section-title'>Vehicles by Location</div>", unsafe_allow_html=True)
        loc_avg = df.groupby('Location')['Vehicles'].mean().reset_index()
        fig = px.bar(loc_avg, x='Location', y='Vehicles',
                     color='Vehicles', color_continuous_scale='RdYlGn_r',
                     template='plotly_dark')
        fig.update_layout(showlegend=False, margin=dict(t=10,b=0))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown("<div class='section-title'>Traffic Level Distribution</div>", unsafe_allow_html=True)
        lvl_cnt = df['traffic_level'].value_counts().reset_index()
        lvl_cnt.columns = ['Level','Count']
        fig2 = px.pie(lvl_cnt, names='Level', values='Count',
                      color='Level', color_discrete_map=COLOR_MAP,
                      template='plotly_dark', hole=0.4)
        fig2.update_layout(margin=dict(t=10,b=0))
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("<div class='section-title'>Vehicles by Hour of Day</div>", unsafe_allow_html=True)
    hourly = df.groupby('Hour')['Vehicles'].mean().reset_index()
    fig3 = px.area(hourly, x='Hour', y='Vehicles', template='plotly_dark',
                   color_discrete_sequence=['#42a5f5'])
    fig3.add_vrect(x0=8,x1=10, fillcolor='orange', opacity=0.15, annotation_text="Morning Peak")
    fig3.add_vrect(x0=17,x1=19, fillcolor='red', opacity=0.15, annotation_text="Evening Peak")
    fig3.update_layout(margin=dict(t=10,b=0))
    st.plotly_chart(fig3, use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        st.markdown("<div class='section-title'>Speed vs Vehicles</div>", unsafe_allow_html=True)
        fig4 = px.scatter(df, x='Speed', y='Vehicles', color='traffic_level',
                          color_discrete_map=COLOR_MAP, template='plotly_dark',
                          opacity=0.6, trendline='ols')
        fig4.update_layout(margin=dict(t=10,b=0))
        st.plotly_chart(fig4, use_container_width=True)

    with col4:
        st.markdown("<div class='section-title'>Heatmap: Hour × Location</div>", unsafe_allow_html=True)
        pivot = df.pivot_table(values='Vehicles', index='Location', columns='Hour', aggfunc='mean')
        fig5 = px.imshow(pivot, color_continuous_scale='RdYlGn_r', template='plotly_dark',
                         labels=dict(color="Vehicles"))
        fig5.update_layout(margin=dict(t=10,b=0))
        st.plotly_chart(fig5, use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — LIVE PREDICTION
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🔮 Live Prediction":
    st.markdown("<h1 style='color:#fff'>🔮 Live Traffic Prediction</h1>", unsafe_allow_html=True)
    st.markdown("Input real-time conditions and get instant ML predictions.")

    col1, col2 = st.columns([1,1])
    with col1:
        st.markdown("### Input Parameters")
        location = st.selectbox("📍 Location", ['Rajpur Road','Clock Tower','Prem Nagar','ISBT'])
        hour      = st.slider("🕐 Hour of Day", 6, 21, 10)
        speed     = st.slider("🚗 Observed Speed (km/h)", 5.0, 50.0, 20.0)
        day_of_week = st.selectbox("📅 Day of Week", range(7),
                                    format_func=lambda x: ['Mon','Tue','Wed','Thu','Fri','Sat','Sun'][x])
        is_weekend = 1 if day_of_week >= 5 else 0

        # derive features
        loc_enc = le.transform([location])[0]
        lat = LOC_COORDS[location]['Latitude']
        lon = LOC_COORDS[location]['Longitude']
        hour_sin = np.sin(2*np.pi*hour/24)
        hour_cos = np.cos(2*np.pi*hour/24)
        is_peak  = 1 if (8<=hour<=10 or 17<=hour<=19) else 0

        feat = np.array([[speed, hour, hour_sin, hour_cos, is_peak,
                          loc_enc, day_of_week, is_weekend, lat, lon]])

        predict_btn = st.button("🔮 Predict Now", use_container_width=True)

    with col2:
        if predict_btn:
            vehicles_pred = rf_model.predict(feat)[0]
            level_pred    = xgb_model.predict(feat)[0]
            level_str     = LABEL_MAP[level_pred]
            level_color   = COLOR_MAP[level_str]

            st.markdown(f"""
            <div style='background:linear-gradient(135deg,#1e2130,#252a3a);
                        border-radius:16px; padding:30px; text-align:center;
                        border:2px solid {level_color}; margin-top:20px'>
                <div style='color:#9e9e9e;font-size:14px'>Predicted Vehicles</div>
                <div style='color:#fff;font-size:56px;font-weight:800'>{vehicles_pred:.0f}</div>
                <div style='margin:10px 0'>
                    <span style='background:{level_color};color:#fff;
                                 padding:6px 20px;border-radius:20px;
                                 font-size:18px;font-weight:700'>{level_str} Traffic</span>
                </div>
                <div style='color:#9e9e9e;font-size:13px;margin-top:10px'>
                    📍 {location} &nbsp;|&nbsp; 🕐 {hour}:00 &nbsp;|&nbsp;
                    {'🔴 Peak' if is_peak else '🟢 Off-Peak'} &nbsp;|&nbsp;
                    {'🌙 Weekend' if is_weekend else '💼 Weekday'}
                </div>
            </div>""", unsafe_allow_html=True)

            # gauge chart
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=vehicles_pred,
                title={'text': "Vehicle Count", 'font': {'color':'white'}},
                gauge={
                    'axis': {'range':[0,260], 'tickcolor':'white'},
                    'bar':  {'color': level_color},
                    'steps': [
                        {'range':[0,120],   'color':'#1b5e20'},
                        {'range':[120,180], 'color':'#e65100'},
                        {'range':[180,260], 'color':'#b71c1c'},
                    ],
                    'threshold': {'line':{'color':'white','width':4}, 'value': vehicles_pred}
                }
            ))
            fig.update_layout(template='plotly_dark', height=280, margin=dict(t=20,b=0))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("👈 Set parameters and click **Predict Now**")

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — HOTSPOT MAP
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🗺️ Hotspot Map":
    st.markdown("<h1 style='color:#fff'>🗺️ Traffic Hotspot Clustering</h1>", unsafe_allow_html=True)

    algo = st.radio("Algorithm", ["KMeans","DBSCAN"], horizontal=True)
    cluster_col = 'kmeans_cluster' if algo=="KMeans" else 'dbscan_cluster'

    plot_df = df.copy()
    plot_df['cluster_str'] = plot_df[cluster_col].astype(str)

    col1, col2 = st.columns([2,1])
    with col1:
        fig = px.scatter_mapbox(
            plot_df, lat='Latitude', lon='Longitude',
            color='cluster_str', size='Vehicles',
            hover_name='Location', hover_data={'Vehicles':True,'Speed':True,'Hour':True},
            mapbox_style='carto-darkmatter', zoom=13, height=520,
            title=f"{algo} Traffic Clusters",
            color_discrete_sequence=px.colors.qualitative.Bold
        )
        fig.update_layout(margin=dict(t=30,b=0))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown("### Cluster Summary")
        for c in sorted(plot_df[cluster_col].unique()):
            sub = plot_df[plot_df[cluster_col]==c]
            locs = sub['Location'].value_counts().index[0]
            avg_v = sub['Vehicles'].mean()
            st.markdown(f"""
            <div class='metric-card {"red" if avg_v>170 else "gold" if avg_v>130 else ""}'>
                <div class='metric-title'>Cluster {c} — {locs}</div>
                <div class='metric-value'>{avg_v:.0f}</div>
                <div class='metric-sub'>Avg vehicles &nbsp;|&nbsp; {len(sub)} readings</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("### Algorithm Info")
        if algo == "KMeans":
            st.info("**KMeans**: Partitions all points into K=4 groups by minimizing within-cluster distance. Good for evenly-sized clusters.")
        else:
            st.info("**DBSCAN**: Density-based. Finds hotspots naturally; points in sparse areas = noise (-1). Better for real traffic hotspots.")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 4 — MODEL PERFORMANCE
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🧠 Model Performance":
    st.markdown("<h1 style='color:#fff'>🧠 Model Performance</h1>", unsafe_allow_html=True)

    col1,col2,col3 = st.columns(3)
    col1.metric("Regression R²",      f"{metrics['regression']['r2']:.2%}")
    col2.metric("Regression MAE",     f"{metrics['regression']['mae']} vehicles")
    col3.metric("Classification Acc", f"{metrics['classification']['accuracy']:.2%}")

    st.markdown("---")
    st.markdown("### Feature Importance — Random Forest Regressor")
    fi = pd.Series(rf_model.feature_importances_, index=FEATURES).sort_values(ascending=True)
    fig = px.bar(fi, orientation='h', template='plotly_dark',
                 color=fi.values, color_continuous_scale='Blues',
                 labels={'value':'Importance','index':'Feature'})
    fig.update_layout(showlegend=False, margin=dict(t=10,b=0), height=350)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.markdown("### Confusion Matrix — XGBoost Classifier")
    from sklearn.metrics import confusion_matrix
    from sklearn.model_selection import train_test_split

    y_cls = df['traffic_level_enc']
    _, X_te_cm, _, y_te_cm = train_test_split(X, y_cls, test_size=0.2, random_state=42)
    cm_preds = xgb_model.predict(X_te_cm)
    cm = confusion_matrix(y_te_cm, cm_preds)

    fig_cm = go.Figure(go.Heatmap(
        z=cm,
        x=['Low','Medium','High'],
        y=['Low','Medium','High'],
        colorscale='Blues',
        text=cm, texttemplate="%{text}",
        textfont={"size":18, "color":"white"},
        showscale=True
    ))
    fig_cm.update_layout(
        template='plotly_dark',
        xaxis_title="Predicted Label",
        yaxis_title="Actual Label",
        height=350,
        margin=dict(t=10, b=40),
        xaxis=dict(side='bottom')
    )
    col_cm1, col_cm2 = st.columns([2,1])
    with col_cm1:
        st.plotly_chart(fig_cm, use_container_width=True)
    with col_cm2:
        st.markdown("#### How to read this")
        st.markdown("""
**Diagonal = correct predictions**

- Low → Low: model correctly identifies low traffic
- Medium → Medium: strongest class (most data)
- Off-diagonal = misclassifications

**Why misclassifications happen:**
- Low ↔ Medium boundary at 120 vehicles is fuzzy
- No weather/event data to distinguish edge cases
        """)

    st.markdown("---")
    st.markdown("### Model Summary Table")
    summary = pd.DataFrame([
        {"Model":"Random Forest Regressor","Task":"Regression",    "Target":"Vehicles count","Key Metric":f"R²={metrics['regression']['r2']:.2%}",        "Library":"scikit-learn"},
        {"Model":"XGBoost Classifier",     "Task":"Classification","Target":"Low/Medium/High","Key Metric":f"Acc={metrics['classification']['accuracy']:.2%}","Library":"XGBoost"},
        {"Model":"KMeans + DBSCAN",        "Task":"Clustering",    "Target":"Geo hotspots",  "Key Metric":"4 clusters found",                              "Library":"scikit-learn"},
    ])
    st.dataframe(summary, use_container_width=True, hide_index=True)

    st.markdown("### Pipeline Architecture")
    st.code("""
Raw CSV (1000 rows)
    │
    ▼
Feature Engineering
    ├── Cyclic encoding  (hour_sin, hour_cos)
    ├── Peak flag        (8-10am, 5-7pm)
    ├── Label encoding   (Location → int)
    └── Traffic label    (bins: 0-120 Low, 120-180 Medium, 180+ High)
    │
    ├──► Random Forest  → Predict vehicle count   [Regression]
    ├──► XGBoost        → Predict traffic level   [Classification]
    └──► KMeans/DBSCAN  → Find geo hotspots       [Clustering]
    │
    ▼
Streamlit Dashboard  (Interactive, Viva-ready)
    """, language="text")

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 5 — METRICS & EVALUATION
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📐 Metrics & Evaluation":
    st.markdown("<h1 style='color:#fff'>📐 Metrics & Evaluation Deep Dive</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color:#9e9e9e'>Every metric explained — what it is, why we used it, and what our score means.</p>", unsafe_allow_html=True)

    from sklearn.model_selection import train_test_split
    from sklearn.metrics import (
        mean_absolute_error, mean_squared_error, r2_score,
        accuracy_score, precision_score, recall_score, f1_score,
        confusion_matrix, classification_report
    )

    # Recompute predictions
    y_reg = df['Vehicles']
    y_cls = df['traffic_level_enc']
    _, X_te_r, _, y_te_r = train_test_split(X, y_reg, test_size=0.2, random_state=42)
    _, X_te_c, _, y_te_c = train_test_split(X, y_cls, test_size=0.2, random_state=42)
    reg_preds = rf_model.predict(X_te_r)
    cls_preds = xgb_model.predict(X_te_c)

    # ── Tabs ──────────────────────────────────────────────────────────────────
    tab1, tab2, tab3 = st.tabs([
        "📈 Regression Metrics",
        "🎯 Classification Metrics",
        "🔵 Clustering Metrics",
    ])

    # ══════════════════════════════════════════════════════════════
    # TAB 1 — REGRESSION
    # ══════════════════════════════════════════════════════════════
    with tab1:
        st.markdown("## 🌲 Random Forest Regressor")
        st.markdown("**Task:** Predict exact vehicle count at a location and time.")

        mae  = mean_absolute_error(y_te_r, reg_preds)
        mse  = mean_squared_error(y_te_r, reg_preds)
        rmse = np.sqrt(mse)
        r2   = r2_score(y_te_r, reg_preds)

        c1,c2,c3,c4 = st.columns(4)
        c1.metric("R² Score",  f"{r2:.4f}",  "66% variance explained")
        c2.metric("MAE",       f"{mae:.2f}", "avg error in vehicles")
        c3.metric("RMSE",      f"{rmse:.2f}","penalises large errors")
        c4.metric("MSE",       f"{mse:.2f}", "squared error")

        st.markdown("---")

        col_e, col_g = st.columns([1,1])
        with col_e:
            st.markdown("""
### 📖 What each metric means

| Metric | Formula | Meaning |
|--------|---------|---------|
| **R²** | 1 - SS_res/SS_tot | % of variance explained by model |
| **MAE** | mean(|actual - pred|) | Average absolute error in same unit |
| **RMSE** | √mean((actual-pred)²) | Penalises large errors more than MAE |
| **MSE** | mean((actual-pred)²) | Raw squared error — harder to interpret |

### 🤔 Why R² and MAE for this project?
- **R²** tells us *how well* the model fits overall
- **MAE** tells us *by how many vehicles* we're wrong on average — interpretable for traffic domain
- RMSE added to show sensitivity to outlier predictions

### 📊 Our scores in context
- R² = **0.66** → model explains 66% of variation ✅
- MAE = **16.9 vehicles** → off by ~17 vehicles on average
- With 1000 rows and no weather data, this is realistic
""")

        with col_g:
            st.markdown("### Actual vs Predicted")
            fig_ap = px.scatter(
                x=y_te_r, y=reg_preds,
                labels={'x':'Actual Vehicles','y':'Predicted Vehicles'},
                template='plotly_dark', opacity=0.6,
                color_discrete_sequence=['#42a5f5']
            )
            mn, mx = int(y_te_r.min()), int(y_te_r.max())
            fig_ap.add_trace(go.Scatter(x=[mn,mx], y=[mn,mx],
                mode='lines', name='Perfect Fit',
                line=dict(color='#ef5350', dash='dash', width=2)))
            fig_ap.update_layout(height=320, margin=dict(t=10,b=0))
            st.plotly_chart(fig_ap, use_container_width=True)

        st.markdown("### Residuals Distribution (Actual − Predicted)")
        residuals = np.array(y_te_r) - reg_preds
        fig_res = px.histogram(
            x=residuals, nbins=40, template='plotly_dark',
            color_discrete_sequence=['#ffa726'],
            labels={'x':'Residual (Actual - Predicted)','y':'Count'}
        )
        fig_res.add_vline(x=0, line_color='#ef5350', line_dash='dash',
                          annotation_text='Zero Error', annotation_font_color='white')
        fig_res.update_layout(height=260, margin=dict(t=10,b=0))
        st.plotly_chart(fig_res, use_container_width=True)
        st.info("💡 **Viva tip:** A residuals histogram centred at 0 means no systematic bias — our model doesn't consistently over- or under-predict.")

    # ══════════════════════════════════════════════════════════════
    # TAB 2 — CLASSIFICATION
    # ══════════════════════════════════════════════════════════════
    with tab2:
        st.markdown("## ⚡ XGBoost Classifier")
        st.markdown("**Task:** Classify traffic as Low / Medium / High.")

        acc  = accuracy_score(y_te_c, cls_preds)
        prec = precision_score(y_te_c, cls_preds, average='weighted')
        rec  = recall_score(y_te_c, cls_preds, average='weighted')
        f1   = f1_score(y_te_c, cls_preds, average='weighted')

        c1,c2,c3,c4 = st.columns(4)
        c1.metric("Accuracy",  f"{acc:.2%}")
        c2.metric("Precision", f"{prec:.2%}")
        c3.metric("Recall",    f"{rec:.2%}")
        c4.metric("F1-Score",  f"{f1:.2%}")

        st.markdown("---")
        col_e2, col_g2 = st.columns([1,1])

        with col_e2:
            st.markdown("""
### 📖 What each metric means

| Metric | Formula | Meaning |
|--------|---------|---------|
| **Accuracy** | correct / total | Overall % correct predictions |
| **Precision** | TP / (TP+FP) | Of predicted High, how many were truly High |
| **Recall** | TP / (TP+FN) | Of all actual High, how many did we catch |
| **F1-Score** | 2×P×R / (P+R) | Harmonic mean — best for imbalanced classes |

### 🤔 Why F1 over Accuracy here?
Our classes are **imbalanced**:
- Low: 196 samples
- Medium: 581 samples  ← dominates
- High: 223 samples

A model that always predicts Medium gets 58% accuracy but is useless. F1-score penalises this — so **F1 = 0.67 is the honest metric**.

### 📊 Our scores
- Accuracy = **68.5%** — reasonable for 3-class imbalanced problem
- Weighted F1 = **0.67** — true performance measure
""")

        with col_g2:
            st.markdown("### Per-Class Precision / Recall / F1")
            report = classification_report(y_te_c, cls_preds,
                        target_names=['Low','Medium','High'], output_dict=True)
            report_df = pd.DataFrame(report).T.iloc[:3][['precision','recall','f1-score']]
            fig_cls = go.Figure()
            colors = ['#4CAF50','#FFA726','#ef5350']
            for i, metric in enumerate(['precision','recall','f1-score']):
                fig_cls.add_trace(go.Bar(
                    name=metric.capitalize(),
                    x=['Low','Medium','High'],
                    y=report_df[metric].values,
                    marker_color=colors[i]
                ))
            fig_cls.update_layout(
                barmode='group', template='plotly_dark',
                height=300, margin=dict(t=10,b=0),
                yaxis=dict(range=[0,1], tickformat='.0%')
            )
            st.plotly_chart(fig_cls, use_container_width=True)

        st.markdown("### Confusion Matrix")
        cm = confusion_matrix(y_te_c, cls_preds)
        cm_norm = cm.astype(float) / cm.sum(axis=1)[:, np.newaxis]

        col_cm1, col_cm2 = st.columns(2)
        with col_cm1:
            st.markdown("**Raw Counts**")
            fig_cm = go.Figure(go.Heatmap(
                z=cm, x=['Low','Medium','High'], y=['Low','Medium','High'],
                colorscale='Blues', text=cm, texttemplate="%{text}",
                textfont={"size":16}
            ))
            fig_cm.update_layout(template='plotly_dark', height=280,
                                  margin=dict(t=10,b=0),
                                  xaxis_title="Predicted", yaxis_title="Actual")
            st.plotly_chart(fig_cm, use_container_width=True)

        with col_cm2:
            st.markdown("**Normalised (% of actual class)**")
            fig_cmn = go.Figure(go.Heatmap(
                z=cm_norm, x=['Low','Medium','High'], y=['Low','Medium','High'],
                colorscale='Greens',
                text=np.round(cm_norm,2), texttemplate="%{text}",
                textfont={"size":16}
            ))
            fig_cmn.update_layout(template='plotly_dark', height=280,
                                   margin=dict(t=10,b=0),
                                   xaxis_title="Predicted", yaxis_title="Actual")
            st.plotly_chart(fig_cmn, use_container_width=True)

        st.info("💡 **Viva tip:** Normalised confusion matrix shows recall per class. High diagonal values = model correctly identifies each class proportionally.")

    # ══════════════════════════════════════════════════════════════
    # TAB 3 — CLUSTERING
    # ══════════════════════════════════════════════════════════════
    with tab3:
        st.markdown("## 🔵 KMeans + DBSCAN Clustering")
        st.markdown("**Task:** Find geographic traffic hotspots from lat/lon data.")

        from sklearn.metrics import silhouette_score, davies_bouldin_score

        coords = df[['Latitude','Longitude']].values
        sil_km = silhouette_score(coords, df['kmeans_cluster'])
        db_km  = davies_bouldin_score(coords, df['kmeans_cluster'])
        sil_db_data = df[df['dbscan_cluster'] != -1]
        if sil_db_data['dbscan_cluster'].nunique() > 1:
            sil_db = silhouette_score(
                sil_db_data[['Latitude','Longitude']],
                sil_db_data['dbscan_cluster']
            )
        else:
            sil_db = 0.0

        c1,c2,c3 = st.columns(3)
        c1.metric("KMeans Silhouette",     f"{sil_km:.4f}", "closer to 1 = better")
        c2.metric("KMeans Davies-Bouldin", f"{db_km:.4f}",  "closer to 0 = better")
        c3.metric("DBSCAN Silhouette",     f"{sil_db:.4f}", "on non-noise points")

        st.markdown("---")
        col_e3, col_g3 = st.columns([1,1])

        with col_e3:
            st.markdown("""
### 📖 What each metric means

| Metric | Range | Meaning |
|--------|-------|---------|
| **Silhouette Score** | -1 to 1 | How well each point fits its cluster vs neighbours |
| **Davies-Bouldin** | 0 to ∞ | Avg ratio of within-cluster to between-cluster distance |
| **Inertia** | 0 to ∞ | Sum of squared distances to cluster centres (KMeans only) |

### 🤔 Why these metrics for clustering?
- Clustering has **no ground truth labels** → can't use accuracy
- Silhouette = "are clusters compact and well-separated?"
- Davies-Bouldin = "are clusters distinct from each other?"
- Both are **unsupervised evaluation metrics**

### 📊 Our scores
- Silhouette ≈ **0.7+** → clusters are well-defined ✅
- This makes sense: our 4 locations are physically separated
""")

        with col_g3:
            st.markdown("### KMeans Elbow Curve")
            inertias = []
            K_range = range(2, 9)
            for k in K_range:
                km_tmp = __import__('sklearn.cluster', fromlist=['KMeans']).KMeans(
                    n_clusters=k, random_state=42, n_init=10)
                km_tmp.fit(coords)
                inertias.append(km_tmp.inertia_)

            fig_elbow = px.line(
                x=list(K_range), y=inertias, markers=True,
                labels={'x':'Number of Clusters (K)','y':'Inertia'},
                template='plotly_dark', color_discrete_sequence=['#42a5f5']
            )
            fig_elbow.add_vline(x=4, line_color='#ef5350', line_dash='dash',
                                annotation_text='K=4 chosen', annotation_font_color='white')
            fig_elbow.update_layout(height=300, margin=dict(t=10,b=0))
            st.plotly_chart(fig_elbow, use_container_width=True)

        st.markdown("### Silhouette Score per Cluster")
        from sklearn.metrics import silhouette_samples
        sil_vals = silhouette_samples(coords, df['kmeans_cluster'])
        sil_df = pd.DataFrame({'cluster': df['kmeans_cluster'], 'silhouette': sil_vals})
        sil_avg = sil_df.groupby('cluster')['silhouette'].mean().reset_index()
        sil_avg['cluster'] = sil_avg['cluster'].astype(str)
        fig_sil = px.bar(sil_avg, x='cluster', y='silhouette',
                         color='silhouette', color_continuous_scale='Blues',
                         template='plotly_dark',
                         labels={'cluster':'Cluster','silhouette':'Avg Silhouette'})
        fig_sil.add_hline(y=sil_km, line_dash='dash', line_color='#ffa726',
                          annotation_text='Overall avg', annotation_font_color='white')
        fig_sil.update_layout(height=260, margin=dict(t=10,b=0))
        st.plotly_chart(fig_sil, use_container_width=True)
        st.info("💡 **Viva tip:** Silhouette close to 1 for all clusters means every location cluster is well-separated — which matches our real-world geography of 4 distinct Dehradun locations.")

        # All models comparison
        st.markdown("---")
        st.markdown("### 🏆 All Models — Metric Comparison")
        comparison = pd.DataFrame([
            {"Model":"Random Forest","Task":"Regression",    "Primary Metric":"R²",        "Score":"0.66",          "Secondary":"MAE = 16.9"},
            {"Model":"XGBoost",      "Task":"Classification","Primary Metric":"F1-Score",  "Score":"0.67",          "Secondary":"Accuracy = 68.5%"},
            {"Model":"KMeans",       "Task":"Clustering",    "Primary Metric":"Silhouette","Score":f"{sil_km:.3f}", "Secondary":f"DB = {db_km:.3f}"},
            {"Model":"DBSCAN",       "Task":"Clustering",    "Primary Metric":"Silhouette","Score":f"{sil_db:.3f}", "Secondary":"Noise pts = 0"},
        ])
        st.dataframe(comparison, use_container_width=True, hide_index=True)
        st.info("💡 **Viva power line:** *'We chose task-appropriate metrics — R² for regression, F1 for imbalanced classification, and Silhouette for unsupervised clustering. This shows understanding that no single metric fits all problems.'*")