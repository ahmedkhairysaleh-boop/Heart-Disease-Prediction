# CSE271 Project - Heart Disease Dashboard
# Ahmed Khairy - Spring 2026
#
# Interactive features:
#   1. Color theme picker (sidebar) — 4 palettes incl. colorblind-safe
#   2. Hospital filter (sidebar) — filter EDA pages by hospital
#   3. Decision threshold slider (Predict page) — adjustable cutoff
#   4. Compare-two-patients mode (Predict page) — side-by-side risk

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (mean_squared_error, r2_score,
                             accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, roc_curve, confusion_matrix)


# ---------- page config ----------
st.set_page_config(page_title="Heart Disease Dashboard - CSE271",
                   page_icon="❤️", layout="wide")


# ---------- color themes ----------
# Each theme defines: no_disease color, disease color, heatmap cmap, accent color.
# Used everywhere a color is decided, so the user can flip the whole dashboard at once.
THEMES = {
    "Clinical (default)": {
        "no_disease": "#2ecc71",   # green
        "disease":    "#e74c3c",   # red
        "cmap":       "coolwarm",
        "accent":     "#3498db",   # blue
        "neutral":    "#ecf0f1",
    },
    "Colorblind safe": {
        # Wong palette (Nature Methods 2011) — distinguishable for all forms of CVD
        "no_disease": "#0072B2",   # blue
        "disease":    "#D55E00",   # vermillion
        "cmap":       "viridis",
        "accent":     "#009E73",   # bluish green
        "neutral":    "#F0E442",
    },
    "High contrast": {
        "no_disease": "#1a1a1a",   # near-black
        "disease":    "#FFD500",   # bright yellow
        "cmap":       "cividis",
        "accent":     "#005EB8",
        "neutral":    "#cccccc",
    },
    "Print friendly": {
        # Muted, looks fine printed in B&W or color
        "no_disease": "#4C72B0",   # navy
        "disease":    "#C44E52",   # muted red
        "cmap":       "RdBu_r",
        "accent":     "#55A868",
        "neutral":    "#dddddd",
    },
}


# ---------- load data (cached so it's fast) ----------
@st.cache_data
def load_data():
    df = pd.read_csv("heart_disease_cleaned.csv")
    return df

df = load_data()


# ---------- train models once and cache ----------
@st.cache_resource
def train_all_models(df):
    # numeric cols we standardize
    num_cols = ['age', 'trestbps', 'chol', 'fbs', 'thalch', 'exang', 'oldpeak']

    # ---- classification setup ----
    y_clf = df['target']
    X_clf = df.drop(columns=['target'])

    X_clf_train, X_clf_test, y_clf_train, y_clf_test = train_test_split(
        X_clf, y_clf, test_size=0.2, random_state=42, stratify=y_clf)

    scaler_clf = StandardScaler()
    X_clf_train_s = X_clf_train.copy()
    X_clf_test_s = X_clf_test.copy()
    X_clf_train_s[num_cols] = scaler_clf.fit_transform(X_clf_train[num_cols])
    X_clf_test_s[num_cols] = scaler_clf.transform(X_clf_test[num_cols])

    # logistic regression
    logreg = LogisticRegression(max_iter=1000, random_state=42)
    logreg.fit(X_clf_train_s, y_clf_train)

    # kNN
    knn = KNeighborsClassifier(n_neighbors=7)
    knn.fit(X_clf_train_s, y_clf_train)

    # random forest (bonus)
    rf_clf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_clf.fit(X_clf_train_s, y_clf_train)

    # ---- regression setup (predict thalch) ----
    y_reg = df['thalch']
    X_reg = df.drop(columns=['thalch', 'target'])

    X_reg_train, X_reg_test, y_reg_train, y_reg_test = train_test_split(
        X_reg, y_reg, test_size=0.2, random_state=42)

    reg_num_cols = [c for c in num_cols if c in X_reg.columns]
    scaler_reg = StandardScaler()
    X_reg_train_s = X_reg_train.copy()
    X_reg_test_s = X_reg_test.copy()
    X_reg_train_s[reg_num_cols] = scaler_reg.fit_transform(X_reg_train[reg_num_cols])
    X_reg_test_s[reg_num_cols] = scaler_reg.transform(X_reg_test[reg_num_cols])

    lr = LinearRegression()
    lr.fit(X_reg_train_s, y_reg_train)

    ridge = Ridge(alpha=1.0)
    ridge.fit(X_reg_train_s, y_reg_train)

    rf_reg = RandomForestRegressor(n_estimators=100, random_state=42)
    rf_reg.fit(X_reg_train_s, y_reg_train)

    return {
        # clf
        'logreg': logreg, 'knn': knn, 'rf_clf': rf_clf,
        'X_clf_test': X_clf_test_s, 'y_clf_test': y_clf_test,
        'scaler_clf': scaler_clf, 'feature_cols': X_clf.columns.tolist(),
        'num_cols': num_cols,
        # reg
        'lr': lr, 'ridge': ridge, 'rf_reg': rf_reg,
        'X_reg_test': X_reg_test_s, 'y_reg_test': y_reg_test,
        'reg_feature_cols': X_reg.columns.tolist(),
    }

models = train_all_models(df)


# ---------- helper: add hospital column from one-hots ----------
def add_hospital_column(df_in):
    out = df_in.copy()
    out['hospital'] = 'Cleveland'
    out.loc[out['dataset_Hungary'] == 1, 'hospital'] = 'Hungary'
    out.loc[out['dataset_Switzerland'] == 1, 'hospital'] = 'Switzerland'
    out.loc[out['dataset_VA Long Beach'] == 1, 'hospital'] = 'VA Long Beach'
    return out


# ---------- sidebar nav ----------
st.sidebar.title("❤️ Heart Disease Dashboard")
st.sidebar.markdown("**CSE271 — Data Science Methodology**")
st.sidebar.markdown("Spring 2026 Project")
st.sidebar.markdown("---")

page = st.sidebar.radio("Navigate",
    ["📊 Overview", "📈 Visualizations", "🤖 Model Results", "🔮 Predict"])

st.sidebar.markdown("---")

# --- INTERACTIVE CONTROL #1: color theme ---
st.sidebar.markdown("### 🎨 Display options")
theme_name = st.sidebar.selectbox("Color theme", list(THEMES.keys()), index=0,
                                   help="Switch palettes — 'Colorblind safe' uses the "
                                        "Wong palette, distinguishable for all common forms "
                                        "of color blindness.")
T = THEMES[theme_name]

# Helper maps used by Plotly throughout
COLOR_MAP_LABELS = {'No Disease': T['no_disease'], 'Disease': T['disease']}
COLOR_MAP_INT = {0: T['no_disease'], 1: T['disease']}

# --- INTERACTIVE CONTROL #2: hospital filter ---
df_with_hospital = add_hospital_column(df)
hospitals_available = ['All'] + sorted(df_with_hospital['hospital'].unique().tolist())
hospital_filter = st.sidebar.selectbox("Filter by hospital", hospitals_available, index=0,
                                        help="Limit Overview + Visualizations data to a single "
                                             "hospital. Models are still trained on the full dataset.")

if hospital_filter == 'All':
    df_view = df.copy()
else:
    df_view = df_with_hospital[df_with_hospital['hospital'] == hospital_filter].drop(columns=['hospital'])

st.sidebar.markdown("---")
st.sidebar.markdown("**Dataset:** UCI Heart Disease")
st.sidebar.markdown("**Hospitals:** Cleveland, Hungary, Switzerland, VA Long Beach")
st.sidebar.markdown(f"**Records (filtered):** {len(df_view)}")
if hospital_filter != 'All':
    st.sidebar.info(f"Showing **{hospital_filter}** only "
                    f"({len(df_view)} of {len(df)} patients).")


# =====================================================
# PAGE 1: OVERVIEW
# =====================================================
if page == "📊 Overview":
    st.title("Heart Disease Prediction Dashboard")
    st.markdown("Predicting heart disease using the UCI multi-hospital dataset.")

    if hospital_filter != 'All':
        st.caption(f"📍 Filtered to **{hospital_filter}** ({len(df_view)} patients).")

    st.markdown("---")

    # top metrics — driven by df_view so the hospital filter applies
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Patients", f"{len(df_view)}")
    col2.metric("With Heart Disease", f"{int(df_view['target'].sum())}",
                f"{df_view['target'].mean()*100:.1f}%")
    col3.metric("Average Age", f"{df_view['age'].mean():.1f} years")
    col4.metric("Male / Female",
                f"{int(df_view['sex'].sum())} / {int(len(df_view)-df_view['sex'].sum())}")

    st.markdown("---")

    st.subheader("About this project")
    st.markdown("""
    This dashboard explores the **UCI Heart Disease dataset**, which combines patient records
    from four hospitals: Cleveland, Hungary, Switzerland, and VA Long Beach. The goal is two-fold:

    - **Classification:** predict whether a patient has heart disease (binary target).
    - **Regression:** predict maximum heart rate achieved during exercise (`thalch`).

    We trained two required models per task plus one bonus model each, and evaluated them
    using metrics from the course (R², RMSE, accuracy, precision, recall, F1, AUC).

    **Why heart disease?** Cardiovascular disease is the leading cause of death globally.
    Early prediction from routine clinical features could help triage patients faster
    and reduce diagnostic costs.
    """)

    st.subheader("Dataset preview")
    st.dataframe(df_view.head(10))

    st.subheader("Feature summary")
    st.dataframe(df_view.describe().round(2))


# =====================================================
# PAGE 2: VISUALIZATIONS
# =====================================================
elif page == "📈 Visualizations":
    st.title("📈 Exploratory Data Analysis")
    if hospital_filter != 'All':
        st.caption(f"📍 Filtered to **{hospital_filter}** ({len(df_view)} patients).")
    st.markdown("Interactive plots to explore the dataset.")

    # Guard: filtering can leave too few rows for some plots
    if len(df_view) < 5:
        st.warning("Not enough patients in the filtered view to draw meaningful charts. "
                   "Pick a different hospital or 'All'.")
    else:
        tab1, tab2, tab3, tab4 = st.tabs(["Distributions", "Relationships",
                                           "Correlations", "By Hospital"])

        # ---- TAB 1: distributions ----
        with tab1:
            st.subheader("Target distribution")
            target_counts = df_view['target'].value_counts().sort_index()
            target_df = pd.DataFrame({
                'Class': ['No Disease', 'Disease'],
                'Count': [int(target_counts.get(0, 0)), int(target_counts.get(1, 0))]
            })
            fig = px.bar(target_df, x='Class', y='Count', color='Class',
                         color_discrete_map=COLOR_MAP_LABELS,
                         title="Patients with vs without heart disease")
            st.plotly_chart(fig, use_container_width=True)
            st.info(f"The dataset is fairly balanced "
                    f"({df_view['target'].mean()*100:.1f}% positive cases), so we can use "
                    f"standard metrics without heavy class-imbalance handling.")

            st.subheader("Age distribution by target")
            fig = px.histogram(df_view, x='age', color='target', nbins=30,
                               barmode='overlay', opacity=0.7,
                               color_discrete_map=COLOR_MAP_INT,
                               labels={'target': 'Heart Disease'},
                               title="Age vs heart disease")
            st.plotly_chart(fig, use_container_width=True)

            col1, col2 = st.columns(2)
            with col1:
                feature = st.selectbox("Pick a feature to explore",
                                       ['age', 'trestbps', 'chol', 'thalch', 'oldpeak'])
            with col2:
                split = st.radio("Split by", ['target', 'sex'], horizontal=True)

            fig = px.box(df_view, x=split, y=feature, color=split,
                         color_discrete_map=COLOR_MAP_INT if split == 'target' else None,
                         title=f"{feature} by {split}")
            st.plotly_chart(fig, use_container_width=True)

        # ---- TAB 2: relationships ----
        with tab2:
            st.subheader("Feature relationships")
            col1, col2 = st.columns(2)
            with col1:
                x_feat = st.selectbox("X-axis", ['age', 'trestbps', 'chol', 'thalch', 'oldpeak'],
                                      index=0)
            with col2:
                y_feat = st.selectbox("Y-axis", ['age', 'trestbps', 'chol', 'thalch', 'oldpeak'],
                                      index=3)

            fig = px.scatter(df_view, x=x_feat, y=y_feat, color='target',
                             color_discrete_map=COLOR_MAP_INT,
                             opacity=0.6, trendline='ols',
                             title=f"{y_feat} vs {x_feat}")
            st.plotly_chart(fig, use_container_width=True)

            if x_feat == 'age' and y_feat == 'thalch':
                st.info("Maximum heart rate falls with age — this is the strongest "
                        "single predictor in the regression model.")

        # ---- TAB 3: correlations ----
        with tab3:
            st.subheader("Correlation heatmap")
            num_features = ['age', 'trestbps', 'chol', 'thalch', 'oldpeak', 'fbs', 'exang', 'target']
            corr = df_view[num_features].corr()

            fig, ax = plt.subplots(figsize=(9, 6))
            sns.heatmap(corr, annot=True, cmap=T['cmap'], center=0,
                        fmt='.2f', ax=ax, cbar_kws={'shrink': 0.8})
            ax.set_title("Correlation matrix (numeric features)")
            st.pyplot(fig)

            st.info("`thalch` (max heart rate) and `oldpeak` (ST depression) "
                    "have the strongest correlations with the target. `chol` is surprisingly weak.")

        # ---- TAB 4: by hospital ----
        with tab4:
            # Always shows the full multi-hospital comparison regardless of sidebar filter —
            # filtering this specific tab to one hospital would defeat its purpose.
            st.subheader("Disease rate by hospital")
            if hospital_filter != 'All':
                st.caption("ℹ️ This tab always shows all hospitals — the sidebar filter is "
                           "ignored here so you can compare across them.")
            df_temp = add_hospital_column(df)

            hospital_stats = df_temp.groupby('hospital').agg(
                patients=('target', 'count'),
                disease_rate=('target', 'mean')
            ).reset_index()
            hospital_stats['disease_rate_pct'] = (hospital_stats['disease_rate'] * 100).round(1)

            fig = px.bar(hospital_stats, x='hospital', y='disease_rate_pct',
                         text='disease_rate_pct', color='hospital',
                         title="Heart disease rate (%) by hospital")
            fig.update_traces(texttemplate='%{text}%', textposition='outside')
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(hospital_stats)

            st.info("Disease rates vary widely across hospitals — Switzerland and "
                    "VA Long Beach show much higher rates than Cleveland. This is likely a "
                    "referral/sampling bias and is one reason we keep `dataset` as a feature.")


# =====================================================
# PAGE 3: MODEL RESULTS
# =====================================================
elif page == "🤖 Model Results":
    st.title("🤖 Model Results")
    st.caption("Models are evaluated on the held-out test set (always full dataset, "
               "regardless of sidebar filter).")

    task = st.radio("Choose task", ["Classification (Heart Disease)", "Regression (Max Heart Rate)"],
                    horizontal=True)

    # ----------- CLASSIFICATION -----------
    if task.startswith("Classification"):
        st.subheader("Classification — predicting heart disease")

        clf_models = {
            'Logistic Regression': models['logreg'],
            'kNN (k=7)': models['knn'],
            'Random Forest (BONUS)': models['rf_clf'],
        }

        # build metrics table
        rows = []
        for name, m in clf_models.items():
            y_pred = m.predict(models['X_clf_test'])
            y_proba = m.predict_proba(models['X_clf_test'])[:, 1]
            rows.append({
                'Model': name,
                'Accuracy': accuracy_score(models['y_clf_test'], y_pred),
                'Precision': precision_score(models['y_clf_test'], y_pred),
                'Recall': recall_score(models['y_clf_test'], y_pred),
                'F1': f1_score(models['y_clf_test'], y_pred),
                'AUC': roc_auc_score(models['y_clf_test'], y_proba),
            })
        results_df = pd.DataFrame(rows).set_index('Model').round(3)

        st.dataframe(results_df.style.highlight_max(axis=0, color='#90EE90'),
                     use_container_width=True)

        st.info("In a medical setting we care most about **Recall** — missing a "
                "real disease case (false negative) is much worse than a false alarm. "
                "Logistic Regression has the best recall (~90%) and ties for best F1/AUC, "
                "so we recommend it as the primary model.")

        st.markdown("---")

        # confusion matrices side by side
        st.subheader("Confusion matrices")
        cols = st.columns(3)
        for col, (name, m) in zip(cols, clf_models.items()):
            with col:
                y_pred = m.predict(models['X_clf_test'])
                cm = confusion_matrix(models['y_clf_test'], y_pred)
                fig, ax = plt.subplots(figsize=(4, 3))
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                            xticklabels=['No', 'Yes'], yticklabels=['No', 'Yes'], ax=ax)
                ax.set_title(name)
                ax.set_xlabel("Predicted")
                ax.set_ylabel("Actual")
                st.pyplot(fig)

        st.markdown("---")

        # ROC curves overlaid — colors come from current theme
        st.subheader("ROC curves")
        fig, ax = plt.subplots(figsize=(8, 5))
        roc_colors = [T['accent'], T['disease'], T['no_disease']]
        for (name, m), c in zip(clf_models.items(), roc_colors):
            y_proba = m.predict_proba(models['X_clf_test'])[:, 1]
            fpr, tpr, _ = roc_curve(models['y_clf_test'], y_proba)
            auc = roc_auc_score(models['y_clf_test'], y_proba)
            ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})", linewidth=2, color=c)
        ax.plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Random')
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title("ROC curves — all classifiers")
        ax.legend()
        ax.grid(alpha=0.3)
        st.pyplot(fig)

    # ----------- REGRESSION -----------
    else:
        st.subheader("Regression — predicting max heart rate (thalch)")

        reg_models = {
            'Linear Regression': models['lr'],
            'Ridge Regression': models['ridge'],
            'Random Forest (BONUS)': models['rf_reg'],
        }

        rows = []
        for name, m in reg_models.items():
            y_pred = m.predict(models['X_reg_test'])
            mse = mean_squared_error(models['y_reg_test'], y_pred)
            rows.append({
                'Model': name,
                'R²': r2_score(models['y_reg_test'], y_pred),
                'MSE': mse,
                'RMSE (bpm)': np.sqrt(mse),
            })
        results_df = pd.DataFrame(rows).set_index('Model').round(3)
        st.dataframe(results_df.style.highlight_max(subset=['R²'], color='#90EE90')
                     .highlight_min(subset=['RMSE (bpm)'], color='#90EE90'),
                     use_container_width=True)

        st.info("Linear and Ridge perform almost identically (R²≈0.33, RMSE≈20 bpm) — "
                "regularization didn't help because the features aren't strongly collinear. "
                "Random Forest actually overfits and does worse on test. "
                "An R² of 0.33 means age + clinical features explain only ~33% of variance "
                "in max heart rate — there's a lot of individual variation we can't capture.")

        st.markdown("---")

        st.subheader("Predicted vs Actual")
        cols = st.columns(3)
        for col, (name, m) in zip(cols, reg_models.items()):
            with col:
                y_pred = m.predict(models['X_reg_test'])
                fig, ax = plt.subplots(figsize=(4, 4))
                ax.scatter(models['y_reg_test'], y_pred, alpha=0.5, s=20,
                           color=T['accent'])
                lo, hi = models['y_reg_test'].min(), models['y_reg_test'].max()
                ax.plot([lo, hi], [lo, hi], '--', color=T['disease'], label='Perfect')
                ax.set_xlabel("Actual thalch")
                ax.set_ylabel("Predicted thalch")
                ax.set_title(name)
                ax.legend()
                ax.grid(alpha=0.3)
                st.pyplot(fig)


# =====================================================
# PAGE 4: PREDICT
# =====================================================
elif page == "🔮 Predict":
    st.title("🔮 Predict Heart Disease")
    st.markdown("Enter patient details to get a prediction.")

    pred_mode = st.radio("Mode", ["Single patient", "Compare two patients"],
                         horizontal=True)

    # ----- helper: build a feature row from form values -----
    def build_input_row(age, sex, cp, trestbps, chol, fbs, restecg,
                        thalch, exang, oldpeak, dataset):
        row = pd.DataFrame(0, index=[0], columns=models['feature_cols'])
        row['age'] = age
        row['sex'] = 1 if sex == "Male" else 0
        row['trestbps'] = trestbps
        row['chol'] = chol
        row['fbs'] = 1 if fbs == "Yes" else 0
        row['thalch'] = thalch
        row['exang'] = 1 if exang == "Yes" else 0
        row['oldpeak'] = oldpeak

        # one-hot for cp (asymptomatic = baseline)
        if cp == "atypical angina":
            row['cp_atypical angina'] = 1
        elif cp == "non-anginal":
            row['cp_non-anginal'] = 1
        elif cp == "typical angina":
            row['cp_typical angina'] = 1

        # one-hot for restecg (lv hypertrophy = baseline)
        if restecg == "normal":
            row['restecg_normal'] = 1
        elif restecg == "st-t abnormality":
            row['restecg_st-t abnormality'] = 1

        # one-hot for dataset (Cleveland = baseline)
        if dataset == "Hungary":
            row['dataset_Hungary'] = 1
        elif dataset == "Switzerland":
            row['dataset_Switzerland'] = 1
        elif dataset == "VA Long Beach":
            row['dataset_VA Long Beach'] = 1

        # scale numeric cols using saved scaler
        row[models['num_cols']] = models['scaler_clf'].transform(row[models['num_cols']])
        return row

    # ----- form rendering, isolated so we can reuse it for compare mode -----
    def patient_form(key_prefix, defaults=None):
        d = defaults or {}
        col1, col2, col3 = st.columns(3)
        with col1:
            age = st.slider("Age", 20, 90, d.get('age', 55), key=f"{key_prefix}_age")
            sex = st.selectbox("Sex", ["Female", "Male"],
                               index=d.get('sex_idx', 0), key=f"{key_prefix}_sex")
            cp = st.selectbox("Chest pain type",
                              ["typical angina", "atypical angina", "non-anginal", "asymptomatic"],
                              index=d.get('cp_idx', 0), key=f"{key_prefix}_cp")
            trestbps = st.slider("Resting BP (mmHg)", 80, 220, d.get('trestbps', 130),
                                 key=f"{key_prefix}_trestbps")
        with col2:
            chol = st.slider("Cholesterol (mg/dl)", 100, 600, d.get('chol', 240),
                             key=f"{key_prefix}_chol")
            fbs = st.selectbox("Fasting blood sugar > 120 mg/dl?", ["No", "Yes"],
                               index=d.get('fbs_idx', 0), key=f"{key_prefix}_fbs")
            restecg = st.selectbox("Resting ECG",
                                   ["normal", "st-t abnormality", "lv hypertrophy"],
                                   index=d.get('restecg_idx', 0), key=f"{key_prefix}_restecg")
            thalch = st.slider("Max heart rate", 60, 220, d.get('thalch', 150),
                               key=f"{key_prefix}_thalch")
        with col3:
            exang = st.selectbox("Exercise-induced angina?", ["No", "Yes"],
                                 index=d.get('exang_idx', 0), key=f"{key_prefix}_exang")
            oldpeak = st.slider("ST depression (oldpeak)", -2.0, 7.0, d.get('oldpeak', 1.0),
                                step=0.1, key=f"{key_prefix}_oldpeak")
            dataset = st.selectbox("Hospital",
                                   ["Cleveland", "Hungary", "Switzerland", "VA Long Beach"],
                                   index=d.get('dataset_idx', 0), key=f"{key_prefix}_dataset")
        return dict(age=age, sex=sex, cp=cp, trestbps=trestbps, chol=chol, fbs=fbs,
                    restecg=restecg, thalch=thalch, exang=exang, oldpeak=oldpeak,
                    dataset=dataset)

    # =========================================================
    # SINGLE-PATIENT MODE
    # =========================================================
    if pred_mode == "Single patient":
        st.markdown("Adjust the patient details, the model, and the **decision threshold**, then predict.")

        with st.form("predict_form_single"):
            inputs = patient_form("p1")

            col_a, col_b = st.columns(2)
            with col_a:
                model_choice = st.selectbox("Model",
                    ["Logistic Regression", "kNN (k=7)", "Random Forest (BONUS)"])
            with col_b:
                # --- INTERACTIVE CONTROL #3: decision threshold slider ---
                threshold = st.slider("Decision threshold (P ≥ threshold ⇒ Disease)",
                                      0.10, 0.90, 0.50, step=0.05,
                                      help="Lower threshold ⇒ more positives caught (higher recall) "
                                           "but more false alarms. Default 0.50 is the textbook "
                                           "choice; in clinical settings ~0.30 is more defensible.")

            submitted = st.form_submit_button("🔍 Predict", use_container_width=True)

        if submitted:
            input_row = build_input_row(**inputs)

            chosen = {'Logistic Regression': models['logreg'],
                      'kNN (k=7)': models['knn'],
                      'Random Forest (BONUS)': models['rf_clf']}[model_choice]

            proba = chosen.predict_proba(input_row)[0][1]
            pred = 1 if proba >= threshold else 0

            st.markdown("---")
            col1, col2 = st.columns(2)

            with col1:
                if pred == 1:
                    st.error(f"### ⚠️ Heart Disease Detected")
                    st.markdown(f"**Disease probability:** {proba*100:.1f}%")
                    st.markdown(f"**Threshold used:** {threshold:.2f}")
                else:
                    st.success(f"### ✅ No Heart Disease")
                    st.markdown(f"**Disease probability:** {proba*100:.1f}%")
                    st.markdown(f"**Threshold used:** {threshold:.2f}")

            with col2:
                # gauge-style probability bar — uses theme colors
                fig, ax = plt.subplots(figsize=(5, 1.5))
                bar_color = T['disease'] if proba >= threshold else T['no_disease']
                ax.barh([0], [proba], color=bar_color, height=0.5)
                ax.barh([0], [1-proba], left=[proba],
                        color=T['neutral'], height=0.5)
                ax.axvline(threshold, color='black', linestyle='--', alpha=0.7,
                           label=f'Threshold = {threshold:.2f}')
                ax.set_xlim(0, 1)
                ax.set_yticks([])
                ax.set_xlabel(f"P(disease) = {proba:.3f}")
                ax.set_title("Disease probability")
                ax.legend(loc='lower right')
                st.pyplot(fig)

            # ---- Show how this threshold performs on the test set ----
            st.markdown("---")
            st.subheader(f"How does threshold = {threshold:.2f} perform on the full test set?")
            st.caption("This shows what would happen if every patient were classified using "
                       "your chosen threshold and chosen model.")

            y_true = models['y_clf_test']
            y_proba_all = chosen.predict_proba(models['X_clf_test'])[:, 1]
            y_pred_thresh = (y_proba_all >= threshold).astype(int)

            cm = confusion_matrix(y_true, y_pred_thresh)
            tn, fp, fn, tp = cm.ravel()

            mc1, mc2, mc3, mc4 = st.columns(4)
            mc1.metric("Recall (sensitivity)", f"{recall_score(y_true, y_pred_thresh):.3f}",
                       help="Share of real disease cases the model catches.")
            mc2.metric("Precision", f"{precision_score(y_true, y_pred_thresh, zero_division=0):.3f}")
            mc3.metric("False negatives", int(fn),
                       help="Patients with disease the model called healthy — clinically the worst error.")
            mc4.metric("False positives", int(fp),
                       help="Healthy patients flagged for follow-up — inconvenient but not dangerous.")

            cmcol1, cmcol2 = st.columns([1, 1])
            with cmcol1:
                fig, ax = plt.subplots(figsize=(4, 3))
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                            xticklabels=['No', 'Yes'], yticklabels=['No', 'Yes'], ax=ax)
                ax.set_title(f"Confusion matrix at t={threshold:.2f}")
                ax.set_xlabel("Predicted")
                ax.set_ylabel("Actual")
                st.pyplot(fig)
            with cmcol2:
                st.markdown("**How to read this:**")
                st.markdown(f"- **{tp}** patients with disease correctly flagged (TP)")
                st.markdown(f"- **{fn}** missed (FN) — *these are the dangerous misses*")
                st.markdown(f"- **{tn}** healthy patients correctly cleared (TN)")
                st.markdown(f"- **{fp}** healthy patients incorrectly flagged (FP)")
                if threshold < 0.4:
                    st.success("Lower threshold → model catches more disease cases at the cost of more false alarms.")
                elif threshold > 0.6:
                    st.warning("Higher threshold → fewer false alarms, but more missed diagnoses.")

            st.warning("⚠️ **Disclaimer:** This is a course project. Predictions must NOT be used "
                       "for actual medical decisions. Always consult a physician.")

    # =========================================================
    # COMPARE TWO PATIENTS MODE
    # =========================================================
    else:
        st.markdown("Enter two patient profiles side-by-side to compare risks. "
                    "Useful for checking model behaviour: change one feature at a time and "
                    "see how the prediction shifts.")

        # Sensible default 'lower risk' vs 'higher risk' starting points
        defaults_a = dict(age=42, trestbps=120, chol=200, thalch=170,
                          oldpeak=0.5, exang_idx=0)  # younger, fit, no angina
        defaults_b = dict(age=65, trestbps=150, chol=280, thalch=120,
                          oldpeak=2.5, exang_idx=1)  # older, hypertensive, angina

        with st.form("predict_form_compare"):
            colA, colB = st.columns(2)
            with colA:
                st.markdown("### 🟢 Patient A")
                inputs_a = patient_form("pa", defaults=defaults_a)
            with colB:
                st.markdown("### 🔴 Patient B")
                inputs_b = patient_form("pb", defaults=defaults_b)

            col_a, col_b = st.columns(2)
            with col_a:
                model_choice = st.selectbox("Model (applied to both)",
                    ["Logistic Regression", "kNN (k=7)", "Random Forest (BONUS)"])
            with col_b:
                threshold = st.slider("Decision threshold", 0.10, 0.90, 0.50, step=0.05,
                                       key="compare_threshold")

            submitted = st.form_submit_button("🔍 Compare", use_container_width=True)

        if submitted:
            chosen = {'Logistic Regression': models['logreg'],
                      'kNN (k=7)': models['knn'],
                      'Random Forest (BONUS)': models['rf_clf']}[model_choice]

            row_a = build_input_row(**inputs_a)
            row_b = build_input_row(**inputs_b)

            proba_a = chosen.predict_proba(row_a)[0][1]
            proba_b = chosen.predict_proba(row_b)[0][1]
            pred_a = 1 if proba_a >= threshold else 0
            pred_b = 1 if proba_b >= threshold else 0

            st.markdown("---")
            colA, colB = st.columns(2)

            for col, label, proba, pred, inputs in [
                (colA, "Patient A", proba_a, pred_a, inputs_a),
                (colB, "Patient B", proba_b, pred_b, inputs_b),
            ]:
                with col:
                    st.markdown(f"### {label}")
                    if pred == 1:
                        st.error(f"⚠️ **Disease** — P = {proba*100:.1f}%")
                    else:
                        st.success(f"✅ **No disease** — P = {proba*100:.1f}%")

                    fig, ax = plt.subplots(figsize=(5, 0.8))
                    bar_color = T['disease'] if pred == 1 else T['no_disease']
                    ax.barh([0], [proba], color=bar_color, height=0.5)
                    ax.barh([0], [1-proba], left=[proba], color=T['neutral'], height=0.5)
                    ax.axvline(threshold, color='black', linestyle='--', alpha=0.7)
                    ax.set_xlim(0, 1)
                    ax.set_yticks([])
                    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
                    st.pyplot(fig)

                    st.caption(f"Age {inputs['age']} · {inputs['sex']} · "
                               f"thalch {inputs['thalch']} · oldpeak {inputs['oldpeak']:.1f}")

            # ---- summary diff ----
            st.markdown("---")
            diff = proba_b - proba_a
            if abs(diff) < 0.05:
                st.info(f"The two patients have **similar predicted risk** "
                        f"(Δ = {diff*100:+.1f} percentage points).")
            else:
                higher = "B" if diff > 0 else "A"
                st.info(f"Patient **{higher}** has the higher predicted risk "
                        f"(Δ = {diff*100:+.1f} percentage points). "
                        f"Try changing one feature on the lower-risk patient to see what closes the gap.")

            st.warning("⚠️ **Disclaimer:** This is a course project. Predictions must NOT be used "
                       "for actual medical decisions. Always consult a physician.")
