import json
import os
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ------------------------------------------------------------------
# Page setup & subtle UPM-inspired styling
# ------------------------------------------------------------------
st.set_page_config(
    page_title="SmartCart Analytics | CCS4600 Group 17",
    layout="wide",
    initial_sidebar_state="expanded",
)

UPM_MAROON = "#9E1B32"
UPM_LIGHT = "#C94A5E"
SLATE_DARK = "#334155"
SLATE_MID = "#64748B"
GRAY_LIGHT = "#CBD5E1"

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2rem;
            max-width: 1200px;
        }
        .header-box {
            background-color: #FFFFFF;
            border: 1px solid #E5E7EB;
            border-left: 5px solid #9E1B32;
            border-radius: 8px;
            padding: 1rem 1.25rem;
            margin-bottom: 1.1rem;
        }
        .header-course {
            font-size: 0.82rem;
            font-weight: 600;
            color: #9E1B32;
            letter-spacing: 0.03em;
            margin-bottom: 0.25rem;
        }
        .header-title {
            font-size: 1.45rem;
            font-weight: 700;
            color: #1F2937;
            margin: 0 0 0.3rem 0;
            line-height: 1.3;
        }
        .header-sub {
            font-size: 0.88rem;
            color: #4B5563;
            margin: 0;
        }
        .kpi-card {
            background-color: #FFFFFF;
            border: 1px solid #E5E7EB;
            border-top: 3px solid #9E1B32;
            border-radius: 8px;
            padding: 0.85rem 1rem;
            margin-bottom: 0.5rem;
        }
        .kpi-label {
            font-size: 0.8rem;
            color: #6B7280;
            margin-bottom: 0.2rem;
        }
        .kpi-value {
            font-size: 1.55rem;
            font-weight: 700;
            color: #1F2937;
            line-height: 1.2;
        }
        .kpi-note {
            font-size: 0.78rem;
            color: #9E1B32;
            margin-top: 0.2rem;
        }
        .chart-note {
            font-size: 0.84rem;
            color: #4B5563;
            margin-top: -0.5rem;
            margin-bottom: 1rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------
# Load cleaned data & model outputs
# ------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "..", "data")


@st.cache_data
def load_all_data():
    df = pd.read_csv(os.path.join(DATA_DIR, "smartcart_customers_cleaned.csv"))
    df["Dt_Customer"] = pd.to_datetime(df["Dt_Customer"])
    preds = pd.read_csv(os.path.join(DATA_DIR, "test_predictions.csv"))
    coefs = pd.read_csv(os.path.join(DATA_DIR, "model_coefficients.csv"))
    with open(os.path.join(DATA_DIR, "summary_metrics.json"), "r", encoding="utf-8") as f:
        metrics = json.load(f)
    return df, preds, coefs, metrics


@st.cache_resource
def fit_demo_model(df):
    """Refit the Task 4 balanced Logistic Regression pipeline for quick live testing."""
    tmp = df.copy()
    ms_dummies = pd.get_dummies(tmp["Marital_Status"], prefix="Marital", drop_first=True, dtype=int)
    tmp = pd.concat([tmp, ms_dummies], axis=1)
    feature_cols = [
        "Age", "Education_Ord", "Income", "Kidhome", "Teenhome", "Recency",
        "MntWines", "MntFruits", "MntMeatProducts", "MntFishProducts",
        "MntSweetProducts", "MntGoldProds",
        "NumDealsPurchases", "NumWebPurchases", "NumCatalogPurchases",
        "NumStorePurchases", "NumWebVisitsMonth", "Customer_Tenure_Days",
    ] + list(ms_dummies.columns)

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
    ])
    pipe.fit(tmp[feature_cols], tmp["Response"])
    return pipe, feature_cols, list(ms_dummies.columns)


def render_kpi(col, label, value, note=""):
    note_html = f'<div class="kpi-note">{note}</div>' if note else ""
    col.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            {note_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


df, test_preds, coefs_df, summary = load_all_data()
demo_pipe, demo_features, ms_dummy_cols = fit_demo_model(df)

# ------------------------------------------------------------------
# Sidebar navigation & compact filters
# ------------------------------------------------------------------
st.sidebar.markdown("### SmartCart Dashboard")
st.sidebar.caption("CCS4600 Data Mining | FSKTM, UPM")

page = st.sidebar.radio(
    "View",
    ["1. Descriptive Analytics", "2. Predictive Model"],
)

st.sidebar.markdown("---")
st.sidebar.markdown("**Filter Customers** *(Descriptive View)*")

seg_options = ["Budget Browsers", "Mid-Tier Families", "High-Value VIPs"]
sel_segments = st.sidebar.multiselect(
    "Customer Segment",
    seg_options,
    default=seg_options,
)

edu_options = ["All"] + ["Basic", "2n Cycle", "Graduation", "Master", "PhD"]
sel_edu = st.sidebar.selectbox("Education Level", edu_options, index=0)

sel_children = st.sidebar.radio(
    "Has Children in Household?",
    ["All", "Yes", "No"],
    horizontal=True,
)

filtered = df[df["Segment"].isin(sel_segments)].copy()
if sel_edu != "All":
    filtered = filtered[filtered["Education"] == sel_edu]
if sel_children != "All":
    filtered = filtered[filtered["Has_Children"] == sel_children]

st.sidebar.markdown("---")
st.sidebar.info(f"Showing **{len(filtered):,}** / **{len(df):,}** cleaned records")
st.sidebar.caption("Group 17: Sheng Jiawei (226994) & Pan Ziheng (226922)")

# ------------------------------------------------------------------
# Shared headline banner
# ------------------------------------------------------------------
st.markdown(
    """
    <div class="header-box">
        <div class="header-course">CCS4600 DATA MINING PAIR ASSIGNMENT &middot; FSKTM, UNIVERSITI PUTRA MALAYSIA</div>
        <div class="header-title">Wines &amp; Meat Drive 78% of Revenue, While High-Value VIPs Respond Nearly 3x More</div>
        <div class="header-sub">
            Stakeholder: <b>Retail Marketing Manager (SmartCart)</b> &nbsp;|&nbsp;
            Cleaned Dataset: <b>2,050 customers</b> (Jul 2012 &ndash; Jun 2014)
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ==================================================================
# PAGE 1: DESCRIPTIVE ANALYTICS
# ==================================================================
if page == "1. Descriptive Analytics":
    if len(filtered) == 0:
        st.warning("No customers match the current filter selection. Please adjust the sidebar filters.")
        st.stop()

    # 4 KPI Cards
    c1, c2, c3, c4 = st.columns(4)
    render_kpi(c1, "Selected Customers", f"{len(filtered):,}", f"{len(filtered)/len(df)*100:.1f}% of dataset")
    render_kpi(c2, "Avg Annual Income", f"${filtered['Income'].mean():,.0f}", f"Median: ${filtered['Income'].median():,.0f}")
    render_kpi(c3, "Avg 2-Year Spending", f"${filtered['Total_Spending'].mean():,.0f}", f"Median: ${filtered['Total_Spending'].median():,.0f}")
    render_kpi(c4, "Response Rate", f"{filtered['Response'].mean()*100:.1f}%", f"{int(filtered['Response'].sum())} responders")

    st.markdown("#### Core Exploratory Charts (4 Distinct Chart Types)")

    # Row 1: Bar Chart (Comparison) + Scatter Plot (Relationship)
    r1_left, r1_right = st.columns(2)

    with r1_left:
        cat_map = {
            "MntWines": "Wines",
            "MntMeatProducts": "Meat",
            "MntGoldProds": "Gold",
            "MntFishProducts": "Fish",
            "MntSweetProducts": "Sweets",
            "MntFruits": "Fruits",
        }
        cat_totals = filtered[list(cat_map.keys())].sum().rename(cat_map).sort_values(ascending=True)
        total_rev = max(cat_totals.sum(), 1)
        cat_df = pd.DataFrame({
            "Category": cat_totals.index,
            "Revenue": cat_totals.values,
            "Share": cat_totals.values / total_rev * 100,
        })
        cat_df["Text"] = cat_df.apply(lambda r: f"${r['Revenue']/1000:,.0f}k ({r['Share']:.1f}%)", axis=1)
        colors = [GRAY_LIGHT] * max(0, len(cat_df) - 2) + [UPM_LIGHT, UPM_MAROON]

        fig_bar = go.Figure(
            go.Bar(
                x=cat_df["Revenue"],
                y=cat_df["Category"],
                orientation="h",
                marker_color=colors[:len(cat_df)],
                text=cat_df["Text"],
                textposition="outside",
                cliponaxis=False,
            )
        )
        fig_bar.update_layout(
            title=dict(text="Revenue by Product Category", font=dict(size=15)),
            xaxis_title="Total 2-Year Revenue ($)",
            yaxis_title="",
            xaxis=dict(range=[0, cat_df["Revenue"].max() * 1.38], gridcolor="#F1F5F9"),
            height=360,
            margin=dict(l=15, r=30, t=45, b=55),
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
        )
        st.plotly_chart(fig_bar, use_container_width=True)
        st.markdown(
            '<div class="chart-note"><b>Bar chart (Comparison):</b> Wines and Meat dominate revenue, contributing the majority of total sales.</div>',
            unsafe_allow_html=True,
        )

    with r1_right:
        fig_scatter = px.scatter(
            filtered,
            x="Income",
            y="Total_Spending",
            color="Segment",
            color_discrete_map={
                "Budget Browsers": "#94A3B8",
                "Mid-Tier Families": "#475569",
                "High-Value VIPs": UPM_MAROON,
            },
            hover_data=["Age", "Education", "Total_Purchases", "Response"],
            opacity=0.65,
        )
        fig_scatter.update_layout(
            title=dict(text="Income vs Total 2-Year Spending", font=dict(size=15)),
            xaxis_title="Annual Household Income ($)",
            yaxis_title="Total 2-Year Spending ($)",
            xaxis=dict(gridcolor="#F1F5F9"),
            yaxis=dict(gridcolor="#F1F5F9"),
            legend=dict(
                orientation="h",
                yanchor="top",
                y=-0.24,
                xanchor="center",
                x=0.5,
                title="",
                font=dict(size=11),
            ),
            height=360,
            margin=dict(l=15, r=20, t=45, b=85),
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
        )
        st.plotly_chart(fig_scatter, use_container_width=True)
        st.markdown(
            '<div class="chart-note"><b>Scatter plot (Relationship):</b> Spending rises strongly with income (r = 0.79), clearly separating the three segments.</div>',
            unsafe_allow_html=True,
        )

    # Row 2: Line Chart (Trend) + Box Plot (Distribution)
    r2_left, r2_right = st.columns(2)

    with r2_left:
        monthly = (
            filtered.groupby("Enrol_YearMonth")
            .size()
            .reset_index(name="New_Customers")
            .sort_values("Enrol_YearMonth")
        )
        fig_line = go.Figure(
            go.Scatter(
                x=monthly["Enrol_YearMonth"],
                y=monthly["New_Customers"],
                mode="lines+markers",
                line=dict(color=UPM_MAROON, width=2.2),
                marker=dict(size=5, color=UPM_MAROON),
                fill="tozeroy",
                fillcolor="rgba(158, 27, 50, 0.08)",
            )
        )
        fig_line.update_layout(
            title=dict(text="Monthly Customer Sign-ups (2012-2014)", font=dict(size=15)),
            xaxis_title="Enrolment Month",
            yaxis_title="New Customers",
            yaxis=dict(rangemode="tozero", gridcolor="#F1F5F9"),
            xaxis=dict(gridcolor="#F1F5F9"),
            height=340,
            margin=dict(l=15, r=20, t=45, b=40),
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
        )
        st.plotly_chart(fig_line, use_container_width=True)
        st.markdown(
            '<div class="chart-note"><b>Line chart (Trend):</b> Monthly sign-ups remained steady (~85/month across the full dataset) with no strong seasonal drop.</div>',
            unsafe_allow_html=True,
        )

    with r2_right:
        fig_box = px.box(
            filtered,
            x="Education",
            y="Total_Spending",
            category_orders={"Education": ["Basic", "2n Cycle", "Graduation", "Master", "PhD"]},
            color_discrete_sequence=[SLATE_DARK],
        )
        fig_box.update_layout(
            title=dict(text="Spending Distribution by Education", font=dict(size=15)),
            xaxis_title="Education Level",
            yaxis_title="Total 2-Year Spending ($)",
            yaxis=dict(rangemode="tozero", gridcolor="#F1F5F9"),
            height=340,
            margin=dict(l=15, r=20, t=45, b=40),
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
        )
        st.plotly_chart(fig_box, use_container_width=True)
        st.markdown(
            '<div class="chart-note"><b>Box plot (Distribution):</b> Graduation, Master, and PhD customers spend much more than Basic-education households.</div>',
            unsafe_allow_html=True,
        )

    # Slight Extension: K-Means Segment Breakdown
    st.markdown("---")
    st.markdown("#### Bonus Extension: K-Means Customer Segments (k = 3)")
    ext_left, ext_right = st.columns([1.45, 1])

    with ext_left:
        seg_summary = (
            filtered.groupby("Segment")
            .agg(
                Customers=("Income", "count"),
                Avg_Income=("Income", "mean"),
                Avg_Spending=("Total_Spending", "mean"),
                Response_Rate=("Response", lambda s: s.mean() * 100),
            )
            .reindex([s for s in seg_options if s in filtered["Segment"].unique()])
            .reset_index()
        )
        seg_display = seg_summary.copy()
        seg_display["Avg_Income"] = seg_display["Avg_Income"].map(lambda v: f"${v:,.0f}")
        seg_display["Avg_Spending"] = seg_display["Avg_Spending"].map(lambda v: f"${v:,.0f}")
        seg_display["Response_Rate"] = seg_display["Response_Rate"].map(lambda v: f"{v:.1f}%")
        seg_display.columns = ["Segment", "Count", "Avg Income", "Avg Spend", "Resp."]
        st.dataframe(seg_display, use_container_width=True, hide_index=True)
        st.caption("K-Means was trained without using the Response column; VIPs still show nearly 3x higher response rate.")

    with ext_right:
        seg_colors = [
            "#94A3B8" if s == "Budget Browsers" else "#475569" if s == "Mid-Tier Families" else UPM_MAROON
            for s in seg_summary["Segment"]
        ]
        fig_seg = go.Figure(
            go.Bar(
                x=seg_summary["Segment"],
                y=seg_summary["Response_Rate"],
                marker_color=seg_colors,
                text=[f"{v:.1f}%" for v in seg_summary["Response_Rate"]],
                textposition="outside",
                cliponaxis=False,
            )
        )
        fig_seg.update_layout(
            title=dict(text="Response Rate by Segment", font=dict(size=14)),
            yaxis_title="Response Rate (%)",
            yaxis=dict(range=[0, max(seg_summary["Response_Rate"].max() * 1.28, 10)], gridcolor="#F1F5F9"),
            height=250,
            margin=dict(l=15, r=15, t=40, b=30),
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
        )
        st.plotly_chart(fig_seg, use_container_width=True)

    with st.expander("Chart Selection Justification (Chapter 3 Guide)"):
        st.markdown(
            """
            - **Bar Chart** (`Revenue by Product Category`): Best for comparing discrete category totals from a zero baseline.
            - **Scatter Plot** (`Income vs Total Spending`): Best for showing correlation and cluster separation between two continuous variables.
            - **Line Chart** (`Monthly Customer Sign-ups`): Best for tracking time-series trends across 24 months (2012–2014).
            - **Box Plot** (`Spending by Education`): Best for comparing medians, interquartile ranges, and skewness across ordered education groups.
            """
        )

# ==================================================================
# PAGE 2: PREDICTIVE MODEL
# ==================================================================
else:
    lr_row = [r for r in summary["model_comparison"] if "Cleaned" in r["Model"]][0]
    base_row = [r for r in summary["model_comparison"] if "Baseline" in r["Model"]][0]
    pca_row = [r for r in summary["model_comparison"] if "PCA" in r["Model"]][0]

    cm = np.array(summary["confusion_matrix"])
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
    actual_pos = fn + tp
    pred_pos = fp + tp
    total_test = tn + fp + fn + tp
    lift = lr_row["Precision"] / (actual_pos / total_test)

    st.markdown("#### Task 4: Campaign Response Classification (Logistic Regression)")
    st.write(
        "A balanced Logistic Regression classifier was trained on an 80/20 stratified split using the cleaned features "
        f"from Task 2 and evaluated on the held-out test set (**n = {total_test}**)."
    )

    # 4 Model KPI Cards
    m1, m2, m3, m4 = st.columns(4)
    render_kpi(m1, "Model F1-Score", f"{lr_row['F1']:.3f}", f"Baseline: {base_row['F1']:.3f}")
    render_kpi(m2, "Responder Recall", f"{lr_row['Recall']*100:.1f}%", f"{tp} of {actual_pos} caught")
    render_kpi(m3, "Precision", f"{lr_row['Precision']*100:.1f}%", f"{lift:.1f}x random targeting")
    render_kpi(m4, "ROC-AUC", f"{lr_row['ROC_AUC']:.3f}", "vs 0.500 random")

    # Row 1: Confusion Matrix + Top 8 Predictive Drivers
    p_left, p_right = st.columns(2)

    with p_left:
        fig_cm = go.Figure(
            data=go.Heatmap(
                z=cm,
                x=["Pred: No (0)", "Pred: Yes (1)"],
                y=["Actual: No (0)", "Actual: Yes (1)"],
                text=[[f"{tn} (TN)", f"{fp} (FP)"], [f"{fn} (FN)", f"{tp} (TP)"]],
                texttemplate="%{text}",
                textfont={"size": 14},
                colorscale=[[0.0, "#F8FAFC"], [0.45, "#E8B4BC"], [1.0, UPM_MAROON]],
                showscale=False,
            )
        )
        fig_cm.update_layout(
            title=dict(text="Confusion Matrix (Test Set, n = 410)", font=dict(size=15)),
            yaxis=dict(autorange="reversed"),
            height=340,
            margin=dict(l=20, r=20, t=45, b=35),
            paper_bgcolor="#FFFFFF",
        )
        st.plotly_chart(fig_cm, use_container_width=True)

    with p_right:
        top8 = coefs_df.head(8).sort_values("Coefficient")
        fig_drv = go.Figure(
            go.Bar(
                x=top8["Coefficient"],
                y=top8["Feature"],
                orientation="h",
                marker_color=[SLATE_MID if v < 0 else UPM_MAROON for v in top8["Coefficient"]],
                text=[f"{v:+.2f}" for v in top8["Coefficient"]],
                textposition="outside",
                cliponaxis=False,
            )
        )
        fig_drv.update_layout(
            title=dict(text="Top 8 Predictive Drivers (Coefficients)", font=dict(size=15)),
            xaxis_title="Standardised Log-Odds Effect",
            xaxis=dict(
                range=[top8["Coefficient"].min() * 1.42, top8["Coefficient"].max() * 1.45],
                zeroline=True,
                zerolinecolor="#94A3B8",
                gridcolor="#F1F5F9",
            ),
            height=340,
            margin=dict(l=20, r=30, t=45, b=35),
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
        )
        st.plotly_chart(fig_drv, use_container_width=True)

    # Row 2: Model Comparison Table (full width so all metrics display cleanly) + Plain-English Interpretation
    st.markdown("**Model Comparison on Held-Out Test Set (n = 410)**")
    comp_df = pd.DataFrame(summary["model_comparison"]).rename(
        columns={"ROC_AUC": "ROC-AUC"}
    )
    for col_name in ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]:
        comp_df[col_name] = comp_df[col_name].map(lambda v: f"{v:.3f}")
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    st.info(
        f"**Plain-English Takeaway & Limitation:**\n\n"
        f"- **Better than baseline:** The majority baseline gets {base_row['Accuracy']*100:.1f}% accuracy by predicting zero responders (F1 = 0.000). "
        f"Our model captures **{lr_row['Recall']*100:.1f}% of responders** ({tp}/{actual_pos}) while targeting only {pred_pos/total_test*100:.0f}% of customers.\n"
        f"- **Why cleaned features:** It outperforms the PCA model (F1 {lr_row['F1']:.3f} vs {pca_row['F1']:.3f}) and remains easy to explain to managers.\n"
        f"- **Limitation:** There are **{fp} false positives** on the test set, and the 2012–2014 snapshot lacks real campaign cost data to fine-tune the threshold."
    )

    # Collapsible Predicted-vs-Actual Calibration check
    with st.expander("View Predicted Probability Tier vs Actual Response Rate (Test Set)"):
        tp_df = test_preds.copy()
        tp_df["Tier"] = pd.cut(
            tp_df["Predicted_Prob"],
            bins=[0.0, 0.30, 0.60, 1.01],
            labels=["Low (<30%)", "Medium (30-60%)", "High (>60%)"],
        )
        cal = (
            tp_df.groupby("Tier", observed=False)
            .agg(Customers=("Response", "count"), Actual_Rate=("Response", lambda x: x.mean() * 100))
            .reset_index()
        )
        fig_cal = go.Figure(
            go.Bar(
                x=cal["Tier"].astype(str),
                y=cal["Actual_Rate"],
                marker_color=[GRAY_LIGHT, SLATE_MID, UPM_MAROON],
                text=[f"{r:.1f}% (n={n})" for r, n in zip(cal["Actual_Rate"], cal["Customers"])],
                textposition="outside",
                cliponaxis=False,
            )
        )
        fig_cal.update_layout(
            title=dict(text="Actual Response Rate by Predicted Probability Tier", font=dict(size=14)),
            yaxis_title="Actual Response Rate (%)",
            yaxis=dict(range=[0, max(cal["Actual_Rate"].max() * 1.28, 10)], gridcolor="#F1F5F9"),
            height=280,
            margin=dict(l=20, r=20, t=40, b=35),
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
        )
        st.plotly_chart(fig_cal, use_container_width=True)

    # Slight Extension: Simple Live Customer Prediction Form
    st.markdown("---")
    st.markdown("#### Quick Prediction Test (Live Demo)")
    with st.form("quick_predict_form"):
        st.caption("Adjust 5 key customer inputs (remaining attributes use dataset medians) and click Estimate.")
        f1, f2, f3 = st.columns(3)
        in_income = f1.number_input("Annual Income ($)", min_value=5000, max_value=150000, value=70000, step=2000)
        in_recency = f2.slider("Recency (days since last purchase)", 0, 99, 15)
        in_edu = f3.selectbox("Education Level", ["Basic", "2n Cycle", "Graduation", "Master", "PhD"], index=4)

        f4, f5 = st.columns(2)
        in_wines = f4.slider("2-Year Wine Spending ($)", 0, 1500, 500, step=25)
        in_meat = f5.slider("2-Year Meat Spending ($)", 0, 1500, 300, step=25)

        submitted = st.form_submit_button("Estimate Response Probability", type="primary")

    edu_map = {"Basic": 0, "2n Cycle": 1, "Graduation": 2, "Master": 3, "PhD": 4}
    sample = {col: float(df[col].median()) for col in demo_features if col in df.columns}
    sample["Income"] = float(in_income)
    sample["Recency"] = float(in_recency)
    sample["MntWines"] = float(in_wines)
    sample["MntMeatProducts"] = float(in_meat)
    sample["Education_Ord"] = float(edu_map[in_edu])
    for dcol in ms_dummy_cols:
        sample[dcol] = 0.0

    prob = float(demo_pipe.predict_proba(pd.DataFrame([sample])[demo_features])[0, 1])
    rec_text = "Likely to Respond — Recommended to Target" if prob >= 0.5 else "Unlikely to Respond — Low Priority"

    st.progress(min(max(prob, 0.0), 1.0))
    if prob >= 0.5:
        st.success(f"**Predicted Probability: {prob*100:.1f}%** | {rec_text}")
    else:
        st.warning(f"**Predicted Probability: {prob*100:.1f}%** | {rec_text}")
