import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (MinMaxScaler, OneHotEncoder,
                                   OrdinalEncoder)

st.set_page_config(page_title="Job Acceptance Dashboard", layout="wide")

# ======================================================================
# Constants (same column groups as job_acceptance.ipynb)
# ======================================================================
ORDER = ["Low", "Medium", "High"]
STATUS_COLORS = {"Placed": "#2E8B57", "Not Placed": "#D9534F"}
SPLIT_COLORS = {"Training": "#3B6FB6", "Testing": "#F0A030"}

NUM_CONT = ["ssc_percentage", "hsc_percentage", "degree_percentage",
            "technical_score", "aptitude_score", "communication_score",
            "skills_match_percentage", "previous_ctc_lpa", "expected_ctc_lpa"]
NUM_DIS = ["age_years", "certifications_count", "notice_period_days",
           "years_of_experience", "employment_gap_months"]
ORD_COLS = ["company_tier", "competition_level"]
OHE_COLS = ["gender", "degree_specialization", "internship_experience",
            "career_switch_willingness", "relevant_experience", "job_role_match",
            "bond_requirement", "layoff_history", "relocation_willingness"]
# not model inputs: target + leakage / derived-from-model columns
EXCLUDE = ["status", "placed", "placement_score", "probability_band"]

CAT_ORDERS = {
    "experience_category": ["Fresher", "Junior", "Senior"],
    "academic_band": ORDER, "skill_match_level": ORDER,
    "interview_category": ORDER, "competition_level": ORDER,
    "probability_band": ORDER,
    "company_tier": ["Tier 1", "Tier 2", "Tier 3"],
}


# ======================================================================
# Helpers
# ======================================================================
def show(fig):
    try:
        st.plotly_chart(fig, width="stretch")
    except TypeError:                       # older Streamlit
        st.plotly_chart(fig, use_container_width=True)


def table(df, **kw):
    try:
        st.dataframe(df, width="stretch", **kw)
    except TypeError:
        st.dataframe(df, use_container_width=True, **kw)


def is_numeric_feature(s):
    return pd.api.types.is_numeric_dtype(s) and s.nunique() > 15


def rate_table(frame, col):
    g = frame.groupby(col, observed=True)["placed"].agg(rate="mean", n="size")
    g["rate"] *= 100
    if col in CAT_ORDERS:
        g = g.reindex([c for c in CAT_ORDERS[col] if c in g.index])
    return g.reset_index()


def rate_bar(frame, col, title=None, color="#3B6FB6"):
    d = rate_table(frame, col)
    d[col] = d[col].astype(str)
    fig = px.bar(d, x=col, y="rate", hover_data={"n": True},
                 text=d["rate"].round(1).astype(str) + "%",
                 title=title or f"Placement rate by {col}")
    fig.update_traces(marker_color=color, textposition="outside")
    fig.add_hline(y=frame["placed"].mean() * 100, line_dash="dash",
                  line_color="red", annotation_text="overall")
    fig.update_xaxes(type="category", title=col)
    fig.update_yaxes(title="Placement rate (%)", range=[0, 105])
    return fig


def mean_bar(frame, group, value, title):
    d = frame.groupby(group, observed=True)[value].mean()
    if group in CAT_ORDERS:
        d = d.reindex([c for c in CAT_ORDERS[group] if c in d.index])
    d = d.reset_index()
    fig = px.bar(d, x=group, y=value, text=d[value].round(1), title=title)
    fig.update_traces(marker_color="#3B6FB6", textposition="outside")
    fig.update_xaxes(type="category")
    return fig


# ======================================================================
# Data + train/test split + model
# ======================================================================
@st.cache_data
def load_data():
    return pd.read_csv("cleaned_job_placement.csv")


@st.cache_data
def split_indices(test_size, seed):
    """Same split as the notebook: stratified on `placed`."""
    df = load_data()
    train_idx, test_idx = train_test_split(
        df.index, test_size=test_size, random_state=seed,
        stratify=df["placed"])
    return np.sort(train_idx), np.sort(test_idx)


@st.cache_data
def fit_model(test_size, seed):
    """Fit logistic regression on the training split only; score both splits."""
    df = load_data()
    train_idx, test_idx = split_indices(test_size, seed)
    X = df.drop(columns=EXCLUDE)[NUM_CONT + NUM_DIS + ORD_COLS + OHE_COLS]
    y = df["placed"]

    pre = ColumnTransformer([
        ("NC", Pipeline([("imp", SimpleImputer(strategy="median")),
                         ("sc", MinMaxScaler())]), NUM_CONT),
        ("ND", Pipeline([("imp", SimpleImputer(strategy="most_frequent"))]),
         NUM_DIS),
        ("ORD", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("enc", OrdinalEncoder(categories=[
                              ["Tier 3", "Tier 2", "Tier 1"], ORDER])),
                          ("sc", MinMaxScaler())]), ORD_COLS),
        ("OHE", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("enc", OneHotEncoder(handle_unknown="ignore"))]),
         OHE_COLS)])
    model = Pipeline([("pre", pre),
                      ("lr", LogisticRegression(max_iter=5000))])
    model.fit(X.loc[train_idx], y.loc[train_idx])

    coef = pd.DataFrame({
        "feature": model.named_steps["pre"].get_feature_names_out(),
        "weight": model.named_steps["lr"].coef_[0]})
    coef = coef.sort_values("weight", key=abs, ascending=False)
    return {
        "p_train": model.predict_proba(X.loc[train_idx])[:, 1],
        "p_test": model.predict_proba(X.loc[test_idx])[:, 1],
        "y_train": y.loc[train_idx].to_numpy(),
        "y_test": y.loc[test_idx].to_numpy(),
        "coef": coef,
    }


def metrics_at(y, p, thr):
    pred = (p >= thr).astype(int)
    return {"Accuracy": accuracy_score(y, pred),
            "Precision": precision_score(y, pred, zero_division=0),
            "Recall": recall_score(y, pred, zero_division=0),
            "F1": f1_score(y, pred, zero_division=0),
            "ROC-AUC": roc_auc_score(y, p)}


# ======================================================================
# Sidebar
# ======================================================================
df = load_data()

st.sidebar.header("Controls")
st.sidebar.subheader("Train / test split")
test_size = st.sidebar.slider("Test size", 0.10, 0.40, 0.20, 0.05)
seed = st.sidebar.number_input("Random state", 0, 9999, 42, 1)
train_idx, test_idx = split_indices(test_size, int(seed))
train_df, test_df = df.loc[train_idx], df.loc[test_idx]

view = st.sidebar.radio("Data shown in Overview / Analyst Tasks",
                        ["All data", "Training set", "Testing set"])

st.sidebar.subheader("Filters")


def multi(label, col):
    opts = [o for o in CAT_ORDERS.get(col, sorted(df[col].dropna().unique()))
            if o in set(df[col])]
    return st.sidebar.multiselect(label, opts, default=opts)


f_exp = multi("Experience", "experience_category")
f_tier = multi("Company tier", "company_tier")
f_comp = multi("Competition level", "competition_level")
f_gender = multi("Gender", "gender")


def apply_filters(frame):
    m = (frame["experience_category"].isin(f_exp)
         & frame["company_tier"].isin(f_tier)
         & frame["competition_level"].isin(f_comp)
         & frame["gender"].isin(f_gender))
    return frame[m]


f_train, f_test, f_all = (apply_filters(train_df), apply_filters(test_df),
                          apply_filters(df))
active = {"All data": f_all, "Training set": f_train,
          "Testing set": f_test}[view]

st.title("Job Acceptance Prediction Dashboard")
st.caption(f"Showing: **{view}** · {len(active):,} candidates after filters "
           f"(train {len(f_train):,} / test {len(f_test):,})")
if active.empty:
    st.warning("No candidates match the current filters.")
    st.stop()

tab_overview, tab_split, tab_feat, tab_model, tab_analyst, tab_data = st.tabs(
    ["Overview", "Train vs Test", "Feature Explorer", "Model Performance",
     "Analyst Tasks", "Data"])

# ======================================================================
# Overview
# ======================================================================
with tab_overview:
    placement_rate = active["placed"].mean() * 100
    c = st.columns(4)
    c[0].metric("Total Candidates", f"{len(active):,}")
    c[1].metric("Placement Rate", f"{placement_rate:.1f}%")
    c[2].metric("Job Acceptance Rate", f"{placement_rate:.1f}%")
    c[3].metric("Offer Dropout Rate", f"{100 - placement_rate:.1f}%")
    c = st.columns(3)
    c[0].metric("Average Interview Score", f"{active['interview_avg'].mean():.1f}")
    c[1].metric("Average Skills Match %",
                f"{active['skills_match_percentage'].mean():.1f}%")
    c[2].metric("High-Risk Candidate %",
                f"{(active['probability_band'] == 'Low').mean() * 100:.1f}%")
    st.caption("Placed = job accepted; Not Placed = offer dropout. High-risk = "
               "candidates in the Low placement-probability band.")

# ======================================================================
# Train vs Test
# ======================================================================
with tab_split:
    st.subheader("Training and testing data, separately")
    summary = pd.DataFrame({
        "Set": ["Training", "Testing"],
        "Rows": [len(f_train), len(f_test)],
        "Share of filtered data": [len(f_train) / max(len(f_all), 1) * 100,
                                   len(f_test) / max(len(f_all), 1) * 100],
        "Placed": [int(f_train["placed"].sum()), int(f_test["placed"].sum())],
        "Not placed": [int((1 - f_train["placed"]).sum()),
                       int((1 - f_test["placed"]).sum())],
        "Placement rate %": [f_train["placed"].mean() * 100,
                             f_test["placed"].mean() * 100],
        "Avg interview score": [f_train["interview_avg"].mean(),
                                f_test["interview_avg"].mean()],
        "Avg skills match %": [f_train["skills_match_percentage"].mean(),
                               f_test["skills_match_percentage"].mean()],
    }).round(2)
    table(summary, hide_index=True)

    a, b = st.columns(2)
    for col, name, frame in ((a, "Training", f_train), (b, "Testing", f_test)):
        with col:
            st.markdown(f"**{name} set**")
            k = st.columns(3)
            k[0].metric("Rows", f"{len(frame):,}")
            k[1].metric("Placement rate", f"{frame['placed'].mean() * 100:.1f}%")
            k[2].metric("Avg aptitude", f"{frame['aptitude_score'].mean():.1f}")
            cnt = frame["status"].value_counts().reset_index()
            cnt.columns = ["status", "count"]
            fig = px.pie(cnt, names="status", values="count", hole=0.5,
                         color="status", color_discrete_map=STATUS_COLORS,
                         title=f"{name}: class balance")
            show(fig)

    st.markdown("**Is the test set representative of the training set?**")
    nums = [c for c in df.columns if is_numeric_feature(df[c])
            and c not in ("placed", "placement_score")]
    drift = []
    for c in nums:
        sd = f_train[c].std()
        drift.append({"feature": c, "train mean": f_train[c].mean(),
                      "test mean": f_test[c].mean(),
                      "std. difference": (f_test[c].mean() - f_train[c].mean())
                      / sd if sd else 0.0})
    drift = pd.DataFrame(drift).round(3).sort_values(
        "std. difference", key=abs, ascending=False)
    table(drift, hide_index=True)
    st.caption("Standardised mean difference near 0 (roughly within ±0.05) "
               "means the stratified split produced similar groups.")

# ======================================================================
# Feature Explorer
# ======================================================================
with tab_feat:
    st.subheader("Individual feature characteristics")
    groups = {
        "Academic": ["ssc_percentage", "hsc_percentage", "degree_percentage",
                     "academic_avg", "academic_band", "degree_specialization"],
        "Interview & skills": ["technical_score", "aptitude_score",
                               "communication_score", "interview_avg",
                               "interview_category", "skills_match_percentage",
                               "skill_match_level", "certifications_count"],
        "Experience & pay": ["years_of_experience", "experience_category",
                             "relevant_experience", "internship_experience",
                             "previous_ctc_lpa", "expected_ctc_lpa",
                             "employment_gap_months", "layoff_history"],
        "Job & preferences": ["company_tier", "competition_level",
                              "job_role_match", "bond_requirement",
                              "notice_period_days", "career_switch_willingness",
                              "relocation_willingness"],
        "Personal": ["age_years", "gender"],
        "Model output": ["placement_score", "probability_band"],
    }
    s1, s2, s3 = st.columns([1, 2, 2])
    group = s1.selectbox("Feature group", list(groups))
    feature = s2.selectbox("Feature", groups[group])
    mode = s3.radio("Data", ["Training set", "Testing set", "Train vs Test side by side"],
                    horizontal=True)

    def feature_panel(frame, name, color):
        st.markdown(f"##### {name} ({len(frame):,} rows)")
        s = frame[feature]
        if is_numeric_feature(df[feature]):
            desc = frame.groupby("status")[feature].describe()
            desc.loc["All"] = s.describe()
            table(desc.round(2))
            fig = px.histogram(frame, x=feature, color="status", nbins=40,
                               barmode="overlay", opacity=0.65,
                               color_discrete_map=STATUS_COLORS,
                               title=f"{feature} distribution by status")
            show(fig)
            fig = px.box(frame, x="status", y=feature, color="status",
                         color_discrete_map=STATUS_COLORS,
                         title=f"{feature} by status")
            fig.update_layout(showlegend=False)
            show(fig)
            binned = pd.qcut(s, q=10, duplicates="drop")
            d = frame.groupby(binned, observed=True)["placed"].agg(
                rate="mean", n="size")
            d["rate"] *= 100
            d.index = [f"{i.left:.1f} – {i.right:.1f}" for i in d.index]
            fig = px.bar(d.reset_index(names="bin"), x="bin", y="rate",
                         title=f"Placement rate by {feature} decile")
            fig.update_traces(marker_color=color)
            fig.add_hline(y=frame["placed"].mean() * 100, line_dash="dash",
                          line_color="red")
            fig.update_xaxes(title=feature, type="category")
            fig.update_yaxes(title="Placement rate (%)")
            show(fig)
        else:
            cnt = rate_table(frame, feature)
            cnt["share %"] = cnt["n"] / cnt["n"].sum() * 100
            table(cnt.rename(columns={"rate": "placement rate %"}).round(1),
                  hide_index=True)
            fig = px.bar(cnt.assign(**{feature: cnt[feature].astype(str)}),
                         x=feature, y="n", text="n",
                         title=f"Candidates by {feature}")
            fig.update_traces(marker_color=color)
            fig.update_xaxes(type="category")
            show(fig)
            show(rate_bar(frame, feature, color=color))

    if mode == "Train vs Test side by side":
        l, r = st.columns(2)
        with l:
            feature_panel(f_train, "Training", SPLIT_COLORS["Training"])
        with r:
            feature_panel(f_test, "Testing", SPLIT_COLORS["Testing"])
        st.markdown("##### Training vs testing distribution")
        both = pd.concat([f_train.assign(split="Training"),
                          f_test.assign(split="Testing")])
        if is_numeric_feature(df[feature]):
            fig = px.histogram(both, x=feature, color="split", nbins=40,
                               barmode="overlay", opacity=0.6,
                               histnorm="probability density",
                               color_discrete_map=SPLIT_COLORS)
        else:
            sh = (both.groupby(["split", feature], observed=True).size()
                  .groupby(level=0).transform(lambda x: x / x.sum() * 100)
                  .rename("share").reset_index())
            sh[feature] = sh[feature].astype(str)
            fig = px.bar(sh, x=feature, y="share", color="split",
                         barmode="group", color_discrete_map=SPLIT_COLORS)
            fig.update_xaxes(type="category")
            fig.update_yaxes(title="Share of set (%)")
        show(fig)
    else:
        frame = f_train if mode == "Training set" else f_test
        name = "Training" if mode == "Training set" else "Testing"
        feature_panel(frame, name, SPLIT_COLORS[name])

# ======================================================================
# Model performance (train vs test)
# ======================================================================
with tab_model:
    st.subheader("Logistic regression: training vs testing performance")
    st.caption("Model is fitted on the training split only; the test split is "
               "never seen during fitting. Metrics use the full splits "
               "(sidebar filters do not apply here).")
    res = fit_model(test_size, int(seed))
    thr = st.slider("Decision threshold (predict Placed when probability ≥)",
                    0.10, 0.90, 0.50, 0.05)

    m_tr = metrics_at(res["y_train"], res["p_train"], thr)
    m_te = metrics_at(res["y_test"], res["p_test"], thr)
    mt = pd.DataFrame({"Training": m_tr, "Testing": m_te})
    mt["Gap (train − test)"] = mt["Training"] - mt["Testing"]
    table(mt.round(3))

    a, b = st.columns(2)
    for col, name, y, p in ((a, "Training", res["y_train"], res["p_train"]),
                            (b, "Testing", res["y_test"], res["p_test"])):
        with col:
            cm = confusion_matrix(y, (p >= thr).astype(int))
            fig = px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
                            x=["Not Placed", "Placed"], y=["Not Placed", "Placed"],
                            labels=dict(x="Predicted", y="Actual"),
                            title=f"{name} confusion matrix")
            show(fig)

    fig = go.Figure()
    for name, y, p in (("Training", res["y_train"], res["p_train"]),
                       ("Testing", res["y_test"], res["p_test"])):
        fpr, tpr, _ = roc_curve(y, p)
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines",
                                 line=dict(color=SPLIT_COLORS[name]),
                                 name=f"{name} (AUC {roc_auc_score(y, p):.3f})"))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines",
                             line=dict(dash="dash", color="grey"),
                             name="Chance"))
    fig.update_layout(title="ROC curve", xaxis_title="False positive rate",
                      yaxis_title="True positive rate")
    show(fig)

    a, b = st.columns(2)
    with a:
        bands = pd.cut(res["p_test"] * 100, bins=[0, 30, 60, 100],
                       labels=ORDER, include_lowest=True)
        bt = (pd.DataFrame({"band": bands, "placed": res["y_test"],
                            "score": res["p_test"] * 100})
              .groupby("band", observed=True)
              .agg(candidates=("placed", "size"),
                   avg_score=("score", "mean"),
                   actual_placed_pct=("placed", lambda s: s.mean() * 100))
              .round(1).reset_index())
        st.markdown("**Test set: placement probability bands**")
        table(bt, hide_index=True)
    with b:
        top_n = st.slider("Top features to show", 5, 25, 10)
        cf = res["coef"].head(top_n).iloc[::-1]
        fig = px.bar(cf, x="weight", y="feature", orientation="h",
                     title=f"Top {top_n} features affecting placement")
        fig.update_traces(marker_color=np.where(cf["weight"] >= 0,
                                                "#2E8B57", "#D9534F"))
        show(fig)

# ======================================================================
# Analyst tasks (original charts, now on the selected split)
# ======================================================================
with tab_analyst:
    st.subheader(f"Analyst Tasks ({view.lower()})")
    left, right = st.columns(2)
    with left:
        show(rate_bar(active, "experience_category", "Placement rate by experience"))
        show(rate_bar(active, "company_tier", "Placement rate by company tier"))
        show(rate_bar(active, "academic_band", "Placement rate by academic band"))
        show(rate_bar(active, "certifications_count", "Placement rate by certifications"))
    with right:
        show(mean_bar(active, "interview_category", "placement_score",
                      "Average placement probability by interview category"))
        show(mean_bar(active, "skill_match_level", "interview_avg",
                      "Average interview score by skills match level"))
        show(mean_bar(active, "status", "aptitude_score",
                      "Average aptitude score: Placed vs Not Placed"))
        band = (active["probability_band"].value_counts()
                .reindex(ORDER).rename_axis("band").reset_index(name="candidates"))
        fig = px.bar(band, x="band", y="candidates", text="candidates",
                     title="Candidates by placement probability band")
        fig.update_traces(marker_color="#3B6FB6", textposition="outside")
        show(fig)

# ======================================================================
# Data
# ======================================================================
with tab_data:
    st.subheader("Browse and download")
    pick = st.radio("Dataset", ["Training set", "Testing set", "Filtered view"],
                    horizontal=True)
    shown = {"Training set": f_train, "Testing set": f_test,
             "Filtered view": active}[pick]
    table(shown.head(1000))
    st.caption(f"{len(shown):,} rows (first 1,000 displayed)")
    st.download_button(f"Download {pick.lower()} as CSV",
                       shown.to_csv(index=False).encode("utf-8"),
                       file_name=f"{pick.lower().replace(' ', '_')}.csv",
                       mime="text/csv")
