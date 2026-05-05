import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.model_selection import train_test_split
import io


# Housing Price Prediction App 
st.set_page_config(page_title="Data Analysis & Prediction App", layout="wide")

st.title("📊 Data Analysis and Prediction App")
st.markdown("Upload a CSV, explore your data, train a model, and make predictions.")

# ── Session state ──────────────────────────────────────────────────────────────
if "df" not in st.session_state:
    st.session_state.df = None
if "pipeline" not in st.session_state:
    st.session_state.pipeline = None
if "feature_cols" not in st.session_state:
    st.session_state.feature_cols = []
if "target_col" not in st.session_state:
    st.session_state.target_col = None

# ── Section 1: Upload CSV ──────────────────────────────────────────────────────
st.header("1. Upload CSV File")
uploaded = st.file_uploader("Choose a CSV file", type=["csv"])

if uploaded:
    df_raw = pd.read_csv(uploaded)
    df_raw.columns = df_raw.columns.str.replace(" ", "_")
    df_raw = df_raw.drop_duplicates()
    st.session_state.df = df_raw
    st.success(f"Loaded {len(df_raw):,} rows × {len(df_raw.columns)} columns")
    st.dataframe(df_raw.head(5), use_container_width=True)

df = st.session_state.df

if df is not None:
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    all_cols = df.columns.tolist()

    # ── Section 2: Target Variable ─────────────────────────────────────────────
    st.header("2. Target Variable")
    target = st.selectbox("Select target column", options=numeric_cols,
                          index=numeric_cols.index("SalePrice") if "SalePrice" in numeric_cols else 0)
    st.session_state.target_col = target

    col1, col2 = st.columns(2)
    col1.metric("Mean", f"{df[target].mean():,.2f}")
    col2.metric("Std Dev", f"{df[target].std():,.2f}")

    # ── Section 3: EDA Charts ──────────────────────────────────────────────────
    st.header("3. Exploratory Data Analysis")

    cat_cols = df.select_dtypes(include="object").columns.tolist()

    eda_col1, eda_col2 = st.columns(2)

    with eda_col1:
        st.subheader("Avg Target by Category")
        if cat_cols:
            cat_var = st.selectbox("Categorical variable", options=cat_cols)
            avg_by_cat = df.groupby(cat_var)[target].mean().sort_values(ascending=False).head(15)
            fig1, ax1 = plt.subplots(figsize=(6, 4))
            avg_by_cat.plot(kind="bar", ax=ax1, color="#2E75B6")
            ax1.set_ylabel(f"Avg {target}")
            ax1.set_title(f"Avg {target} by {cat_var}")
            ax1.tick_params(axis="x", rotation=45)
            plt.tight_layout()
            st.pyplot(fig1)
            plt.close(fig1)
        else:
            st.info("No categorical columns found.")

    with eda_col2:
        st.subheader("Feature Correlations with Target")
        corr_full = df[numeric_cols].corr()[target].drop(target)
        corr = pd.concat([corr_full.nlargest(8), corr_full.nsmallest(7)]).sort_values()
        fig2, ax2 = plt.subplots(figsize=(6, 5))
        colors = ["#D45B5B" if v < 0 else "#2E75B6" for v in corr.values]
        ax2.barh(corr.index, corr.values, color=colors)
        ax2.set_xlabel("Correlation")
        ax2.set_title(f"Correlation with {target}")
        plt.tight_layout()
        st.pyplot(fig2)
        plt.close(fig2)

    # ── Section 4: Train Model ─────────────────────────────────────────────────
    st.header("4. Train Model")

    feature_options = [c for c in all_cols if c != target]
    selected_features = st.multiselect("Select features", options=feature_options,
                                       default=feature_options[:min(12, len(feature_options))])
    st.session_state.feature_cols = selected_features

    if st.button("🚀 Train Random Forest Pipeline"):
        if len(selected_features) < 1:
            st.warning("Please select at least one feature.")
        else:
            with st.spinner("Training..."):
                X = df[selected_features].copy()
                y = df[target].copy()

                # Drop rows where target is null
                mask = y.notna()
                X, y = X[mask], y[mask]

                num_feats = X.select_dtypes(include="number").columns.tolist()
                cat_feats = X.select_dtypes(include="object").columns.tolist()

                num_transformer = SimpleImputer(strategy="median")
                cat_transformer = Pipeline([
                    ("impute", SimpleImputer(strategy="most_frequent")),
                    ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
                ])

                preprocessor = ColumnTransformer([
                    ("num", num_transformer, num_feats),
                    ("cat", cat_transformer, cat_feats)
                ], remainder="drop")

                pipeline = Pipeline([
                    ("preprocessor", preprocessor),
                    ("model", RandomForestRegressor(n_estimators=100, random_state=42))
                ])

                X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
                pipeline.fit(X_train, y_train)

                preds = pipeline.predict(X_test)
                r2 = r2_score(y_test, preds)
                rmse = np.sqrt(mean_squared_error(y_test, preds))

                st.session_state.pipeline = pipeline

            c1, c2 = st.columns(2)
            c1.metric("R² Score", f"{r2:.4f}")
            c2.metric("RMSE", f"${rmse:,.2f}")
            st.success("Model trained successfully!")

    # ── Section 5: Predict ─────────────────────────────────────────────────────
    st.header("5. Make a Prediction")

    if st.session_state.pipeline is not None and st.session_state.feature_cols:
        feats = st.session_state.feature_cols
        st.markdown(f"Enter values for **{len(feats)} features** (comma-separated), in this order:")
        st.code(", ".join(feats))

        user_input = st.text_input("Feature values", placeholder="e.g. 10000, 1500, 800, 2005, 400, 1000, 500, 2, CollgCr, 1Story, Attchd, VinylSd")

        if st.button("🔮 Predict"):
            if not user_input.strip():
                st.warning("Please enter values.")
            else:
                try:
                    values = [v.strip() for v in user_input.split(",")]
                    if len(values) != len(feats):
                        st.error(f"Expected {len(feats)} values, got {len(values)}.")
                    else:
                        # Coerce types
                        row = {}
                        X_sample = df[feats].head(1)
                        for feat, val in zip(feats, values):
                            try:
                                row[feat] = [float(val)]
                            except ValueError:
                                row[feat] = [val]

                        input_df = pd.DataFrame(row)
                        prediction = st.session_state.pipeline.predict(input_df)[0]
                        st.success(f"### Predicted {st.session_state.target_col}: **${prediction:,.2f}**")
                except Exception as e:
                    st.error(f"Prediction error: {e}")
    else:
        st.info("Train a model first (Section 4) before making predictions.")