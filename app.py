
import os
import warnings
import numpy as np
import pandas as pd
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression

warnings.filterwarnings("ignore")

# =====================================================
# STREAMLIT CONFIG
# =====================================================

st.set_page_config(
    page_title="Nassau Candy Factory Optimizer",
    page_icon="🍬",
    layout="wide"
)

st.title("🍬 Nassau Candy Distributor")
st.subheader("Factory Reallocation & Shipping Optimization System")

# =====================================================
# EXACT DATASET PATH
# =====================================================

BASE_DIR = r"C:\Users\Dell\Desktop\Nassau_Factory_Optimizer"
DATASET_PATH = os.path.join(BASE_DIR, "nassau.csv")

if not os.path.isfile(DATASET_PATH):
    st.error("Dataset not found!")
    st.write("Expected location:", DATASET_PATH)
    st.stop()

# =====================================================
# LOAD DATA
# =====================================================

try:
    df = pd.read_csv(DATASET_PATH)
except Exception as e:
    st.error(f"CSV loading error: {e}")
    st.stop()

if df.empty:
    st.error("Dataset is empty.")
    st.stop()

df.columns = df.columns.str.strip()

st.success(f"Dataset loaded successfully: {len(df)} records")

# =====================================================
# VALIDATE COLUMNS
# =====================================================

required_columns = [
    "Order Date",
    "Ship Date",
    "Product Name",
    "Sales",
    "Gross Profit",
    "Cost",
    "Units"
]

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    st.error("Missing columns: " + ", ".join(missing_columns))
    st.write("Available columns:", df.columns.tolist())
    st.stop()

# =====================================================
# CLEAN DATA
# =====================================================

df["Order Date"] = pd.to_datetime(
    df["Order Date"],
    errors="coerce",
    dayfirst=True
)

df["Ship Date"] = pd.to_datetime(
    df["Ship Date"],
    errors="coerce",
    dayfirst=True
)

for column in ["Sales", "Gross Profit", "Cost", "Units"]:
    df[column] = pd.to_numeric(df[column], errors="coerce")

df["Lead Days"] = (
    df["Ship Date"] - df["Order Date"]
).dt.days

df = df.dropna(
    subset=["Sales", "Gross Profit", "Cost"]
).copy()

if df.empty:
    st.error("No usable records found in CSV.")
    st.stop()

# Keep full business dataset.
# Shipping records are a separate subset.
valid_shipments = df[
    df["Lead Days"].notna() &
    (df["Lead Days"] >= 0) &
    (df["Lead Days"] <= 90)
].copy()

# =====================================================
# FACTORY DATA
# =====================================================

FACTORIES = {
    "Lot's O' Nuts": (32.881893, -111.768036),
    "Wicked Choccy's": (32.076176, -81.088371),
    "Sugar Shack": (48.119140, -96.181150),
    "Secret Factory": (41.446333, -90.565487),
    "The Other Factory": (35.117500, -89.971107)
}

PRODUCT_FACTORY = {
    "Wonka Bar - Nutty Crunch Surprise": "Lot's O' Nuts",
    "Wonka Bar - Fudge Mallows": "Lot's O' Nuts",
    "Wonka Bar - Scrumdiddlyumptious": "Lot's O' Nuts",
    "Wonka Bar - Milk Chocolate": "Wicked Choccy's",
    "Wonka Bar - Triple Dazzle Caramel": "Wicked Choccy's",
    "Laffy Taffy": "Sugar Shack",
    "SweeTARTS": "Sugar Shack",
    "Nerds": "Sugar Shack",
    "Fun Dip": "Sugar Shack",
    "Fizzy Lifting Drinks": "Sugar Shack",
    "Everlasting Gobstopper": "Secret Factory",
    "Lickable Wallpaper": "Secret Factory",
    "Wonka Gum": "Secret Factory",
    "Hair Toffee": "The Other Factory",
    "Kazookles": "The Other Factory"
}

# =====================================================
# SIDEBAR
# =====================================================

st.sidebar.title("Dashboard Filters")

regions = ["All"]

if "Region" in df.columns:
    regions += sorted(
        df["Region"].dropna().astype(str).unique().tolist()
    )

selected_region = st.sidebar.selectbox(
    "Select Region",
    regions
)

products = sorted(
    df["Product Name"].dropna().astype(str).unique().tolist()
)

selected_product = st.sidebar.selectbox(
    "Select Product",
    products
)

filtered_df = df.copy()

if selected_region != "All" and "Region" in df.columns:
    filtered_df = filtered_df[
        filtered_df["Region"].astype(str) == selected_region
    ]

# =====================================================
# KPI DASHBOARD
# =====================================================

st.header("📊 Business Overview")

total_sales = filtered_df["Sales"].sum()
total_profit = filtered_df["Gross Profit"].sum()
total_cost = filtered_df["Cost"].sum()
total_units = filtered_df["Units"].sum()

profit_margin = (
    total_profit / total_sales * 100
    if total_sales != 0 else 0
)

c1, c2, c3, c4 = st.columns(4)

c1.metric("Total Sales", f"${total_sales:,.2f}")
c2.metric("Gross Profit", f"${total_profit:,.2f}")
c3.metric("Profit Margin", f"{profit_margin:.2f}%")
c4.metric("Units Sold", f"{total_units:,.0f}")

# =====================================================
# SALES ANALYSIS
# =====================================================

st.header("📈 Sales & Profit Analytics")

left, right = st.columns(2)

with left:
    st.subheader("Sales by Product")

    sales_product = filtered_df.groupby(
        "Product Name"
    )["Sales"].sum().sort_values(ascending=False)

    st.bar_chart(sales_product)

with right:
    st.subheader("Profit by Product")

    profit_product = filtered_df.groupby(
        "Product Name"
    )["Gross Profit"].sum().sort_values(ascending=False)

    st.bar_chart(profit_product)

# =====================================================
# REGION ANALYSIS
# =====================================================

if "Region" in filtered_df.columns:

    st.subheader("Regional Performance")

    region_table = filtered_df.groupby("Region").agg(
        Sales=("Sales", "sum"),
        Profit=("Gross Profit", "sum"),
        Cost=("Cost", "sum"),
        Units=("Units", "sum")
    )

    st.dataframe(region_table, use_container_width=True)

# =====================================================
# FACTORY RECOMMENDATION
# =====================================================

st.header("🏭 Factory Recommendation")

recommended_factory = PRODUCT_FACTORY.get(
    selected_product,
    "No factory mapping available"
)

col1, col2 = st.columns(2)

with col1:
    st.write("Selected Product")
    st.info(selected_product)

with col2:
    st.write("Recommended Factory")
    st.success(recommended_factory)

st.caption(
    "Factory recommendations are based on predefined product-factory mappings."
)

# =====================================================
# FACTORY LOCATIONS
# =====================================================

st.subheader("Factory Location Information")

factory_df = pd.DataFrame([
    {
        "Factory": name,
        "Latitude": coordinates[0],
        "Longitude": coordinates[1]
    }
    for name, coordinates in FACTORIES.items()
])

st.dataframe(factory_df, use_container_width=True)

# =====================================================
# SHIPPING ML
# =====================================================

st.header("🚚 Shipping Prediction")

st.write("Total dataset records:", len(df))
st.write("Shipment records with 0–90 days lead time:", len(valid_shipments))

if valid_shipments.empty:

    st.warning(
        "No valid 0–90 day shipment records found. "
        "Shipping prediction is disabled, but the business dashboard "
        "continues to work."
    )

    st.subheader("Date Diagnostics")

    st.write("Order Date minimum:", df["Order Date"].min())
    st.write("Order Date maximum:", df["Order Date"].max())

    st.write("Ship Date minimum:", df["Ship Date"].min())
    st.write("Ship Date maximum:", df["Ship Date"].max())

    st.write("Minimum lead time:", df["Lead Days"].min())
    st.write("Maximum lead time:", df["Lead Days"].max())

    st.dataframe(
        df[["Order Date", "Ship Date", "Lead Days"]].head(10),
        use_container_width=True
    )

    st.info(
        "Verify the original dates in nassau.csv. "
        "The code will not fabricate corrected shipment dates."
    )

else:

    st.success(
        f"{len(valid_shipments)} valid shipment records are available."
    )

    st.subheader("Lead Time Distribution")

    lead_distribution = valid_shipments["Lead Days"].value_counts().sort_index()

    st.bar_chart(lead_distribution)

    # =================================================
    # MODEL TRAINING
    # =================================================

    if len(valid_shipments) >= 20:

        categorical_candidates = [
            "Ship Mode",
            "Region",
            "Division",
            "Product Name",
            "Country/Region",
            "State/Province"
        ]

        numeric_candidates = [
            "Sales",
            "Units",
            "Gross Profit",
            "Cost"
        ]

        categorical_features = [
            c for c in categorical_candidates
            if c in valid_shipments.columns
        ]

        numeric_features = [
            c for c in numeric_candidates
            if c in valid_shipments.columns
        ]

        feature_columns = categorical_features + numeric_features

        model_data = valid_shipments.dropna(
            subset=["Lead Days"]
        ).copy()

        X = model_data[feature_columns]
        y = model_data["Lead Days"]

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42
        )

        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])

        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ])

        preprocess = ColumnTransformer([
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features)
        ])

        models = {
            "Linear Regression": LinearRegression(),

            "Random Forest": RandomForestRegressor(
                n_estimators=150,
                random_state=42
            ),

            "Gradient Boosting": GradientBoostingRegressor(
                random_state=42
            )
        }

        model_results = []
        fitted_models = {}

        for name, estimator in models.items():

            pipeline = Pipeline([
                ("preprocessing", preprocess),
                ("model", estimator)
            ])

            pipeline.fit(X_train, y_train)

            predictions = pipeline.predict(X_test)

            model_results.append({
                "Model": name,
                "MAE": mean_absolute_error(y_test, predictions),
                "RMSE": np.sqrt(mean_squared_error(y_test, predictions)),
                "R2 Score": r2_score(y_test, predictions)
            })

            fitted_models[name] = pipeline

        results_df = pd.DataFrame(model_results).sort_values("MAE")

        st.subheader("Model Evaluation")

        st.dataframe(results_df, use_container_width=True)

        best_model_name = results_df.iloc[0]["Model"]
        best_model = fitted_models[best_model_name]

        st.success(f"Best model by MAE: {best_model_name}")

        # =============================================
        # PREDICTION INPUT
        # =============================================

        st.subheader("Predict Shipping Lead Time")

        prediction_input = {}

        for column in categorical_features:

            values = sorted(
                model_data[column].dropna().astype(str).unique()
            )

            if values:
                prediction_input[column] = st.selectbox(
                    column,
                    values,
                    key="cat_" + column
                )
            else:
                prediction_input[column] = "Unknown"

        for column in numeric_features:

            median_value = float(model_data[column].median())

            prediction_input[column] = st.number_input(
                column,
                value=median_value,
                key="num_" + column
            )

        if st.button("Predict Shipping Lead Time"):

            input_df = pd.DataFrame([prediction_input])

            prediction = best_model.predict(input_df)[0]

            st.metric(
                "Estimated Shipping Lead Time",
                f"{prediction:.2f} days"
            )

    else:

        st.info(
            "At least 20 valid shipment records are recommended "
            "before training and evaluating ML models."
        )

# =====================================================
# DATA PREVIEW
# =====================================================

st.header("📄 Dataset Preview")

st.dataframe(
    filtered_df.head(100),
    use_container_width=True
)

st.download_button(
    label="Download Filtered Dataset",
    data=filtered_df.to_csv(index=False).encode("utf-8"),
    file_name="nassau_filtered.csv",
    mime="text/csv"
)

st.caption(
    "Nassau Candy Distributor | Factory Reallocation & Shipping Optimization"
)
