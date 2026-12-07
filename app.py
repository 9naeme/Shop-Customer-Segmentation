import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

DATA_URL = "https://raw.githubusercontent.com/DataThinkers/Datasets/main/DS/Mall_Customers.csv"
FEATURES = ["Annual Income (k$)", "Spending Score (1-100)"]

# Descriptive names for the five groups produced by this model.
SEGMENT_NAMES = {
    0: "Average Income, Average Spending",
    1: "High Income, High Spending",
    2: "Low Income, High Spending",
    3: "High Income, Low Spending",
    4: "Low Income, Low Spending",
}

st.set_page_config(page_title="Shop Customer Analytics", page_icon="🛍️", layout="wide")

@st.cache_data
def load_data():
    return pd.read_csv(DATA_URL)

@st.cache_resource
def train_model(data):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(data[FEATURES])
    model = KMeans(n_clusters=5, init="k-means++", random_state=42, n_init=10)
    result = data.copy()
    result["Cluster"] = model.fit_predict(X_scaled)
    return scaler, model, result

st.title("🛍️ Shop Customer Analytics")
st.caption("Customer segmentation using the K-Means machine learning algorithm")
st.write("Explore customer groups based on annual income and spending score, and try the model with a new customer.")

try:
    df = load_data()
    scaler, model, clustered_df = train_model(df)
except Exception:
    st.error("The dataset or model could not be loaded. Check your internet connection and try again.")
    st.stop()

counts = clustered_df["Cluster"].value_counts().sort_index()
count_df = counts.rename_axis("Cluster").reset_index(name="Customers")
count_df["Customer segment"] = count_df["Cluster"].map(SEGMENT_NAMES)
count_df = count_df[["Customer segment", "Customers"]]

c1, c2, c3 = st.columns(3)
c1.metric("Customers analysed", f"{len(clustered_df):,}")
c2.metric("Customer segments", int(clustered_df["Cluster"].nunique()))
c3.metric("Missing segment assignments", int(clustered_df["Cluster"].isna().sum()))

st.divider()
left, right = st.columns([1.4, 1])

with left:
    st.subheader("Customer segmentation")
    fig, ax = plt.subplots(figsize=(8, 5))
    for cluster_id in sorted(clustered_df["Cluster"].unique()):
        subset = clustered_df[clustered_df["Cluster"] == cluster_id]
        ax.scatter(
            subset[FEATURES[0]], subset[FEATURES[1]], s=42, alpha=0.75,
            label=SEGMENT_NAMES.get(int(cluster_id), f"Segment {cluster_id}")
        )
    centers_original = scaler.inverse_transform(model.cluster_centers_)
    ax.scatter(
        centers_original[:, 0], centers_original[:, 1], s=180, marker="X",
        edgecolors="black", label="Centroids"
    )
    ax.set_xlabel("Annual Income (k$)")
    ax.set_ylabel("Spending Score (1–100)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    st.pyplot(fig)
    plt.close(fig)

with right:
    st.subheader("Customers in each segment")
    st.bar_chart(count_df.set_index("Customer segment"))
    st.dataframe(count_df, use_container_width=True, hide_index=True)

st.subheader("What the segments mean")
summary = clustered_df.groupby("Cluster")[FEATURES].mean().round(1)
summary.insert(0, "Customer segment", [
    SEGMENT_NAMES.get(int(cluster_id), "Customer segment")
    for cluster_id in summary.index
])
summary.index.name = "Model label"
st.dataframe(summary, use_container_width=True)

st.divider()
st.subheader("Try the model with a new customer")
st.write("Enter an annual income and spending score. The trained K-Means model will assign the customer to the closest learned segment.")

with st.form("customer_prediction"):
    col1, col2 = st.columns(2)
    income = col1.number_input(
        "Annual income (in thousands of dollars, k$)",
        min_value=0.0, max_value=300.0, value=50.0, step=1.0
    )
    spending = col2.number_input(
        "Spending score (1–100)",
        min_value=1, max_value=100, value=50, step=1
    )
    submitted = st.form_submit_button("Predict customer segment")

if submitted:
    new_customer = pd.DataFrame([[income, spending]], columns=FEATURES)
    new_scaled = scaler.transform(new_customer)
    predicted_cluster = int(model.predict(new_scaled)[0])
    st.success(f"Predicted customer segment: {SEGMENT_NAMES.get(predicted_cluster, 'Customer segment')}.")

with st.expander("View the dataset"):
    display_df = clustered_df.copy()
    display_df["Customer segment"] = display_df["Cluster"].map(SEGMENT_NAMES)
    display_df = display_df.drop(columns=["Cluster"])
    st.dataframe(display_df, use_container_width=True)

st.caption("Educational project demonstration. Segment names describe the average income and spending patterns found by the model.")
