import streamlit as st
import pandas as pd

st.set_page_config(
    page_title="Customer Churn Analytics",
    layout="wide"
)
@st.cache_data
def load_data():
    return pd.read_csv("data/European_Bank.csv")

df = load_data()

st.title("Customer Segmentation & Churn Analytics in European Banking")

# KPIs
total_customers = len(df)
churned_customers = df["Exited"].sum()
churn_rate = round(df["Exited"].mean()*100, 2)

col1, col2, col3 = st.columns(3)

col1.metric("Total Customers", total_customers)
col2.metric("Churned Customers", churned_customers)
col3.metric("Churn Rate (%)", churn_rate)

st.divider()

# Geography
st.subheader("Geography Wise Churn")

geo = df.groupby("Geography")["Exited"].mean()*100
st.bar_chart(geo)

# Gender
st.subheader("Gender Wise Churn")

gender = df.groupby("Gender")["Exited"].mean()*100
st.bar_chart(gender)

# Age Distribution
st.subheader("Age Distribution")

st.bar_chart(
    df["Age"].value_counts().sort_index()
)

# Balance Distribution
st.subheader("Balance Distribution")

st.line_chart(df["Balance"])

# Data Preview
st.subheader("Dataset Preview")

st.dataframe(df.head(20))
st.sidebar.header("Filters")

country = st.sidebar.multiselect(
    "Select Country",
    df["Geography"].unique(),
    default=df["Geography"].unique()
)

gender_filter = st.sidebar.multiselect(
    "Select Gender",
    df["Gender"].unique(),
    default=df["Gender"].unique()
)

filtered_df = df[
    (df["Geography"].isin(country))
    &
    (df["Gender"].isin(gender_filter))
]
st.subheader("High Value Customer Analysis")

premium = filtered_df[
    filtered_df["Balance"] > 100000
]

premium_count = len(premium)

premium_churn = round(
    premium["Exited"].mean()*100,
    2
)

st.write(
    f"Premium Customers: {premium_count}"
)

st.write(
    f"Premium Customer Churn Rate: {premium_churn}%"
)
lost_balance = filtered_df[
    filtered_df["Exited"] == 1
]["Balance"].sum()

st.subheader("Revenue Risk")

st.metric(
    "Balance Lost Due To Churn",
    f"${lost_balance:,.0f}"
)
