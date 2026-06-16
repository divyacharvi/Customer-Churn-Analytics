import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
# ==========================
# LOAD DATASET
# ==========================

df = pd.read_csv("../data/European_Bank.csv")

print("First 5 Rows:")
print(df.head())

print("\nShape:")
print(df.shape)

print("\nColumns:")
print(df.columns)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicates:")
print(df.duplicated().sum())

print("\nExited Distribution:")
print(df["Exited"].value_counts())

churn_rate = df["Exited"].mean() * 100

print(f"\nOverall Churn Rate: {churn_rate:.2f}%")

# ==========================
# DATA CLEANING
# ==========================

print("\n" + "="*50)
print("DATA CLEANING")
print("="*50)

df.drop(
    ['CustomerId', 'Surname'],
    axis=1,
    inplace=True
)

print("\nColumns After Cleaning:")
print(df.columns)

print("\nExited Values:")
print(df["Exited"].unique())

print("\nHasCrCard Values:")
print(df["HasCrCard"].unique())

print("\nIsActiveMember Values:")
print(df["IsActiveMember"].unique())

print("\nGeography:")
print(df["Geography"].unique())

print("\nGender:")
print(df["Gender"].unique())

print("\nDataset Shape After Cleaning:")
print(df.shape)

# Save cleaned dataset
df.to_csv(
    "../data/cleaned_bank_data.csv",
    index=False
)

# ==========================
# FEATURE ENGINEERING
# ==========================

print("\n" + "="*50)
print("FEATURE ENGINEERING")
print("="*50)

# Age Segmentation
df['Age_Group'] = pd.cut(
    df['Age'],
    bins=[0, 30, 45, 60, 100],
    labels=['Young', 'Adult', 'Mature', 'Senior']
)

print("\nAge Group Distribution:")
print(df['Age_Group'].value_counts())

# Credit Score Segmentation
df['Credit_Group'] = pd.cut(
    df['CreditScore'],
    bins=[0, 500, 700, 1000],
    labels=['Low', 'Medium', 'High']
)

print("\nCredit Group Distribution:")
print(df['Credit_Group'].value_counts())

# Tenure Segmentation
df['Tenure_Group'] = pd.cut(
    df['Tenure'],
    bins=[-1, 3, 7, 10],
    labels=['New', 'Mid-Term', 'Long-Term']
)

print("\nTenure Group Distribution:")
print(df['Tenure_Group'].value_counts())

# Balance Segmentation
df['Balance_Group'] = pd.cut(
    df['Balance'],
    bins=[-1, 1, 100000, 300000],
    labels=[
        'Zero Balance',
        'Low Balance',
        'High Balance'
    ]
)

print("\nBalance Group Distribution:")
print(df['Balance_Group'].value_counts())

print("\nDataset Shape After Feature Engineering:")
print(df.shape)

# ==========================
# KPI ANALYSIS
# ==========================

print("\n" + "="*50)
print("KPI ANALYSIS")
print("="*50)

overall_churn = df['Exited'].mean() * 100

print(f"\nOverall Churn Rate: {overall_churn:.2f}%")

# Geography Churn Rate
geo_churn = df.groupby('Geography')['Exited'].mean() * 100
geo_churn = geo_churn.sort_values(ascending=False)

print("\nGeography Churn Rate:")
print(geo_churn)

# Gender Churn Rate
gender_churn = df.groupby('Gender')['Exited'].mean() * 100
gender_churn = gender_churn.sort_values(ascending=False)

print("\nGender Churn Rate:")
print(gender_churn)

# Age Group Churn Rate
age_churn = df.groupby('Age_Group')['Exited'].mean() * 100
age_churn = age_churn.sort_values(ascending=False)

print("\nAge Group Churn Rate:")
print(age_churn)

# Credit Group Churn Rate
credit_churn = df.groupby('Credit_Group')['Exited'].mean() * 100
credit_churn = credit_churn.sort_values(ascending=False)

print("\nCredit Group Churn Rate:")
print(credit_churn)

# Tenure Group Churn Rate
tenure_churn = df.groupby('Tenure_Group')['Exited'].mean() * 100
tenure_churn = tenure_churn.sort_values(ascending=False)

print("\nTenure Group Churn Rate:")
print(tenure_churn)

# Balance Group Churn Rate
balance_churn = df.groupby('Balance_Group')['Exited'].mean() * 100
balance_churn = balance_churn.sort_values(ascending=False)

print("\nBalance Group Churn Rate:")
print(balance_churn)
# ==========================
# COMPARATIVE ANALYSIS
# ==========================

print("\n" + "="*50)
print("ACTIVE VS INACTIVE ANALYSIS")
print("="*50)

active_churn = pd.crosstab(
    df['IsActiveMember'],
    df['Exited'],
    normalize='index'
) * 100

print(active_churn)
print("\n" + "="*50)
print("PRODUCT ANALYSIS")
print("="*50)

product_churn = pd.crosstab(
    df['NumOfProducts'],
    df['Exited'],
    normalize='index'
) * 100

print(product_churn)
print("\n" + "="*50)
print("CREDIT CARD ANALYSIS")
print("="*50)

card_churn = pd.crosstab(
    df['HasCrCard'],
    df['Exited'],
    normalize='index'
) * 100

print(card_churn)
premium_customers = df[
    df['Balance'] > 100000
]
print("\nPremium Customers:")
print(len(premium_customers))
premium_churn = (
    premium_customers['Exited'].mean() * 100
)

print(
    f"\nPremium Customer Churn Rate: "
    f"{premium_churn:.2f}%"
)
lost_balance = df[
    df['Exited'] == 1
]['Balance'].sum()

print(
    f"\nTotal Balance Lost Due To Churn: "
    f"{lost_balance:,.2f}"
)
avg_salary_churned = df[
    df['Exited']==1
]['EstimatedSalary'].mean()

print(
    f"\nAverage Salary of Churned Customers: "
    f"{avg_salary_churned:,.2f}"
)
plt.figure(figsize=(8,5))

geo_churn.plot(kind='bar')

plt.title("Churn Rate by Geography")
plt.xlabel("Country")
plt.ylabel("Churn Rate (%)")

plt.tight_layout()

plt.savefig("../charts/geography_churn.png")

plt.show()
plt.figure(figsize=(8,5))

gender_churn.plot(kind='bar')

plt.title("Gender Churn Rate")
plt.xlabel("Gender")
plt.ylabel("Churn Rate (%)")

plt.tight_layout()

plt.savefig("../charts/gender_churn.png")

plt.show()
plt.figure(figsize=(8,5))

age_churn.plot(kind='bar')

plt.title("Age Group Churn Rate")
plt.xlabel("Age Group")
plt.ylabel("Churn Rate (%)")

plt.tight_layout()

plt.savefig("../charts/age_churn.png")

plt.show()
plt.figure(figsize=(8,5))

credit_churn.plot(kind='bar')

plt.title("Credit Score Group Churn")
plt.xlabel("Credit Group")
plt.ylabel("Churn Rate (%)")

plt.tight_layout()

plt.savefig("../charts/credit_churn.png")

plt.show()
plt.figure(figsize=(8,5))

tenure_churn.plot(kind='bar')

plt.title("Tenure Group Churn")
plt.xlabel("Tenure Group")
plt.ylabel("Churn Rate (%)")

plt.tight_layout()

plt.savefig("../charts/tenure_churn.png")

plt.show()
plt.figure(figsize=(8,5))

balance_churn.plot(kind='bar')

plt.title("Balance Group Churn")
plt.xlabel("Balance Group")
plt.ylabel("Churn Rate (%)")

plt.tight_layout()

plt.savefig("../charts/balance_churn.png")

plt.show()
plt.figure(figsize=(8,5))

sns.boxplot(
    x='Exited',
    y='Balance',
    data=df
)

plt.title("Balance Distribution by Churn")

plt.tight_layout()

plt.savefig("../charts/balance_boxplot.png")

plt.show()
plt.figure(figsize=(10,6))

corr_matrix = df.select_dtypes(
    include=['int64','float64']
).corr()

sns.heatmap(
    corr_matrix,
    annot=True,
    cmap='coolwarm'
)

plt.title("Correlation Heatmap")

plt.tight_layout()

plt.savefig("../charts/heatmap.png")

plt.show()
