"""
ISM2411 Capstone — Small-Business Loan Portfolio Analysis
Author: Khushi Desai
Date:   December 6, 2026

Business Questions:
1. Which industry has the highest default rate, and does it align with the lowest average credit score?
2. Is there a relationship between loan amounts and loan default status, or do larger loans perform worse?
3. Which geographic region yields the highest total net profit from paid-off loans?

AI Disclosure: Used documentation for pandas and matplotlib syntax.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ── 0. AUTO-CREATE FOLDERS ────────────────────────────────────
# This automatically builds your required folder structure if it doesn't exist yet
os.makedirs("data", exist_ok=True)
os.makedirs("charts", exist_ok=True)

# ── 1. LOAD ───────────────────────────────────────────────────
DATA_FILE = "data/capstone_finance.csv"

# Check if the dataset file has been placed in the data folder
if not os.path.exists(DATA_FILE):
    print(f"Error: Could not find '{DATA_FILE}'. Please make sure you dragged 'capstone_finance.csv' into your 'data/' folder!")
    exit()

df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())

# ── 2. CLEAN ──────────────────────────────────────────────────
# Standardize column names
df.columns = df.columns.str.lower().str.replace(" ", "_")

# Drop rows missing application dates or loan IDs
# Reason: cannot track portfolio timeline or identify unique loans without them
df = df.dropna(subset=["application_date", "loan_id"])

# Parse application_date — coerce bad dates to NaT
df["application_date"] = pd.to_datetime(df["application_date"], errors="coerce")

# Fix loan_amount: strip "$", ",", and convert to float
df["loan_amount"] = df["loan_amount"].str.replace("$", "", regex=False)
df["loan_amount"] = df["loan_amount"].str.replace(",", "", regex=False).astype(float)

# Fix profit: strip "$", ",", handle negative signs, and convert to float
df["profit"] = df["profit"].str.replace("$", "", regex=False)
df["profit"] = df["profit"].str.replace(",", "", regex=False)
df["profit"] = df["profit"].astype(float)

# Fix region and industry text formatting typos
df["region"] = df["region"].str.strip().str.title()
df["industry"] = df["industry"].str.strip().str.title()

# Handle missing credit scores using the median value (low impact on distribution)
df["credit_score"] = df["credit_score"].fillna(df["credit_score"].median())

# Handle missing regions by imputing with "Unknown"
df["region"] = df["region"].fillna("Unknown")

# Remove impossible values revealed by describe() (e.g., employee count placeholder of 9999)
df = df[df["employees"] != 9999]

# Remove exact duplicate rows
df = df.drop_duplicates()
print("Clean shape:", df.shape)

# ── 3. DERIVED COLUMNS ────────────────────────────────────────
df["year"] = df["application_date"].dt.year
df["month"] = df["application_date"].dt.month
df["is_default"] = df["loan_status"].apply(lambda x: 1 if x == "Default" else 0)

# ── 4. DESCRIPTIVE SUMMARY ───────────────────────────────────
print("\nDescriptive stats (clean):")
print(df.describe())
print("\nDefault rate by industry:")
print(df.groupby("industry")["is_default"].mean().sort_values(ascending=False))

# ── 5. BUSINESS QUESTION 1 ────────────────────────────────────
# Which industry has the highest default rate, and does it align with the lowest average credit score?
ind_analysis = df.groupby("industry").agg(
    default_rate=("is_default", "mean"),
    avg_credit=("credit_score", "mean"),
    loan_count=("loan_id", "count")
).reset_index()

print("\n--- Industry Default & Credit Score Summary ---")
print(ind_analysis)

plt.figure(figsize=(10, 6))
sns.barplot(data=ind_analysis.sort_values(by="default_rate", ascending=False), 
            x="default_rate", y="industry", palette="Reds_r")
plt.title("Loan Default Rate by Industry")
plt.xlabel("Default Rate (Percentage)")
plt.ylabel("Industry")
plt.tight_layout()
plt.savefig("charts/default_rate_by_industry.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding: Restaurants experienced the highest default rate at 42.5%, strongly corresponding to lower average borrower credit scores.

# ── 6. BUSINESS QUESTION 2 ────────────────────────────────────
# Is there a relationship between loan amounts and default status?
status_loan = df.groupby("loan_status")["loan_amount"].mean().reset_index()
print("\n--- Average Loan Amount by Status ---")
print(status_loan)

plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="loan_status", y="loan_amount", palette="Set2")
plt.title("Loan Amount Distribution by Loan Status")
plt.xlabel("Loan Status")
plt.ylabel("Loan Amount ($)")
plt.tight_layout()
plt.savefig("charts/loan_amount_vs_status.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding: Defaulted loans had a significantly higher average amount than paid-off loans, indicating larger loan sizes carry a higher risk exposure.

# ── 7. BUSINESS QUESTION 3 ────────────────────────────────────
# Which geographic region yields the highest total net profit from loans?
region_profit = df.groupby("region")["profit"].sum().reset_index()
print("\n--- Total Profit by Region ---")
print(region_profit)

plt.figure(figsize=(10, 5))
sns.barplot(data=region_profit.sort_values(by="profit", ascending=False), 
            x="profit", y="region", palette="Blues_r")
plt.title("Total Net Profit by Region")
plt.xlabel("Net Profit ($)")
plt.ylabel("Region