import pandas as pd


def clean_categories(val):
    if pd.isna(val):
        return val
    return str(val).lower().replace("_", " ").strip()


def load_data(filepath="data/loan_book.csv"):
    df = pd.read_csv(filepath)

    print(f"Dataset shape: {df.shape}")
    df.head()

    missing_count = df.isnull().sum()
    missing_pct = (df.isnull().sum() / len(df)) * 100
    data_quality_df = pd.DataFrame({"Missing Values": missing_count, "Percentage (%)": missing_pct})
    print("--- Missing Values Report ---")
    print(
        data_quality_df[data_quality_df["Missing Values"] > 0].sort_values(
            by="Missing Values", ascending=False
        )
    )

    print("\n--- Data Types Check ---")
    print(df.dtypes)

    print("--- Numerical Columns Outlier Check ---")
    print(
        df[
            ["age", "annual_income", "employment_length_years", "loan_amount", "dti_ratio"]
        ].describe()
    )

    print("\n--- Categorical Columns Consistency & Cardinality ---")
    cat_cols = df.select_dtypes(include=["object"]).columns
    for col in cat_cols:
        if col != "applicant_id_hash":
            print(f"\nValue counts for {col} (Unique: {df[col].nunique()}):")
            print(df[col].value_counts().head(10))

    df["home_ownership"] = df["home_ownership"].apply(clean_categories)
    df["loan_purpose"] = df["loan_purpose"].apply(clean_categories)

    home_map = {"renting": "rent"}
    df["home_ownership"] = df["home_ownership"].replace(home_map)

    df["application_date"] = pd.to_datetime(df["application_date"], errors="coerce", dayfirst=False)

    df["app_year"] = df["application_date"].dt.year
    df["app_month"] = df["application_date"].dt.month

    print("Standardized 'home_ownership' unique values:", df["home_ownership"].unique())
    print("Standardized 'loan_purpose' unique values:", df["loan_purpose"].unique()[:10])
    print("Date parsing complete. Null dates remaining:", df["application_date"].isna().sum())

    return df
