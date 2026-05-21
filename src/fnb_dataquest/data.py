import pandas as pd


def clean_categories(val):
    if pd.isna(val):
        return val
    return str(val).lower().replace("_", " ").strip()


def missing_report(df: pd.DataFrame) -> pd.DataFrame:
    missing = df.isnull().sum()
    missing_pct = (missing / len(df)) * 100
    report = pd.DataFrame({"Missing Values": missing, "Percentage (%)": missing_pct})
    return report[report["Missing Values"] > 0].sort_values("Missing Values", ascending=False)


def dtype_report(df: pd.DataFrame) -> pd.DataFrame:
    return df.dtypes.rename("dtype")


def categorical_cardinality(df: pd.DataFrame) -> dict[str, pd.Series]:
    cat_cols = df.select_dtypes(include=["object"]).columns
    return {col: df[col].value_counts() for col in cat_cols if col != "applicant_id_hash"}


def load_data(filepath="data/loan_book.csv"):
    df = pd.read_csv(filepath)

    print(f"Dataset shape: {df.shape}")

    print("--- Missing Values Report ---")
    print(missing_report(df))

    print("\n--- Data Types Check ---")
    print(dtype_report(df))

    print("--- Numerical Columns Outlier Check ---")
    print(
        df[
            ["age", "annual_income", "employment_length_years", "loan_amount", "dti_ratio"]
        ].describe()
    )

    print("\n--- Categorical Columns Consistency & Cardinality ---")
    cardinality = categorical_cardinality(df)
    for col, counts in cardinality.items():
        print(f"\nValue counts for {col} (Unique: {len(counts)}):")
        print(counts.head(10))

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
