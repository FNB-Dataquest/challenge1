# TODO: Build Streamlit app
#
# Pipeline overview:
#   1. data.load_data()  # reads from data/loan_book.csv
#   2. Split into train/test using 'set' column
#   3. model.train_model(train_df, test_df)
#   4. eda.calculate_woe_iv(), eda.plot_eda_dashboard()
#   5. dashboard.compute_business_metrics()
#   6. model.extract_coefficients()
