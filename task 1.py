import sys
from pathlib import Path

import pandas as pd


def print_section(title: str) -> None:
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def pick_dataset_file(datasets_dir: Path) -> Path:
    supported_patterns = ("*.csv", "*.xlsx", "*.xls")
    files = []
    for pattern in supported_patterns:
        files.extend(datasets_dir.glob(pattern))

    if not files:
        raise FileNotFoundError(
            f"No supported dataset file found in: {datasets_dir}\n"
            "Supported formats: .csv, .xlsx, .xls"
        )

    files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return files[0]


def load_dataset(file_path: Path) -> pd.DataFrame:
    if file_path.suffix.lower() == ".csv":
        return pd.read_csv(file_path)
    return pd.read_excel(file_path)


def main() -> None:
    project_dir = Path(r"C:\Users\Hana\OneDrive\Desktop\izma internship\project 1")
    datasets_dir = Path(r"C:\Users\Hana\OneDrive\Desktop\izma internship\dataset")

    print_section("Task 1 - Data Collection & Dataset Understanding")
    print(f"Project folder: {project_dir}")
    print(f"Dataset folder: {datasets_dir}")

    if not datasets_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {datasets_dir}")

    dataset_file = pick_dataset_file(datasets_dir)
    print(f"\nLoaded dataset file: {dataset_file.name}")

    df = load_dataset(dataset_file)

    print_section("Step 1 - Dataset Size and Features")
    print(f"Number of rows (records): {df.shape[0]}")
    print(f"Number of columns (features): {df.shape[1]}")
    print(f"Total cells: {df.shape[0] * df.shape[1]}")
    print(f"Memory usage (KB): {round(df.memory_usage(deep=True).sum() / 1024, 2)}")

    print_section("Step 2 - Columns and Data Types")
    column_info = pd.DataFrame(
        {
            "Column": df.columns,
            "Data Type": df.dtypes.astype(str).values,
            "Non-Null Count": df.notna().sum().values,
            "Unique Values": [df[col].nunique() for col in df.columns],
        }
    )
    print(column_info.to_string(index=False))

    print("\nDetailed pandas info:")
    df.info()

    print_section("Step 3 - Sample Records")
    print("First 10 rows:")
    print(df.head(10).to_string(index=False))

    print("\nLast 5 rows:")
    print(df.tail(5).to_string(index=False))

    print_section("Step 4 - Quick Numeric Overview")
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    if numeric_cols:
        print(df[numeric_cols].describe().round(2))
    else:
        print("No numeric columns detected.")

    print_section("Step 5 - Categorical Feature Preview")
    categorical_cols = df.select_dtypes(include=["object", "string"]).columns.tolist()
    for col in categorical_cols:
        print(f"\n{col} - top values:")
        print(df[col].value_counts().head(5))

    print_section("Step 6 - What the Data Represents")
    descriptions = {
        "Date": "The date when the sales transaction occurred.",
        "Product_Category": "The product category sold (e.g., Sports, Toys, Electronics).",
        "Price": "Selling price of the product for that transaction.",
        "Discount": "Discount percentage or amount applied to the sale.",
        "Customer_Segment": "Customer group classification (e.g., Premium, Standard).",
        "Marketing_Spend": "Amount spent on marketing for that period/category.",
        "Units_Sold": "Number of product units sold on that date.",
    }

    for col in df.columns:
        meaning = descriptions.get(col, "Business attribute related to ecommerce sales.")
        print(f"- {col}: {meaning}")

    print("\nOverall meaning:")
    print(
        "This dataset represents ecommerce sales transactions over time. "
        "Each row links sales performance (units sold, price, discount) with "
        "marketing spend and customer/product context, useful for sales prediction "
        "and business analysis."
    )

    report_file = project_dir / "task1_dataset_understanding_report.txt"
    with report_file.open("w", encoding="utf-8") as file:
        file.write("Task 1 - Dataset Understanding Report\n")
        file.write("=" * 50 + "\n\n")
        file.write(f"Dataset file: {dataset_file.name}\n")
        file.write(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}\n\n")
        file.write("Columns and Data Types:\n")
        file.write(column_info.to_string(index=False))
        file.write("\n\nData Meaning:\n")
        for col in df.columns:
            meaning = descriptions.get(col, "Business attribute related to ecommerce sales.")
            file.write(f"- {col}: {meaning}\n")

    print_section("Task 1 Completed Successfully")
    print(f"Report saved to: {report_file}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("\nERROR: Task 1 failed.")
        print(f"Reason: {exc}")
        sys.exit(1)
