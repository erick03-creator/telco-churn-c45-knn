from pathlib import Path
import pandas as pd


def to_arff(df: pd.DataFrame, relation_name: str, out_path: Path, nominal_domains: dict[str, list[str]]) -> None:
    lines: list[str] = [f"@relation {relation_name}", ""]

    for col in df.columns:
        if col in nominal_domains:
            vals = ",".join(nominal_domains[col])
            lines.append(f"@attribute {col} {{{vals}}}")
        else:
            lines.append(f"@attribute {col} numeric")

    lines.append("")
    lines.append("@data")

    for _, row in df.iterrows():
        formatted_vals: list[str] = []
        for col in df.columns:
            val = row[col]
            if pd.isna(val):
                formatted_vals.append("?")
            elif col in nominal_domains:
                s = str(val).replace("'", "\\'")
                formatted_vals.append(f"'{s}'")
            else:
                formatted_vals.append(str(val))
        lines.append(",".join(formatted_vals))

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    base_dir = Path(__file__).resolve().parent.parent
    proc_dir = base_dir / "data" / "processed"

    train_df = pd.read_csv(proc_dir / "train.csv")
    test_df = pd.read_csv(proc_dir / "test.csv")
    combined_df = pd.concat([train_df, test_df], ignore_index=True)

    nominal_domains: dict[str, list[str]] = {}
    for col in combined_df.columns:
        if not pd.api.types.is_numeric_dtype(combined_df[col]):
            uniques = sorted(combined_df[col].dropna().astype(str).unique().tolist())
            nominal_domains[col] = [f"'{u.replace(chr(39), chr(92) + chr(39))}'" for u in uniques]

    # Simpan tanpa tanda kutip ganda di definisi atribut
    clean_domains: dict[str, list[str]] = {}
    for col in combined_df.columns:
        if not pd.api.types.is_numeric_dtype(combined_df[col]):
            uniques = sorted(combined_df[col].dropna().astype(str).unique().tolist())
            clean_domains[col] = [f"'{u.replace(chr(39), '')}'" for u in uniques]
            train_df[col] = train_df[col].astype(str).str.replace("'", "", regex=False)
            test_df[col] = test_df[col].astype(str).str.replace("'", "", regex=False)

    train_arff = proc_dir / "train.arff"
    test_arff = proc_dir / "test.arff"

    to_arff(train_df, "telco_churn_train", train_arff, clean_domains)
    to_arff(test_df, "telco_churn_test", test_arff, clean_domains)

    print("Berhasil membuat:")
    print(f"- {train_arff}")
    print(f"- {test_arff}")


if __name__ == "__main__":
    main()