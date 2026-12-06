from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split


def main() -> None:
    base_dir = Path(__file__).resolve().parent.parent
    raw_path = base_dir / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    out_dir = base_dir / "data" / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(raw_path)
    print(f"Ukuran data awal: {df.shape[0]} baris, {df.shape[1]} kolom")

    # Cek duplikasi baris
    dup_count = df.duplicated().sum()
    print(f"Jumlah baris duplikat: {dup_count}")

    # Buang customerID karena hanya identitas, bukan fitur prediksi
    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])

    # Konversi TotalCharges ke numerik (nilai spasi/kosong otomatis jadi NaN)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    missing_per_col = df.isna().sum()
    print("\nMissing value per kolom:")
    print(missing_per_col[missing_per_col > 0])

    # Stratified split 80% train / 20% test sebelum imputasi agar bebas data leakage
    train_df, test_df = train_test_split(
        df,
        test_size=0.2,
        stratify=df["Churn"],
        random_state=42,
    )

    # Imputasi median TotalCharges dihitung dari train_df lalu diterapkan ke keduanya
    median_total_charges = train_df["TotalCharges"].median()
    train_df = train_df.copy()
    test_df = test_df.copy()
    train_df["TotalCharges"] = train_df["TotalCharges"].fillna(median_total_charges)
    test_df["TotalCharges"] = test_df["TotalCharges"].fillna(median_total_charges)

    print(f"\nMedian TotalCharges (dari train): {median_total_charges:.2f}")
    print(f"Train shape: {train_df.shape} | Test shape: {test_df.shape}")
    print("Proporsi Churn (train):")
    print(train_df["Churn"].value_counts(normalize=True))
    print("Proporsi Churn (test):")
    print(test_df["Churn"].value_counts(normalize=True))

    train_df.to_csv(out_dir / "train.csv", index=False)
    test_df.to_csv(out_dir / "test.csv", index=False)
    print("\nBerhasil menyimpan train.csv dan test.csv ke folder data/processed/")


if __name__ == "__main__":
    main()