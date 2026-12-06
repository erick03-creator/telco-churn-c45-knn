from pathlib import Path
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def main() -> None:
    base_dir = Path(__file__).resolve().parent.parent
    pred_path = base_dir / "data" / "processed" / "c45_predictions.csv"

    df = pd.read_csv(pred_path)
    y_true = df["Actual"]
    y_pred = df["C45_Pred"]

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, pos_label="Yes", zero_division=0)
    rec = recall_score(y_true, y_pred, pos_label="Yes", zero_division=0)
    f1 = f1_score(y_true, y_pred, pos_label="Yes", zero_division=0)
    kappa = cohen_kappa_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=["No", "Yes"])

    print("=== HASIL EVALUASI MODEL C4.5 (DATA TESTING 20%) ===")
    print(f"Accuracy       : {acc:.4f} ({acc * 100:.2f}%)")
    print(f"Precision (Yes): {prec:.4f} ({prec * 100:.2f}%)")
    print(f"Recall (Yes)   : {rec:.4f} ({rec * 100:.2f}%)")
    print(f"F1-Score (Yes) : {f1:.4f} ({f1 * 100:.2f}%)")
    print(f"Cohen's Kappa  : {kappa:.4f}")

    print("\nConfusion Matrix (Baris = Aktual, Kolom = Prediksi):")
    cm_df = pd.DataFrame(
        cm,
        index=["Aktual: No", "Aktual: Yes"],
        columns=["Prediksi: No", "Prediksi: Yes"],
    )
    print(cm_df)

    print("\nClassification Report Lengkap:")
    print(classification_report(y_true, y_pred, digits=4))


if __name__ == "__main__":
    main()