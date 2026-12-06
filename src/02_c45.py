from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
import numpy as np
import pandas as pd


@dataclass
class TreeNode:
    is_leaf: bool
    prediction: str
    feature: str | None = None
    threshold: float | None = None
    children: dict[str, "TreeNode"] | None = None
    left: "TreeNode | None" = None
    right: "TreeNode | None" = None


def calc_entropy(labels: pd.Series) -> float:
    total = len(labels)
    if total == 0:
        return 0.0
    probs = labels.value_counts(normalize=True).to_numpy(dtype=float)
    probs = probs[probs > 0]
    return float(-np.sum(probs * np.log2(probs)))


def majority_class(labels: pd.Series) -> str:
    counts = labels.value_counts()
    return str(counts.index[0])


def categorical_stats(df: pd.DataFrame, feature: str, target: str) -> tuple[float, float]:
    """Mengembalikan (information_gain, gain_ratio) untuk fitur kategorikal."""
    parent_entropy = calc_entropy(df[target])
    total = len(df)
    if total == 0:
        return 0.0, 0.0

    weighted_entropy = 0.0
    split_info = 0.0

    for _, group in df.groupby(feature, observed=False):
        weight = len(group) / total
        if weight > 0:
            weighted_entropy += weight * calc_entropy(group[target])
            split_info -= weight * np.log2(weight)

    info_gain = parent_entropy - weighted_entropy
    if info_gain <= 0 or split_info == 0:
        return max(0.0, float(info_gain)), 0.0

    gain_ratio = float(info_gain / split_info)
    return float(info_gain), gain_ratio


def best_numeric_stats(
    df: pd.DataFrame,
    feature: str,
    target: str,
    max_thresholds: int = 100,
    min_samples_leaf: int = 5,
) -> tuple[float, float, float]:
    """Mengembalikan (information_gain, gain_ratio, best_threshold) untuk fitur numerik."""
    parent_entropy = calc_entropy(df[target])
    total = len(df)
    if total < 2 * min_samples_leaf:
        return 0.0, 0.0, 0.0

    col_vals = df[feature].to_numpy(dtype=float)
    unique_vals = np.unique(col_vals)
    if len(unique_vals) <= 1:
        return 0.0, 0.0, 0.0

    midpoints = (unique_vals[:-1] + unique_vals[1:]) / 2.0
    if len(midpoints) > max_thresholds:
        # Gunakan persentil agar titik pemisah merata di seluruh distribusi
        percentiles = np.linspace(1, 99, max_thresholds)
        candidates = np.unique(np.percentile(col_vals, percentiles))
    else:
        candidates = midpoints

    best_ig = 0.0
    best_gr = 0.0
    best_thresh = float(candidates[0])

    labels_arr = df[target].to_numpy()
    classes = np.unique(labels_arr)

    for thresh in candidates:
        left_mask = col_vals <= thresh
        right_mask = ~left_mask
        n_left = int(np.sum(left_mask))
        n_right = total - n_left

        if n_left < min_samples_leaf or n_right < min_samples_leaf:
            continue

        def arr_entropy(mask: np.ndarray, n: int) -> float:
            sub = labels_arr[mask]
            ent = 0.0
            for c in classes:
                p = np.sum(sub == c) / n
                if p > 0:
                    ent -= p * np.log2(p)
            return float(ent)

        w_left = n_left / total
        w_right = n_right / total
        weighted_entropy = w_left * arr_entropy(left_mask, n_left) + w_right * arr_entropy(
            right_mask, n_right
        )
        ig = float(parent_entropy - weighted_entropy)
        if ig <= 0:
            continue

        split_info = 0.0
        for w in (w_left, w_right):
            if w > 0:
                split_info -= w * np.log2(w)

        if split_info == 0:
            continue

        gr = float(ig / split_info)
        if gr > best_gr:
            best_gr = gr
            best_ig = ig
            best_thresh = float(thresh)

    return best_ig, best_gr, best_thresh


def build_c45_tree(
    df: pd.DataFrame,
    features: list[str],
    target: str,
    depth: int = 0,
    max_depth: int = 5,
    min_samples_split: int = 10,
    min_samples_leaf: int = 5,
) -> TreeNode:
    labels = df[target]
    default_pred = majority_class(labels)

    if (
        labels.nunique() <= 1
        or depth >= max_depth
        or len(df) < min_samples_split
        or not features
    ):
        return TreeNode(is_leaf=True, prediction=default_pred)

    # Kumpulkan kandidat (feature, ig, gr, thresh, is_numeric)
    candidates: list[tuple[str, float, float, float | None, bool]] = []

    for feat in features:
        if pd.api.types.is_numeric_dtype(df[feat]):
            ig, gr, thresh = best_numeric_stats(
                df, feat, target, min_samples_leaf=min_samples_leaf
            )
            if ig > 0 and gr > 0:
                candidates.append((feat, ig, gr, thresh, True))
        else:
            ig, gr = categorical_stats(df, feat, target)
            if ig > 0 and gr > 0:
                candidates.append((feat, ig, gr, None, False))

    if not candidates:
        return TreeNode(is_leaf=True, prediction=default_pred)

    # Sesuai C4.5: saring kandidat dengan IG >= rata-rata IG, lalu pilih Gain Ratio tertinggi
    avg_ig = float(np.mean([c[1] for c in candidates]))
    qualified = [c for c in candidates if c[1] >= avg_ig]
    pool = qualified if qualified else candidates

    best_feature, _, _, best_thresh, best_is_numeric = max(pool, key=lambda c: c[2])

    if best_is_numeric and best_thresh is not None:
        left_df = df[df[best_feature] <= best_thresh]
        right_df = df[df[best_feature] > best_thresh]
        if len(left_df) < min_samples_leaf or len(right_df) < min_samples_leaf:
            return TreeNode(is_leaf=True, prediction=default_pred)

        left_node = build_c45_tree(
            left_df, features, target, depth + 1, max_depth, min_samples_split, min_samples_leaf
        )
        right_node = build_c45_tree(
            right_df, features, target, depth + 1, max_depth, min_samples_split, min_samples_leaf
        )
        return TreeNode(
            is_leaf=False,
            prediction=default_pred,
            feature=best_feature,
            threshold=best_thresh,
            left=left_node,
            right=right_node,
        )

    children: dict[str, TreeNode] = {}
    remaining_features = [f for f in features if f != best_feature]
    for val, sub_df in df.groupby(best_feature, observed=False):
        if len(sub_df) < min_samples_leaf:
            children[str(val)] = TreeNode(is_leaf=True, prediction=default_pred)
        else:
            children[str(val)] = build_c45_tree(
                sub_df, remaining_features, target, depth + 1, max_depth, min_samples_split, min_samples_leaf
            )

    if not children:
        return TreeNode(is_leaf=True, prediction=default_pred)

    return TreeNode(
        is_leaf=False,
        prediction=default_pred,
        feature=best_feature,
        children=children,
    )


def predict_row(node: TreeNode, row: pd.Series) -> str:
    current = node
    while not current.is_leaf:
        assert current.feature is not None
        if current.threshold is not None:
            val = float(row[current.feature])
            if val <= current.threshold and current.left is not None:
                current = current.left
            elif current.right is not None:
                current = current.right
            else:
                return current.prediction
        else:
            val_str = str(row[current.feature])
            if current.children and val_str in current.children:
                current = current.children[val_str]
            else:
                return current.prediction
    return current.prediction


def print_tree(node: TreeNode, indent: str = "") -> None:
    if node.is_leaf:
        print(f"{indent}-> Prediksi Churn: {node.prediction}")
        return

    if node.threshold is not None:
        print(f"{indent}[{node.feature} <= {node.threshold:.2f}]")
        if node.left:
            print_tree(node.left, indent + "  Ya: ")
        if node.right:
            print_tree(node.right, indent + "  Tidak: ")
    else:
        print(f"{indent}[{node.feature}]")
        if node.children:
            for k, child in node.children.items():
                print(f"{indent}  = {k}:")
                print_tree(child, indent + "    ")


def main() -> None:
    base_dir = Path(__file__).resolve().parent.parent
    proc_dir = base_dir / "data" / "processed"

    train_df = pd.read_csv(proc_dir / "train.csv")
    test_df = pd.read_csv(proc_dir / "test.csv")

    target = "Churn"
    features = [c for c in train_df.columns if c != target]

    t0 = time.perf_counter()
    tree = build_c45_tree(train_df, features, target, max_depth=4)
    train_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    preds = [predict_row(tree, row) for _, row in test_df.iterrows()]
    test_time = time.perf_counter() - t1

    print("=== Struktur Pohon Keputusan C4.5 (max_depth=4) ===")
    print_tree(tree)
    print(f"\nWaktu training C4.5 : {train_time:.4f} detik")
    print(f"Waktu testing C4.5  : {test_time:.4f} detik")

    out_pred = pd.DataFrame({
        "Actual": test_df[target].values,
        "C45_Pred": preds,
    })
    out_path = proc_dir / "c45_predictions.csv"
    out_pred.to_csv(out_path, index=False)
    print(f"Prediksi C4.5 disimpan ke: {out_path}")


if __name__ == "__main__":
    main()