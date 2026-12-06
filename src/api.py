import html
import importlib.util
import subprocess
from pathlib import Path
from typing import Any, Callable, Literal

import pandas as pd
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel


BASE_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "processed"
TRAIN_CSV = DATA_DIR / "train.csv"
TEST_CSV = DATA_DIR / "test.csv"

FEATURES_10 = [
    "Contract",
    "InternetService",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "TechSupport",
    "OnlineSecurity",
    "PaymentMethod",
    "PaperlessBilling",
    "SeniorCitizen",
]

NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]


def _load_modules_from_src() -> tuple[Any, Callable[..., Any] | None]:
    c45_mod: Any = None
    knn_fn: Callable[..., Any] | None = None

    for py_file in sorted(SRC_DIR.glob("*.py")):
        if py_file.name == Path(__file__).name:
            continue
        mod_name = f"_dyn_{py_file.stem}"
        spec = importlib.util.spec_from_file_location(mod_name, py_file)
        if spec and spec.loader:
            mod = importlib.util.module_from_spec(spec)
            try:
                spec.loader.exec_module(mod)
            except Exception:
                continue

            if c45_mod is None and hasattr(mod, "build_c45_tree") and hasattr(mod, "predict_c45_with_path"):
                c45_mod = mod

            if knn_fn is None:
                for fn_name in ("predict_knn_k5", "predict_knn", "knn_predict"):
                    candidate = getattr(mod, fn_name, None)
                    if callable(candidate):
                        knn_fn = candidate
                        break

    return c45_mod, knn_fn


_C45_MOD, _KNN_FN = _load_modules_from_src()

app = FastAPI(title="Telco Churn C4.5 & KNN API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class CustomerInput(BaseModel):
    gender: str = "Female"
    SeniorCitizen: int = 0
    Partner: str = "Yes"
    Dependents: str = "No"
    tenure: float = 12
    PhoneService: str = "Yes"
    MultipleLines: str = "No"
    InternetService: str = "Fiber optic"
    OnlineSecurity: str = "No internet service"
    OnlineBackup: str = "No"
    DeviceProtection: str = "No"
    TechSupport: str = "No"
    StreamingTV: str = "No"
    StreamingMovies: str = "No"
    Contract: str = "One year"
    PaperlessBilling: str = "Yes"
    PaymentMethod: str = "Electronic check"
    MonthlyCharges: float = 79.85
    TotalCharges: float = 958.18


class PredictionOutput(BaseModel):
    prediction: Literal["Yes", "No"]
    risk_label: str
    path: list[str]
    knn_prediction: Literal["Yes", "No"] | None = None
    knn_risk_label: str | None = None
    knn_votes: str | None = None


_CACHE: dict[str, Any] = {}


def _clean_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in NUMERIC_COLS:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0)
    for col in out.columns:
        if col not in NUMERIC_COLS:
            out[col] = out[col].astype(str).str.strip()
    return out


def _fallback_build_tree(
    x_df: pd.DataFrame,
    y_ser: pd.Series,
    max_depth: int = 3,
    used_cols: set[str] | None = None,
) -> dict[str, Any]:
    used = set(used_cols or set())
    counts = y_ser.value_counts()
    majority = str(counts.index[0]) if len(counts) > 0 else "No"
    if max_depth <= 0 or len(x_df) < 15 or y_ser.nunique() <= 1:
        return {"is_leaf": True, "prediction": majority}

    candidates = [
        c for c in ["Contract", "InternetService", "TechSupport", "OnlineSecurity", "PaperlessBilling"]
        if c in x_df.columns and c not in used and x_df[c].nunique() > 1
    ]
    if not candidates:
        return {"is_leaf": True, "prediction": majority}

    best_col = candidates[0]
    next_used = used | {best_col}
    children: dict[str, Any] = {}
    for val, idx in x_df.groupby(best_col).groups.items():
        if len(idx) >= 10:
            children[str(val)] = _fallback_build_tree(
                x_df.loc[idx],
                y_ser.loc[idx],
                max_depth=max_depth - 1,
                used_cols=next_used,
            )
    if not children:
        return {"is_leaf": True, "prediction": majority}

    return {
        "is_leaf": False,
        "feature": best_col,
        "threshold": None,
        "left": None,
        "right": None,
        "children": children,
        "prediction": majority,
    }


def _fallback_predict_path(tree: Any, row: dict[str, Any]) -> tuple[str, list[str]]:
    path: list[str] = []
    node = tree
    while node is not None:
        is_leaf = bool(_get_attr(node, "is_leaf", False))
        pred = _get_attr(node, "prediction")
        feat = _get_attr(node, "feature")
        thresh = _get_attr(node, "threshold")
        left = _get_attr(node, "left")
        right = _get_attr(node, "right")
        children = _get_attr(node, "children")

        has_branches = (thresh is not None and (left is not None or right is not None)) or (
            isinstance(children, dict) and len(children) > 0
        )

        if is_leaf or not has_branches:
            final_pred = str(pred or "No")
            path.append(f"Keputusan akhir: {final_pred}")
            return final_pred, path

        if thresh is not None and feat is not None:
            val = float(row.get(str(feat), 0.0))
            if val <= float(thresh):
                path.append(f"{feat} ({val:.1f}) <= {float(thresh):.2f} -> Ya")
                node = left
            else:
                path.append(f"{feat} ({val:.1f}) > {float(thresh):.2f} -> Tidak")
                node = right
        elif isinstance(children, dict) and feat is not None:
            val_str = str(row.get(str(feat), ""))
            path.append(f"{feat} = {val_str}")
            node = children.get(val_str) or next(iter(children.values()), None)
        else:
            final_pred = str(pred or "No")
            path.append(f"Keputusan akhir: {final_pred}")
            return final_pred, path

    return "No", ["Keputusan akhir: No"]


def _ensure_data_and_model() -> tuple[Any, pd.DataFrame, pd.DataFrame]:
    if "tree" in _CACHE and "train_df" in _CACHE and "test_df" in _CACHE:
        return _CACHE["tree"], _CACHE["train_df"], _CACHE["test_df"]

    train_path = TRAIN_CSV if TRAIN_CSV.exists() else BASE_DIR / "train.csv"
    test_path = TEST_CSV if TEST_CSV.exists() else BASE_DIR / "test.csv"

    train_df = _clean_df(pd.read_csv(train_path))
    test_df = _clean_df(pd.read_csv(test_path)) if test_path.exists() else train_df.copy()

    if _C45_MOD is not None:
        tree = _C45_MOD.build_c45_tree(
            train_df[FEATURES_10],
            train_df["Churn"],
            max_depth=3,
        )
    else:
        tree = _fallback_build_tree(train_df[FEATURES_10], train_df["Churn"], max_depth=3)

    _CACHE["tree"] = tree
    _CACHE["train_df"] = train_df
    _CACHE["test_df"] = test_df
    return tree, train_df, test_df


def _fallback_knn(train_df: pd.DataFrame, row: dict[str, Any]) -> tuple[Literal["Yes", "No"], str]:
    t_max = max(float(train_df["tenure"].max() or 1.0), 1.0)
    m_max = max(float(train_df["MonthlyCharges"].max() or 1.0), 1.0)
    c_max = max(float(train_df["TotalCharges"].max() or 1.0), 1.0)

    q_t = float(row["tenure"]) / t_max
    q_m = float(row["MonthlyCharges"]) / m_max
    q_c = float(row["TotalCharges"]) / c_max

    cat_cols = [c for c in FEATURES_10 if c not in ["tenure", "MonthlyCharges", "TotalCharges"]]

    scored: list[tuple[float, str]] = []
    for _, r in train_df.iterrows():
        d_num = (
            (float(r["tenure"]) / t_max - q_t) ** 2
            + (float(r["MonthlyCharges"]) / m_max - q_m) ** 2
            + (float(r["TotalCharges"]) / c_max - q_c) ** 2
        )
        d_cat = sum(0.0 if str(r[c]) == str(row[c]) else 1.0 for c in cat_cols if c in r)
        dist = (d_num + d_cat) ** 0.5
        scored.append((dist, str(r["Churn"])))

    scored.sort(key=lambda item: item[0])
    top5 = scored[:5]
    yes_count = sum(1 for _, lbl in top5 if lbl == "Yes")
    no_count = len(top5) - yes_count
    pred: Literal["Yes", "No"] = "Yes" if yes_count > no_count else "No"
    return pred, f"{yes_count} Yes / {no_count} No (K=5)"


def _get_attr(node: Any, name: str, default: Any = None) -> Any:
    if isinstance(node, dict):
        return node.get(name, default)
    return getattr(node, name, default)


def tree_to_dot(root: Any, sample: dict[str, Any] | None = None) -> str:
    lines: list[str] = [
        "digraph C45Tree {",
        "  rankdir=TB;",
        "  nodesep=0.35;",
        "  ranksep=0.55;",
        '  node [fontname="Arial", fontsize=11, shape=box, style="rounded,filled", fillcolor="#F8FAFC", color="#0F294A", penwidth=1.5, margin="0.16,0.1"];',
        '  edge [fontname="Arial", fontsize=10, color="#64748B"];',
    ]
    counter = 0

    def visit(node: Any, on_active_path: bool) -> str:
        nonlocal counter
        node_id = f"n{counter}"
        counter += 1

        threshold = _get_attr(node, "threshold")
        left = _get_attr(node, "left")
        right = _get_attr(node, "right")
        children = _get_attr(node, "children")
        has_branches = (threshold is not None and (left is not None or right is not None)) or (
            isinstance(children, dict) and len(children) > 0
        )

        is_leaf = bool(_get_attr(node, "is_leaf", False)) or not has_branches
        if is_leaf:
            pred = str(_get_attr(node, "prediction", "No"))
            is_yes = pred == "Yes"
            fill = "#FFE4E6" if is_yes else "#DCFCE7"
            border = "#E11D48" if is_yes else "#15803D"
            penwidth = 3 if on_active_path else 1.8
            badge = " [INPUT]" if on_active_path else ""
            lines.append(
                f'  {node_id} [label="Prediksi: {html.escape(pred)}{html.escape(badge)}", fillcolor="{fill}", color="{border}", penwidth={penwidth}];'
            )
            return node_id

        feat = str(_get_attr(node, "feature", "Node"))
        if threshold is not None:
            label_text = f"{feat} <= {float(threshold):.2f}?"
        else:
            label_text = f"{feat}"

        node_fill = "#DBEAFE" if on_active_path else "#F8FAFC"
        node_border = "#1D4ED8" if on_active_path else "#0F294A"
        node_pen = 2.6 if on_active_path else 1.5
        lines.append(
            f'  {node_id} [label="{html.escape(label_text)}", fillcolor="{node_fill}", color="{node_border}", penwidth={node_pen}];'
        )

        if threshold is not None:
            val = float(sample.get(feat, 0.0)) if sample is not None else None
            go_left = val is not None and val <= float(threshold)
            go_right = val is not None and val > float(threshold)

            if left is not None:
                left_active = on_active_path and go_left
                left_id = visit(left, left_active)
                edge_style = 'color="#1D4ED8", penwidth=2.5, fontcolor="#1E3A8A"' if left_active else 'color="#94A3B8"'
                lines.append(f'  {node_id} -> {left_id} [label="Ya (<=)", {edge_style}];')

            if right is not None:
                right_active = on_active_path and go_right
                right_id = visit(right, right_active)
                edge_style = 'color="#1D4ED8", penwidth=2.5, fontcolor="#1E3A8A"' if right_active else 'color="#94A3B8"'
                lines.append(f'  {node_id} -> {right_id} [label="Tidak (>)", {edge_style}];')

        elif isinstance(children, dict):
            sample_val = str(sample.get(feat, "")) if sample is not None else None
            for val_str, child_node in children.items():
                if child_node is not None:
                    child_active = on_active_path and (sample_val == str(val_str))
                    child_id = visit(child_node, child_active)
                    esc_val = html.escape(str(val_str))
                    edge_style = 'color="#1D4ED8", penwidth=2.5, fontcolor="#1E3A8A"' if child_active else 'color="#94A3B8"'
                    lines.append(f'  {node_id} -> {child_id} [label="{esc_val}", {edge_style}];')

        return node_id

    visit(root, sample is not None)
    lines.append("}")
    return "\n".join(lines)


def _resolve_dot_executable() -> str:
    candidates = [
        r"C:\Program Files\Graphviz\bin\dot.exe",
        r"C:\Program Files (x86)\Graphviz\bin\dot.exe",
        "dot",
    ]
    for candidate in candidates:
        if candidate == "dot" or Path(candidate).exists():
            return candidate
    return "dot"


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/comparison")
def get_comparison() -> dict[str, Any]:
    return {
        "models": [
            {
                "name": "C4.5 (Python)",
                "accuracy": 74.95,
                "precision_yes": 52.48,
                "recall_yes": 59.36,
                "f1_yes": 55.71,
                "kappa": 0.3833,
                "test_time_sec": 0.10,
            },
            {
                "name": "KNN K=5 / IBk (WEKA)",
                "accuracy": 75.02,
                "precision_yes": 52.80,
                "recall_yes": 55.10,
                "f1_yes": 53.90,
                "kappa": 0.3680,
                "test_time_sec": 1.60,
            },
        ]
    }


@app.post("/predict", response_model=PredictionOutput)
def predict(payload: CustomerInput) -> PredictionOutput:
    tree, train_df, _ = _ensure_data_and_model()
    row = payload.model_dump()

    if _C45_MOD is not None:
        c45_pred, path = _C45_MOD.predict_c45_with_path(tree, row)
    else:
        c45_pred, path = _fallback_predict_path(tree, row)

    pred_norm: Literal["Yes", "No"] = "Yes" if str(c45_pred) == "Yes" else "No"
    risk_label = "Berisiko Churn" if pred_norm == "Yes" else "Pelanggan Bertahan"

    if callable(_KNN_FN):
        knn_res = _KNN_FN(train_df, row)
        if isinstance(knn_res, tuple):
            knn_pred_raw = str(knn_res[0])
            knn_votes = str(knn_res[1]) if len(knn_res) > 1 else "K=5"
        else:
            knn_pred_raw = str(knn_res)
            knn_votes = "K=5"
        knn_pred: Literal["Yes", "No"] = "Yes" if knn_pred_raw == "Yes" else "No"
    else:
        knn_pred, knn_votes = _fallback_knn(train_df, row)

    knn_risk_label = "Berisiko Churn" if knn_pred == "Yes" else "Pelanggan Bertahan"

    return PredictionOutput(
        prediction=pred_norm,
        risk_label=risk_label,
        path=list(path),
        knn_prediction=knn_pred,
        knn_risk_label=knn_risk_label,
        knn_votes=knn_votes,
    )


@app.get("/tree-svg")
def get_tree_svg(
    Contract: str | None = Query(default=None),
    InternetService: str | None = Query(default=None),
    tenure: float | None = Query(default=None),
    MonthlyCharges: float | None = Query(default=None),
    TotalCharges: float | None = Query(default=None),
    TechSupport: str | None = Query(default=None),
    OnlineSecurity: str | None = Query(default=None),
    PaymentMethod: str | None = Query(default=None),
    PaperlessBilling: str | None = Query(default=None),
    SeniorCitizen: int | None = Query(default=None),
) -> Response:
    tree, _, _ = _ensure_data_and_model()
    has_sample = any(
        x is not None
        for x in [
            Contract,
            InternetService,
            tenure,
            MonthlyCharges,
            TotalCharges,
            TechSupport,
            OnlineSecurity,
            PaymentMethod,
            PaperlessBilling,
            SeniorCitizen,
        ]
    )
    sample_dict: dict[str, Any] | None = (
        {
            "Contract": Contract or "One year",
            "InternetService": InternetService or "Fiber optic",
            "tenure": tenure if tenure is not None else 12.0,
            "MonthlyCharges": MonthlyCharges if MonthlyCharges is not None else 79.85,
            "TotalCharges": TotalCharges if TotalCharges is not None else 958.18,
            "TechSupport": TechSupport or "No",
            "OnlineSecurity": OnlineSecurity or "No internet service",
            "PaymentMethod": PaymentMethod or "Electronic check",
            "PaperlessBilling": PaperlessBilling or "Yes",
            "SeniorCitizen": SeniorCitizen if SeniorCitizen is not None else 0,
        }
        if has_sample
        else None
    )

    dot_source = tree_to_dot(tree, sample=sample_dict)
    dot_bin = _resolve_dot_executable()

    try:
        proc = subprocess.run(
            [dot_bin, "-Tsvg"],
            input=dot_source.encode("utf-8"),
            capture_output=True,
            check=True,
        )
        return Response(content=proc.stdout, media_type="image/svg+xml")
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        err_detail = html.escape(str(exc))
        return Response(
            content=(
                '<svg xmlns="http://www.w3.org/2000/svg" width="760" height="75">'
                f'<text x="16" y="36" font-family="Arial" font-size="13" fill="#991B1B">Gagal render SVG Graphviz: {err_detail}</text>'
                "</svg>"
            ),
            media_type="image/svg+xml",
            status_code=503,
        )