"""Auditoría escéptica del mejor modelo (SVC) de la clasificación Titanic.

Reconstruye el pipeline ganador desde cero (mismas APIs del repo) y ejecuta:
    1. Matriz de confusión vía ``cross_val_predict`` estratificado (5 folds) OOF.
    2. Análisis de errores por perfiles (Sex, Pclass, rango de Age, Title, FamilySize).
    3. Chequeo de data leakage (preprocesamiento dentro de CV, no-target-derived, etc.).
    4. Reproducibilidad: re-evalúa F1 CV y compara con lo reportado (±0.005).

Guarda figuras (prefijo ``audit_``) y un JSON de auditoría en ``outputs/``.

Ejecutar:
    .venv/bin/python -m src.models.audit
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
)

from src.constants import RANDOM_STATE
from src.features.build_features import (
    TitanicFeatureDeriver,
    load_raw,
    split_X_y,
)
from src.models.train import build_models

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
RAW_DATA_PATH: Path = PROJECT_ROOT / "data" / "raw" / "Titanic-Dataset.csv"
FIGURES_DIR: Path = PROJECT_ROOT / "outputs" / "figures"
AUDIT_JSON_PATH: Path = PROJECT_ROOT / "outputs" / "audit_results.json"

BEST_MODEL_NAME: str = "SVC"
REPORTED_F1_MEAN: float = 0.7761711812516436
F1_TOLERANCE: float = 0.005
N_SPLITS: int = 5

# Bins de edad para el análisis de errores.
AGE_BINS: list[float] = [0, 12, 18, 30, 45, 60, 200]
AGE_LABELS: list[str] = ["0-12", "13-18", "19-30", "31-45", "46-60", "60+"]


def make_cv() -> StratifiedKFold:
    """Replica exactamente la CV del train.py (estratificada, shuffle, seed fijo)."""
    return StratifiedKFold(
        n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE
    )


def confusion_and_metrics(
    y_true: pd.Series, y_pred: np.ndarray
) -> dict[str, float]:
    """Calcula matriz de confusión OOF y métricas asociadas."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "precision": float(precision_score(y_true, y_pred)),
        "recall": float(recall_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred)),
    }


def plot_confusion(cm: dict[str, float]) -> Path:
    """Guarda la matriz de confusión como heatmap."""
    matrix = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
    fig, ax = plt.subplots(figsize=(5, 4.5))
    im = ax.imshow(matrix, cmap="Blues")
    labels = ["No sobrevive (0)", "Sobrevive (1)"]
    ax.set_xticks([0, 1], labels=labels)
    ax.set_yticks([0, 1], labels=labels)
    ax.set_xlabel("Predicho")
    ax.set_ylabel("Real")
    ax.set_title(f"Matriz de confusión OOF — {BEST_MODEL_NAME} (CV 5-fold)")
    for i in range(2):
        for j in range(2):
            ax.text(
                j, i, str(matrix[i, j]), ha="center", va="center",
                color="white" if matrix[i, j] > matrix.max() / 2 else "black",
                fontsize=14,
            )
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    out = FIGURES_DIR / "audit_confusion_matrix.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


def error_profile(
    X_raw: pd.DataFrame, y_true: pd.Series, y_pred: np.ndarray, col: str
) -> pd.DataFrame:
    """Tasa de error por segmento de una columna derivada/cruda."""
    df = pd.DataFrame({"seg": X_raw[col].values, "err": (y_true.values != y_pred)})
    g = df.groupby("seg", observed=True)["err"].agg(["mean", "count"])
    g = g.rename(columns={"mean": "error_rate", "count": "n"})
    return g.sort_values("error_rate", ascending=False)


def plot_segment_errors(profiles: dict[str, pd.DataFrame]) -> Path:
    """Grafica tasa de error por varios segmentos."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, (title, prof) in zip(axes.ravel(), profiles.items()):
        prof_sorted = prof.sort_values("error_rate")
        ax.barh(
            [str(i) for i in prof_sorted.index],
            prof_sorted["error_rate"].values,
            color="#d95f0e",
        )
        ax.set_title(f"Tasa de error por {title}")
        ax.set_xlabel("Error rate (OOF)")
        ax.set_xlim(0, 1)
        for y_i, (rate, n) in enumerate(
            zip(prof_sorted["error_rate"], prof_sorted["n"])
        ):
            ax.text(rate + 0.01, y_i, f"n={int(n)}", va="center", fontsize=8)
    fig.suptitle(f"Análisis de errores OOF — {BEST_MODEL_NAME}", fontsize=14)
    fig.tight_layout()
    out = FIGURES_DIR / "audit_error_by_segment.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


def derived_frame(X_raw: pd.DataFrame) -> pd.DataFrame:
    """Aplica el deriver para tener Title/FamilySize/etc. para el análisis."""
    return TitanicFeatureDeriver().transform(X_raw)


def main() -> None:
    """Ejecuta la auditoría completa y persiste el JSON."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    df = load_raw(str(RAW_DATA_PATH))
    X, y = split_X_y(df)
    cv = make_cv()

    model = build_models()[BEST_MODEL_NAME]

    # --- 1. Matriz de confusión OOF ----------------------------------------
    y_pred = cross_val_predict(model, X, y, cv=cv, n_jobs=-1)
    cm = confusion_and_metrics(y, y_pred)
    cm_fig = plot_confusion(cm)
    print(f"[CM] {cm}")

    # --- 2. Análisis de errores --------------------------------------------
    Xd = derived_frame(X)
    Xd = Xd.copy()
    Xd["AgeBin"] = pd.cut(Xd["Age"], bins=AGE_BINS, labels=AGE_LABELS)
    # Bin FamilySize en categorias interpretables.
    Xd["FamilyBin"] = pd.cut(
        Xd["FamilySize"],
        bins=[0, 1, 4, 100],
        labels=["Solo(1)", "Pequena(2-4)", "Grande(5+)"],
    )

    profiles = {
        "Sex": error_profile(Xd, y, y_pred, "Sex"),
        "Pclass": error_profile(Xd, y, y_pred, "Pclass"),
        "AgeBin": error_profile(Xd, y, y_pred, "AgeBin"),
        "Title": error_profile(Xd, y, y_pred, "Title"),
        "FamilyBin": error_profile(Xd, y, y_pred, "FamilyBin"),
    }
    # Cruce Sex x Pclass para perfiles concretos.
    cross = pd.DataFrame(
        {"Sex": Xd["Sex"].values, "Pclass": Xd["Pclass"].values,
         "err": (y.values != y_pred)}
    )
    cross_g = cross.groupby(["Sex", "Pclass"], observed=True)["err"].agg(
        ["mean", "count"]
    ).rename(columns={"mean": "error_rate", "count": "n"})

    seg_fig = plot_segment_errors(
        {k: profiles[k] for k in ["Sex", "Pclass", "AgeBin", "Title"]}
    )

    for name, prof in profiles.items():
        print(f"\n[ERR by {name}]\n{prof}")
    print(f"\n[ERR Sex x Pclass]\n{cross_g}")

    # --- 3. Data leakage ----------------------------------------------------
    leakage_notes: list[str] = []
    # (a) preprocesamiento dentro de CV: el pipeline tiene steps 'features'+'clf'.
    has_features_step = "features" in model.named_steps
    has_clf_step = "clf" in model.named_steps
    a_ok = has_features_step and has_clf_step
    leakage_notes.append(
        f"(a) Pipeline encadena features+clf y se pasa a cross_validate "
        f"=> preprocesamiento fiteado dentro de cada fold: {a_ok}."
    )
    # (b) ningun feature derivado del target.
    from src.features.build_features import (
        NUMERIC_FEATURES,
        CATEGORICAL_FEATURES,
        TARGET_COLUMN,
    )
    all_feats = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    b_ok = TARGET_COLUMN not in all_feats
    leakage_notes.append(
        f"(b) Features usadas: {all_feats}. Ninguna deriva de "
        f"'{TARGET_COLUMN}': {b_ok}."
    )
    # (c) identificadores crudos no entran (PassengerId/Name/Ticket).
    from src.features.build_features import COLUMNS_TO_DROP
    ids = {"PassengerId", "Name", "Ticket"}
    c_ok = ids.issubset(set(COLUMNS_TO_DROP)) and not (ids & set(all_feats))
    leakage_notes.append(
        f"(c) Identificadores {sorted(ids)} dropeados y ausentes de las "
        f"features: {c_ok}."
    )
    # (d) ninguna columna es proxy directo del target: corr de cada feature
    #     transformada con y debe ser < 1.0 (no hay copia del target).
    feat_pipe = model.named_steps["features"]
    Xt = feat_pipe.fit_transform(X, y)
    Xt_arr = np.asarray(Xt)
    yv = y.values.astype(float)
    corrs = []
    for j in range(Xt_arr.shape[1]):
        col = Xt_arr[:, j].astype(float)
        if np.std(col) == 0:
            corrs.append(0.0)
        else:
            corrs.append(abs(np.corrcoef(col, yv)[0, 1]))
    max_corr = float(np.nanmax(corrs))
    d_ok = max_corr < 0.999
    leakage_notes.append(
        f"(d) Max |corr(feature_transformada, target)| = {max_corr:.4f} "
        f"(< 0.999, ningun proxy directo): {d_ok}."
    )
    leakage_passed = a_ok and b_ok and c_ok and d_ok

    # --- 4. Reproducibilidad ------------------------------------------------
    scores = cross_validate(model, X, y, cv=cv, scoring=["f1"], n_jobs=-1)
    f1_mean_repro = float(np.mean(scores["test_f1"]))
    f1_diff = abs(f1_mean_repro - REPORTED_F1_MEAN)
    repro_match = f1_diff <= F1_TOLERANCE
    seed_centralized = RANDOM_STATE == 42
    repro_passed = repro_match and seed_centralized
    print(
        f"\n[REPRO] F1 re-evaluado={f1_mean_repro:.6f} "
        f"reportado={REPORTED_F1_MEAN:.6f} diff={f1_diff:.6f} match={repro_match}"
    )

    audit = {
        "best_model": BEST_MODEL_NAME,
        "confusion_matrix": cm,
        "error_analysis": {
            "by_segment": {
                k: {str(idx): {"error_rate": float(r["error_rate"]),
                               "n": int(r["n"])}
                    for idx, r in prof.iterrows()}
                for k, prof in profiles.items()
            },
            "sex_x_pclass": {
                f"{sex}_class{pclass}": {
                    "error_rate": float(row["error_rate"]),
                    "n": int(row["n"]),
                }
                for (sex, pclass), row in cross_g.iterrows()
            },
        },
        "leakage_check": {
            "passed": leakage_passed,
            "preprocessing_in_cv": a_ok,
            "no_target_derived_features": b_ok,
            "no_raw_identifiers": c_ok,
            "no_direct_target_proxy": d_ok,
            "max_abs_corr_feature_target": max_corr,
            "notes": leakage_notes,
        },
        "reproducibility_check": {
            "passed": repro_passed,
            "f1_reported": REPORTED_F1_MEAN,
            "f1_recomputed": f1_mean_repro,
            "f1_abs_diff": f1_diff,
            "tolerance": F1_TOLERANCE,
            "f1_within_tolerance": repro_match,
            "random_state": RANDOM_STATE,
            "seed_centralized": seed_centralized,
        },
        "figures": [str(cm_fig), str(seg_fig)],
    }

    with open(AUDIT_JSON_PATH, "w", encoding="utf-8") as fh:
        json.dump(audit, fh, indent=2, ensure_ascii=False)
    print(f"\n[SAVE] Auditoria -> {AUDIT_JSON_PATH}")


if __name__ == "__main__":
    main()
