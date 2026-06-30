"""Entrenamiento y comparación de modelos para la clasificación Titanic.

Evalúa varios clasificadores sobre el dataset Titanic con validación cruzada
estratificada (ADR 004: todo el preprocesamiento con estado se fitea DENTRO de
cada fold, encadenando el clasificador detrás de ``make_feature_pipeline``). Para
cada modelo se reporta media y desviación estándar de F1, ROC-AUC y accuracy.

El mejor modelo (por F1, desempate por ROC-AUC) se re-fitea sobre todo el train y
se persiste con joblib. Se genera además la importancia de features del mejor
modelo (nativa o por permutación), una figura comparativa de modelos y un JSON con
todos los resultados.

Salidas:
    - ``outputs/models/best_model_<nombre>.joblib``: mejor pipeline completo fiteado.
    - ``outputs/figures/model_comparison.png``: comparativa F1/ROC-AUC por modelo.
    - ``outputs/figures/model_<nombre>_importance.png``: importancia de features.
    - ``outputs/model_results.json``: métricas, mejor modelo, importancias, params.

Ejecutar con el intérprete del repo:
    .venv/bin/python -m src.models.train
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # DECISIÓN: backend sin GUI para correr en batch/headless.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from xgboost import XGBClassifier

from src.constants import RANDOM_STATE
from src.features.build_features import (
    get_feature_names,
    load_raw,
    make_feature_pipeline,
    split_X_y,
)

# --- Rutas (absolutas, derivadas de la raíz del repo) -----------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
RAW_DATA_PATH: Path = PROJECT_ROOT / "data" / "raw" / "Titanic-Dataset.csv"
MODELS_DIR: Path = PROJECT_ROOT / "outputs" / "models"
FIGURES_DIR: Path = PROJECT_ROOT / "outputs" / "figures"
RESULTS_JSON_PATH: Path = PROJECT_ROOT / "outputs" / "model_results.json"

# --- Hiperparámetros de evaluación ------------------------------------------
N_SPLITS: int = 5
SCORING: list[str] = ["f1", "roc_auc", "accuracy"]
# DECISIÓN: holdout estratificado solo para permutation_importance del mejor
#   modelo; el ranking de modelos se decide con CV, no con este split.
HOLDOUT_TEST_SIZE: float = 0.25
N_PERMUTATION_REPEATS: int = 20
TOP_K_FEATURES: int = 15  # nº de features a mostrar en la figura de importancia


def build_models() -> dict[str, Pipeline]:
    """Construye un pipeline completo (features + clasificador) por modelo.

    Cada pipeline encadena ``make_feature_pipeline`` (pasos ``derive`` y
    ``preprocess``) bajo el step ``features`` con el clasificador bajo ``clf``, de
    modo que el preprocesamiento con estado se fitea dentro de la CV (sin leakage).

    Returns:
        dict[str, Pipeline]: Mapa nombre_de_modelo -> pipeline completo sin fitear.
    """
    classifiers = {
        "LogisticRegression": LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE,
        ),
        "RandomForest": RandomForestClassifier(random_state=RANDOM_STATE),
        "XGBoost": XGBClassifier(
            eval_metric="logloss",
            random_state=RANDOM_STATE,
        ),
        "SVC": SVC(probability=True, random_state=RANDOM_STATE),
    }
    return {
        name: Pipeline(
            steps=[
                ("features", make_feature_pipeline()),
                ("clf", clf),
            ]
        )
        for name, clf in classifiers.items()
    }


def evaluate_models(
    models: dict[str, Pipeline],
    X: pd.DataFrame,
    y: pd.Series,
    cv: StratifiedKFold,
) -> dict[str, dict[str, float]]:
    """Evalúa cada modelo con CV estratificada y agrega media/std por métrica.

    Args:
        models (dict[str, Pipeline]): Pipelines completos a evaluar.
        X (pd.DataFrame): Features crudas (sin la columna target).
        y (pd.Series): Target binario ``Survived``.
        cv (StratifiedKFold): Estrategia de validación cruzada estratificada.

    Returns:
        dict[str, dict[str, float]]: Por modelo, un dict con ``<metric>_mean`` y
        ``<metric>_std`` para cada métrica de ``SCORING``.
    """
    results: dict[str, dict[str, float]] = {}
    for name, model in models.items():
        scores = cross_validate(
            model,
            X,
            y,
            cv=cv,
            scoring=SCORING,
            return_train_score=False,
            n_jobs=-1,
        )
        metrics: dict[str, float] = {}
        for metric in SCORING:
            test_scores = scores[f"test_{metric}"]
            metrics[f"{metric}_mean"] = float(np.mean(test_scores))
            metrics[f"{metric}_std"] = float(np.std(test_scores))
        results[name] = metrics
        print(
            f"[CV] {name:<20} "
            f"F1={metrics['f1_mean']:.4f}±{metrics['f1_std']:.4f}  "
            f"AUC={metrics['roc_auc_mean']:.4f}±{metrics['roc_auc_std']:.4f}  "
            f"ACC={metrics['accuracy_mean']:.4f}±{metrics['accuracy_std']:.4f}"
        )
    return results


def select_best_model(results: dict[str, dict[str, float]]) -> str:
    """Selecciona el mejor modelo por F1 medio, desempatando por ROC-AUC medio.

    Args:
        results (dict[str, dict[str, float]]): Métricas agregadas por modelo.

    Returns:
        str: Nombre del mejor modelo.
    """
    # DECISIÓN: criterio primario F1 (clases algo desbalanceadas), desempate AUC.
    return max(
        results,
        key=lambda name: (results[name]["f1_mean"], results[name]["roc_auc_mean"]),
    )


def compute_feature_importance(
    name: str,
    fitted_model: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
) -> tuple[list[dict[str, float]], str]:
    """Calcula importancia de features del mejor modelo y la mapea a nombres.

    Usa importancia nativa (``feature_importances_`` para modelos de árbol) cuando
    está disponible; en caso contrario recurre a ``permutation_importance`` sobre un
    holdout estratificado. Los nombres se recuperan vía ``get_feature_names`` sobre
    el sub-pipeline de features fiteado.

    Args:
        name (str): Nombre del mejor modelo (para decidir la estrategia).
        fitted_model (Pipeline): Pipeline completo YA fiteado sobre todo el train.
        X (pd.DataFrame): Features crudas completas.
        y (pd.Series): Target binario completo.

    Returns:
        tuple[list[dict[str, float]], str]: Lista de ``{"feature", "importance"}``
        ordenada desc. por importancia, y el método usado (``"native"`` o
        ``"permutation"``).
    """
    # get_feature_names necesita el sub-pipeline de features (tiene el step
    # 'preprocess'), NO el pipeline externo. API note 4 del módulo de features.
    feature_names = get_feature_names(fitted_model.named_steps["features"])
    clf = fitted_model.named_steps["clf"]

    native = getattr(clf, "feature_importances_", None)
    if native is not None:
        method = "native"
        importances = np.asarray(native, dtype=float)
    else:
        method = "permutation"
        # DECISIÓN: permutation_importance sobre holdout estratificado para no
        #   estimar importancia sobre los mismos datos de fit.
        X_train, X_holdout, y_train, y_holdout = train_test_split(
            X,
            y,
            test_size=HOLDOUT_TEST_SIZE,
            stratify=y,
            random_state=RANDOM_STATE,
        )
        perm_model = make_perm_clone(fitted_model)
        perm_model.fit(X_train, y_train)
        # permutation_importance se calcula sobre las features TRANSFORMADAS para
        # alinear cada importancia con un nombre post-OneHot.
        features_step = perm_model.named_steps["features"]
        X_holdout_t = features_step.transform(X_holdout)
        result = permutation_importance(
            perm_model.named_steps["clf"],
            X_holdout_t,
            y_holdout,
            scoring="f1",
            n_repeats=N_PERMUTATION_REPEATS,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        importances = result.importances_mean

    pairs = sorted(
        zip(feature_names, importances.tolist()),
        key=lambda kv: kv[1],
        reverse=True,
    )
    ranked = [{"feature": f, "importance": float(imp)} for f, imp in pairs]
    return ranked, method


def make_perm_clone(fitted_model: Pipeline) -> Pipeline:
    """Clona (sin fitear) el pipeline del mejor modelo para permutation importance.

    Args:
        fitted_model (Pipeline): Pipeline completo fiteado a clonar.

    Returns:
        Pipeline: Clon sin fitear con los mismos hiperparámetros.
    """
    from sklearn.base import clone

    return clone(fitted_model)


def plot_feature_importance(
    name: str,
    ranked: list[dict[str, float]],
    method: str,
) -> Path:
    """Guarda una figura de barras horizontales con las top-K importancias.

    Args:
        name (str): Nombre del mejor modelo (para título y nombre de archivo).
        ranked (list[dict[str, float]]): Importancias ordenadas desc.
        method (str): Método de importancia (``"native"`` / ``"permutation"``).

    Returns:
        Path: Ruta de la figura guardada.
    """
    top = ranked[:TOP_K_FEATURES][::-1]  # invertido para barh ascendente visual
    features = [item["feature"] for item in top]
    values = [item["importance"] for item in top]

    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh(features, values, color="#2c7fb8")
    ax.set_xlabel(f"Importancia ({method})")
    ax.set_title(f"Feature importance — {name}")
    fig.tight_layout()

    out_path = FIGURES_DIR / f"model_{name.lower()}_importance.png"
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


def plot_model_comparison(results: dict[str, dict[str, float]]) -> Path:
    """Guarda una figura comparando F1 y ROC-AUC (media±std) por modelo.

    Args:
        results (dict[str, dict[str, float]]): Métricas agregadas por modelo.

    Returns:
        Path: Ruta de la figura guardada.
    """
    names = list(results.keys())
    f1_means = [results[n]["f1_mean"] for n in names]
    f1_stds = [results[n]["f1_std"] for n in names]
    auc_means = [results[n]["roc_auc_mean"] for n in names]
    auc_stds = [results[n]["roc_auc_std"] for n in names]

    x = np.arange(len(names))
    width = 0.38

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(
        x - width / 2, f1_means, width, yerr=f1_stds, capsize=4,
        label="F1", color="#2c7fb8",
    )
    ax.bar(
        x + width / 2, auc_means, width, yerr=auc_stds, capsize=4,
        label="ROC-AUC", color="#7fcdbb",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15)
    ax.set_ylabel("Score (CV media ± std)")
    ax.set_ylim(0.0, 1.0)
    ax.set_title("Comparación de modelos — F1 y ROC-AUC (CV estratificada 5-fold)")
    ax.legend()
    fig.tight_layout()

    out_path = FIGURES_DIR / "model_comparison.png"
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


def main() -> None:
    """Orquesta el flujo completo de entrenamiento, evaluación y persistencia."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    df = load_raw(str(RAW_DATA_PATH))
    X, y = split_X_y(df)

    cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    models = build_models()
    results = evaluate_models(models, X, y, cv)

    best_name = select_best_model(results)
    print(f"\n[SELECT] Mejor modelo por F1 (desempate AUC): {best_name}")

    # Re-fitear el mejor pipeline sobre TODO el train.
    best_model = build_models()[best_name]
    best_model.fit(X, y)

    model_path = MODELS_DIR / f"best_model_{best_name.lower()}.joblib"
    joblib.dump(best_model, model_path)
    print(f"[SAVE] Mejor modelo -> {model_path}")

    ranked, importance_method = compute_feature_importance(
        best_name, best_model, X, y
    )
    importance_fig = plot_feature_importance(best_name, ranked, importance_method)
    comparison_fig = plot_model_comparison(results)
    print(f"[SAVE] Figura importancia  -> {importance_fig}")
    print(f"[SAVE] Figura comparativa  -> {comparison_fig}")

    # DECISIÓN: params del clasificador del mejor modelo (no del pipeline entero)
    #   para un JSON legible; se serializan a str los no-JSON-nativos.
    best_clf = best_model.named_steps["clf"]
    best_params = {k: _jsonable(v) for k, v in best_clf.get_params().items()}

    output = {
        "random_state": RANDOM_STATE,
        "cv": {"n_splits": N_SPLITS, "shuffle": True},
        "scoring": SCORING,
        "metrics_by_model": results,
        "best_model": {
            "name": best_name,
            "selection_criterion": "max f1_mean, tie-break roc_auc_mean",
            "metrics": results[best_name],
            "artifact_path": str(model_path),
            "params": best_params,
        },
        "feature_importance": {
            "method": importance_method,
            "ranked": ranked,
        },
        "figures": [str(comparison_fig), str(importance_fig)],
    }

    with open(RESULTS_JSON_PATH, "w", encoding="utf-8") as fh:
        json.dump(output, fh, indent=2, ensure_ascii=False)
    print(f"[SAVE] Resultados JSON     -> {RESULTS_JSON_PATH}")


def _jsonable(value: object) -> object:
    """Convierte un valor a una forma serializable en JSON.

    Args:
        value (object): Valor arbitrario (p. ej. un hiperparámetro de sklearn).

    Returns:
        object: El mismo valor si es JSON-nativo; su ``repr`` en caso contrario.
    """
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


if __name__ == "__main__":
    main()
