"""EDA del dataset Titanic para evaluar viabilidad de predecir Survived.

Carga los datos crudos, evalua calidad (nulos, duplicados, cardinalidad,
outliers), balance de la clase objetivo, relacion de cada variable con
Survived e insights sobre Name/Cabin/SibSp/Parch para feature engineering.
Genera figuras PNG (prefijo eda_) y un JSON estructurado de hallazgos.

Ejecutar con el interprete del repo:
    .venv/bin/python -m src.eda

Nota: este script es solo lectura/analisis. NO ajusta ningun transformador
con estado (imputacion/escalado/encoding); esos pasos viven en el Pipeline
de CV segun ADR 004 para evitar data leakage.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # DECISIÓN: backend no interactivo para guardar PNG en batch.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.constants import RANDOM_STATE

# --- Rutas (constantes nombradas, sin magic strings dispersos) ---------------
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
RAW_DATA_PATH: Path = PROJECT_ROOT / "data" / "raw" / "Titanic-Dataset.csv"
FIGURES_DIR: Path = PROJECT_ROOT / "outputs" / "figures"
RESULTS_JSON_PATH: Path = PROJECT_ROOT / "outputs" / "eda_results.json"

# --- Parametros de analisis (sin magic numbers) ------------------------------
TARGET_COL: str = "Survived"
FIGURE_DPI: int = 110
FIGURE_BBOX: str = "tight"
IQR_MULTIPLIER: float = 1.5          # regla de Tukey para outliers
HIGH_CARDINALITY_RATIO: float = 0.5  # umbral cardinalidad/n_filas para "ID-like"
TITLE_RARE_THRESHOLD: int = 10       # titulos con menos apariciones -> agrupar

# Patron regex para extraer el titulo del nombre: "Apellido, Titulo. Nombre"
TITLE_REGEX: str = r",\s*([^.]+)\."


def load_data(path: Path) -> pd.DataFrame:
    """Carga el CSV crudo del Titanic.

    Args:
        path: Ruta absoluta al archivo CSV.

    Returns:
        DataFrame con las columnas crudas del dataset.
    """
    return pd.read_csv(path)


def compute_quality(df: pd.DataFrame) -> dict[str, Any]:
    """Calcula metricas de calidad de datos.

    Args:
        df: DataFrame crudo.

    Returns:
        Diccionario con n_rows, n_cols, dtypes, nulos, duplicados,
        cardinalidad de categoricas y outliers de Age/Fare.
    """
    n_rows, n_cols = df.shape

    missing = [
        {"column": col, "pct_missing": round(float(df[col].isna().mean() * 100), 2)}
        for col in df.columns
        if df[col].isna().any()
    ]
    missing.sort(key=lambda item: item["pct_missing"], reverse=True)

    dtypes = {col: str(dtype) for col, dtype in df.dtypes.items()}

    # Duplicados: filas completas y filas ignorando el identificador unico.
    n_dup_full = int(df.duplicated().sum())
    n_dup_no_id = int(df.drop(columns=["PassengerId"]).duplicated().sum())

    # DECISIÓN: en pandas 3 las columnas texto son dtype 'str'; las
    # seleccionamos explicitamente para evitar el FutureWarning de 'object'.
    categorical_cols = df.select_dtypes(include=["object", "str"]).columns
    cardinality = {
        col: {
            "n_unique": int(df[col].nunique(dropna=True)),
            "ratio_to_rows": round(float(df[col].nunique(dropna=True) / n_rows), 3),
            "id_like": bool(df[col].nunique(dropna=True) / n_rows > HIGH_CARDINALITY_RATIO),
        }
        for col in categorical_cols
    }

    outliers = {col: _outlier_summary(df[col]) for col in ("Age", "Fare")}

    return {
        "n_rows": int(n_rows),
        "n_cols": int(n_cols),
        "dtypes": dtypes,
        "missing": missing,
        "duplicates": {"full_rows": n_dup_full, "ignoring_passenger_id": n_dup_no_id},
        "categorical_cardinality": cardinality,
        "outliers": outliers,
    }


def _outlier_summary(series: pd.Series) -> dict[str, Any]:
    """Resume outliers de una serie numerica via regla de Tukey (IQR).

    Args:
        series: Serie numerica (puede tener nulos).

    Returns:
        Diccionario con cuartiles, limites, conteo y porcentaje de outliers.
    """
    clean = series.dropna()
    q1 = float(clean.quantile(0.25))
    q3 = float(clean.quantile(0.75))
    iqr = q3 - q1
    lower = q1 - IQR_MULTIPLIER * iqr
    upper = q3 + IQR_MULTIPLIER * iqr
    is_outlier = (clean < lower) | (clean > upper)
    n_out = int(is_outlier.sum())
    return {
        "min": round(float(clean.min()), 3),
        "max": round(float(clean.max()), 3),
        "mean": round(float(clean.mean()), 3),
        "median": round(float(clean.median()), 3),
        "q1": round(q1, 3),
        "q3": round(q3, 3),
        "iqr_lower_bound": round(lower, 3),
        "iqr_upper_bound": round(upper, 3),
        "n_outliers": n_out,
        "pct_outliers": round(float(n_out / len(clean) * 100), 2),
    }


def compute_target_balance(df: pd.DataFrame) -> dict[str, Any]:
    """Calcula el balance de la clase objetivo.

    Args:
        df: DataFrame crudo.

    Returns:
        Conteos y proporciones por clase, mas la tasa global de supervivencia.
    """
    counts = df[TARGET_COL].value_counts().sort_index()
    props = df[TARGET_COL].value_counts(normalize=True).sort_index()
    return {
        "counts": {int(k): int(v) for k, v in counts.items()},
        "proportions": {int(k): round(float(v), 4) for k, v in props.items()},
        "overall_survival_rate": round(float(df[TARGET_COL].mean()), 4),
        "is_imbalanced": bool(props.min() < 0.4),
    }


def survival_rate_by(df: pd.DataFrame, col: str) -> dict[str, Any]:
    """Tasa de supervivencia y soporte por categoria.

    Args:
        df: DataFrame crudo.
        col: Columna categorica de agrupacion.

    Returns:
        Diccionario {categoria: {survival_rate, count}}.
    """
    grouped = df.groupby(col, dropna=False)[TARGET_COL].agg(["mean", "count"])
    return {
        (str(idx) if pd.notna(idx) else "NaN"): {
            "survival_rate": round(float(row["mean"]), 4),
            "count": int(row["count"]),
        }
        for idx, row in grouped.iterrows()
    }


def numeric_correlations(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Matriz de correlacion de Pearson sobre columnas numericas.

    Args:
        df: DataFrame crudo.

    Returns:
        Matriz de correlacion como dict anidado redondeado.
    """
    numeric = df.select_dtypes(include=[np.number]).drop(columns=["PassengerId"])
    corr = numeric.corr(numeric_only=True).round(3)
    return {row: {c: float(v) for c, v in corr.loc[row].items()} for row in corr.index}


def extract_title(name_series: pd.Series) -> pd.Series:
    """Extrae el titulo (Mr, Mrs, Miss, ...) de la columna Name.

    Args:
        name_series: Serie con los nombres completos.

    Returns:
        Serie de strings con el titulo extraido.
    """
    return name_series.str.extract(TITLE_REGEX, expand=False).str.strip()


def analyze_engineering_signals(df: pd.DataFrame) -> dict[str, Any]:
    """Genera insights para feature engineering (Name, Cabin, familia).

    Args:
        df: DataFrame crudo.

    Returns:
        Diccionario con analisis de titulos, deck (Cabin), y tamano familiar.
    """
    # --- Name -> Title ---
    titles = extract_title(df["Name"])
    title_counts = titles.value_counts()
    title_survival = (
        df.assign(_title=titles)
        .groupby("_title", dropna=False)[TARGET_COL]
        .agg(["mean", "count"])
    )
    title_info = {
        str(t): {
            "count": int(title_survival.loc[t, "count"]),
            "survival_rate": round(float(title_survival.loc[t, "mean"]), 4),
            "rare": bool(int(title_survival.loc[t, "count"]) < TITLE_RARE_THRESHOLD),
        }
        for t in title_survival.index
    }

    # --- Cabin -> Deck (primera letra) ---
    deck = df["Cabin"].str[0]
    deck_survival = (
        df.assign(_deck=deck)
        .groupby("_deck", dropna=False)[TARGET_COL]
        .agg(["mean", "count"])
    )
    deck_info = {
        (str(d) if pd.notna(d) else "Unknown"): {
            "count": int(deck_survival.loc[d, "count"])
            if d in deck_survival.index
            else 0,
            "survival_rate": round(float(deck_survival.loc[d, "mean"]), 4)
            if d in deck_survival.index
            else None,
        }
        for d in deck_survival.index
    }
    has_cabin_rate = (
        df.assign(_has_cabin=df["Cabin"].notna())
        .groupby("_has_cabin")[TARGET_COL]
        .mean()
    )

    # --- SibSp + Parch -> FamilySize / IsAlone ---
    family_size = df["SibSp"] + df["Parch"] + 1  # +1 = el propio pasajero
    is_alone = (family_size == 1)
    fam_survival = (
        df.assign(_fam=family_size)
        .groupby("_fam")[TARGET_COL]
        .agg(["mean", "count"])
    )
    family_info = {
        int(size): {
            "count": int(fam_survival.loc[size, "count"]),
            "survival_rate": round(float(fam_survival.loc[size, "mean"]), 4),
        }
        for size in fam_survival.index
    }
    alone_survival = (
        df.assign(_alone=is_alone).groupby("_alone")[TARGET_COL].mean()
    )

    return {
        "name_titles": {
            "n_distinct": int(titles.nunique()),
            "top_counts": {str(k): int(v) for k, v in title_counts.head(8).items()},
            "survival_by_title": title_info,
        },
        "cabin_deck": {
            "pct_missing": round(float(df["Cabin"].isna().mean() * 100), 2),
            "survival_by_deck": deck_info,
            "survival_by_has_cabin": {
                str(bool(k)): round(float(v), 4) for k, v in has_cabin_rate.items()
            },
        },
        "family": {
            "survival_by_family_size": family_info,
            "survival_alone_vs_not": {
                str(bool(k)): round(float(v), 4) for k, v in alone_survival.items()
            },
        },
    }


# --- Figuras -----------------------------------------------------------------
def _save(fig: plt.Figure, name: str) -> str:
    """Guarda una figura con los parametros estandar y la cierra.

    Args:
        fig: Figura de matplotlib.
        name: Nombre de archivo (incluye prefijo eda_ y extension .png).

    Returns:
        Ruta absoluta del archivo guardado.
    """
    path = FIGURES_DIR / name
    fig.savefig(path, dpi=FIGURE_DPI, bbox_inches=FIGURE_BBOX)
    plt.close(fig)
    return str(path)


def generate_figures(df: pd.DataFrame) -> list[str]:
    """Genera y guarda todas las figuras del EDA.

    Args:
        df: DataFrame crudo.

    Returns:
        Lista de rutas absolutas de las figuras guardadas.
    """
    sns.set_theme(style="whitegrid")
    paths: list[str] = []

    # 1. Balance de clase
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.countplot(x=TARGET_COL, data=df, ax=ax, hue=TARGET_COL, legend=False,
                  palette="Set2")
    ax.set_title("Balance de la clase objetivo (Survived)")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["No sobrevivio (0)", "Sobrevivio (1)"])
    paths.append(_save(fig, "eda_class_balance.png"))

    # 2. Supervivencia por sexo
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.barplot(x="Sex", y=TARGET_COL, data=df, ax=ax, hue="Sex", legend=False,
                palette="Set1", errorbar=None)
    ax.set_title("Tasa de supervivencia por sexo")
    ax.set_ylabel("Tasa de supervivencia")
    paths.append(_save(fig, "eda_survival_by_sex.png"))

    # 3. Supervivencia por clase
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.barplot(x="Pclass", y=TARGET_COL, data=df, ax=ax, hue="Pclass",
                legend=False, palette="viridis", errorbar=None)
    ax.set_title("Tasa de supervivencia por clase (Pclass)")
    ax.set_ylabel("Tasa de supervivencia")
    paths.append(_save(fig, "eda_survival_by_pclass.png"))

    # 4. Distribucion de edad por Survived
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(data=df, x="Age", hue=TARGET_COL, kde=True, ax=ax,
                 palette="Set2", bins=30, multiple="layer")
    ax.set_title("Distribucion de Age por Survived")
    paths.append(_save(fig, "eda_age_by_survived.png"))

    # 5. Heatmap de correlacion
    numeric = df.select_dtypes(include=[np.number]).drop(columns=["PassengerId"])
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(numeric.corr(numeric_only=True), annot=True, fmt=".2f",
                cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Heatmap de correlacion (numericas)")
    paths.append(_save(fig, "eda_correlation_heatmap.png"))

    # 6. % de nulos por columna
    pct_missing = (df.isna().mean() * 100).sort_values(ascending=False)
    pct_missing = pct_missing[pct_missing > 0]
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.barplot(x=pct_missing.values, y=pct_missing.index, ax=ax,
                hue=pct_missing.index, legend=False, palette="rocket")
    ax.set_title("Porcentaje de valores nulos por columna")
    ax.set_xlabel("% nulos")
    paths.append(_save(fig, "eda_missing_pct.png"))

    # 7. (extra) Distribucion de Fare por Survived
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(data=df, x="Fare", hue=TARGET_COL, kde=True, ax=ax,
                 palette="Set2", bins=40, multiple="layer")
    ax.set_title("Distribucion de Fare por Survived")
    paths.append(_save(fig, "eda_fare_by_survived.png"))

    return paths


def build_recommendations() -> list[str]:
    """Recomendaciones concretas para el ingeniero de features.

    Returns:
        Lista de strings accionables (imputar / derivar / dropear).
    """
    return [
        "Imputar Age (~20% nulos) DENTRO del Pipeline de CV; preferir mediana por "
        "grupo (Title o Pclass+Sex) en vez de mediana global, via "
        "transformador custom dentro del ColumnTransformer (ADR 004).",
        "Imputar Embarked (2 nulos) con la moda ('S') dentro del Pipeline.",
        "Imputar Fare con la mediana dentro del Pipeline (no hay nulos en train "
        "pero el test de Kaggle tiene 1; el mismo pipeline debe cubrirlo).",
        "Derivar Title desde Name (regex ', ([^.]+)\\.') y agrupar titulos raros "
        "(<10) en 'Rare'; Master/Mrs/Miss tienen alta supervivencia, Mr baja.",
        "Derivar FamilySize = SibSp + Parch + 1 e IsAlone = (FamilySize == 1); "
        "familias de 2-4 sobreviven mas, solos y familias muy grandes menos.",
        "Derivar HasCabin = Cabin.notna() y Deck = primera letra de Cabin; Cabin "
        "tiene ~77% nulos asi que NO usar como categoria fina sin agrupar.",
        "Derivar FarePerPerson = Fare / FamilySize para corregir tickets de grupo "
        "(Fare es por ticket, no por persona).",
        "Codificar Sex y Embarked con OneHot dentro del ColumnTransformer; "
        "Pclass tratar como categorica ordinal o OneHot.",
        "Dropear PassengerId (identificador), Name (ya extraido Title) y Ticket "
        "(alta cardinalidad, ~681 unicos) salvo que se derive un GroupSize.",
        "Considerar tratar outliers de Fare (~13%) con escalado robusto o "
        "log1p(Fare) dentro del Pipeline, no recortando filas.",
        "Aplicar escalado (StandardScaler/RobustScaler) a numericas dentro del "
        "Pipeline para modelos sensibles a escala (LogReg, SVM).",
    ]


def main() -> None:
    """Orquesta el EDA completo: carga, analisis, figuras y persistencia JSON."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)

    df = load_data(RAW_DATA_PATH)

    quality = compute_quality(df)
    target_balance = compute_target_balance(df)
    survival_by = {
        "Sex": survival_rate_by(df, "Sex"),
        "Pclass": survival_rate_by(df, "Pclass"),
        "Embarked": survival_rate_by(df, "Embarked"),
    }
    correlations = numeric_correlations(df)
    engineering = analyze_engineering_signals(df)
    figures = generate_figures(df)
    recommendations = build_recommendations()

    # Hallazgos clave en lenguaje natural.
    key_findings = [
        f"Dataset de {quality['n_rows']} filas x {quality['n_cols']} columnas; "
        f"sin filas duplicadas completas ({quality['duplicates']['full_rows']}).",
        f"Clase objetivo desbalanceada moderadamente: "
        f"{target_balance['proportions'][1] * 100:.1f}% sobreviven vs "
        f"{target_balance['proportions'][0] * 100:.1f}% no.",
        "Nulos relevantes: Cabin ~77%, Age ~20%, Embarked ~0.2%; el resto completo.",
        f"Sexo es el predictor mas fuerte: mujeres "
        f"{survival_by['Sex']['female']['survival_rate'] * 100:.0f}% vs hombres "
        f"{survival_by['Sex']['male']['survival_rate'] * 100:.0f}%.",
        f"Pclass discrimina fuerte: 1a {survival_by['Pclass']['1']['survival_rate'] * 100:.0f}% "
        f"vs 3a {survival_by['Pclass']['3']['survival_rate'] * 100:.0f}%.",
        "Title (derivado de Name) separa muy bien la supervivencia "
        "(Mrs/Miss/Master alto, Mr bajo).",
        "FamilySize tiene relacion no lineal: familias 2-4 sobreviven mas que "
        "solos o familias grandes.",
        "Tener Cabin registrado correlaciona con mayor supervivencia (proxy de clase/ubicacion).",
        f"Fare tiene ~{quality['outliers']['Fare']['pct_outliers']:.0f}% de outliers "
        f"(distribucion muy sesgada a la derecha); conviene log/robust scaling.",
        f"Reproducibilidad: RANDOM_STATE={RANDOM_STATE} importado de src.constants.",
    ]

    results: dict[str, Any] = {
        "status": "success",
        "n_rows": quality["n_rows"],
        "data_quality": quality,
        "target_distribution": target_balance,
        "survival_rates": survival_by,
        "numeric_correlations": correlations,
        "engineering_signals": engineering,
        "missing": quality["missing"],
        "key_findings": key_findings,
        "feature_recommendations": recommendations,
        "figures": figures,
        "random_state": RANDOM_STATE,
    }

    with RESULTS_JSON_PATH.open("w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)

    print(f"EDA OK. JSON -> {RESULTS_JSON_PATH}")
    print(f"Figuras generadas: {len(figures)}")
    for p in figures:
        print(f"  - {p}")


if __name__ == "__main__":
    main()
