"""Pipeline de ingeniería de features para el dataset Titanic.

Construye un pipeline de transformación REPRODUCIBLE y a prueba de data leakage
para la clasificación binaria de supervivencia (``Survived``).

El módulo expone:
    - ``TitanicFeatureDeriver``: transformer sin estado que deriva features de las
      columnas crudas (Title, FamilySize, IsAlone, Deck) y dropea columnas no usadas.
    - ``make_feature_pipeline``: compone el deriver con un ``ColumnTransformer`` que
      imputa, escala y codifica. NO incluye clasificador.
    - ``load_raw`` / ``split_X_y``: utilidades de carga y separación X/y.
    - ``get_feature_names``: recupera los nombres de columnas tras el OneHot.

Cumple ADR 004: todo transformador con estado (imputers, scaler, encoder) se ajusta
DENTRO del pipeline durante la validación cruzada del científico de datos, nunca
sobre el dataset completo antes del split. El mismo pipeline sirve para el train de
891 filas y para el test de Kaggle (que tiene nulos extra en Fare).
"""

from __future__ import annotations

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.constants import RANDOM_STATE  # noqa: F401  (re-exportado para uso del DS)

# --- Nombres de columnas crudas (sin magic strings dispersos) ---------------
TARGET_COLUMN: str = "Survived"
COL_NAME: str = "Name"
COL_SIBSP: str = "SibSp"
COL_PARCH: str = "Parch"
COL_CABIN: str = "Cabin"

# DECISIÓN: se dropean por ser identificadores / id_like sin señal generalizable.
#   PassengerId (id puro), Name (ya extraído Title), Ticket (681 únicos, id_like),
#   Cabin (77% nulos; su señal se captura vía Deck).
COLUMNS_TO_DROP: tuple[str, ...] = ("PassengerId", "Name", "Ticket", "Cabin")

# --- Features derivadas ------------------------------------------------------
COL_TITLE: str = "Title"
COL_FAMILY_SIZE: str = "FamilySize"
COL_IS_ALONE: str = "IsAlone"
COL_DECK: str = "Deck"

# DECISIÓN: regex pide el token alfabético previo a un punto (', Owen Harris' no
#   tiene punto; 'Mr.' sí). Captura el título honorífico del nombre.
TITLE_REGEX: str = r" ([A-Za-z]+)\."

# DECISIÓN: normalización de títulos equivalentes según convención francesa/inglesa.
TITLE_REPLACEMENTS: dict[str, str] = {
    "Mlle": "Miss",
    "Ms": "Miss",
    "Mme": "Mrs",
}

# DECISIÓN: títulos comunes que se conservan; el resto se agrupa en 'Rare' para
#   evitar categorías de baja frecuencia (Dr, Rev, Major, Col, Countess, etc.).
COMMON_TITLES: frozenset[str] = frozenset({"Mr", "Mrs", "Miss", "Master"})
RARE_TITLE: str = "Rare"

# DECISIÓN: marcador explícito para Deck cuando Cabin es nulo (77% de los casos).
UNKNOWN_DECK: str = "Unknown"

# Valor base de FamilySize: el propio pasajero cuenta como 1.
SOLO_FAMILY_SIZE: int = 1

# --- Columnas de salida del deriver, agrupadas por tipo de transformación ----
# DECISIÓN: FamilySize entra como numérica (relación monótona aprovechable tras
#   escalado); IsAlone como categórica binaria (one-hot 0/1).
NUMERIC_FEATURES: list[str] = ["Age", "Fare", COL_FAMILY_SIZE]
CATEGORICAL_FEATURES: list[str] = [
    "Pclass",
    "Sex",
    "Embarked",
    COL_TITLE,
    COL_DECK,
    COL_IS_ALONE,
]


class TitanicFeatureDeriver(BaseEstimator, TransformerMixin):
    """Deriva features del Titanic a partir de columnas crudas (sin estado).

    Este transformer NO aprende nada en ``fit`` (es stateless); toda la lógica vive
    en ``transform``. Por eso es seguro respecto a leakage: no usa estadísticos del
    conjunto de entrenamiento. La imputación/escalado/encoding con estado se delega
    al ``ColumnTransformer`` posterior (ADR 004).

    Deriva:
        - ``Title``: extraído de ``Name`` vía regex, con normalización y agrupación
          de títulos raros en ``'Rare'``.
        - ``FamilySize``: ``SibSp + Parch + 1``.
        - ``IsAlone``: ``1`` si ``FamilySize == 1``, si no ``0``.
        - ``Deck``: primera letra de ``Cabin``; ``'Unknown'`` si es nulo.

    Y dropea ``PassengerId``, ``Name``, ``Ticket`` y ``Cabin``. No toca ``Survived``.
    """

    def fit(self, X: pd.DataFrame, y: object = None) -> "TitanicFeatureDeriver":
        """No-op: el transformer no tiene estado.

        Args:
            X (pd.DataFrame): Datos crudos de entrada. No se inspeccionan.
            y (object): Ignorado. Presente por compatibilidad con la API de sklearn.

        Returns:
            TitanicFeatureDeriver: La propia instancia (``self``).
        """
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Deriva las features y dropea columnas no usadas.

        Args:
            X (pd.DataFrame): DataFrame con (al menos) las columnas crudas del
                Titanic: ``Name``, ``SibSp``, ``Parch``, ``Cabin``, etc.

        Returns:
            pd.DataFrame: Nuevo DataFrame con las features derivadas añadidas y las
            columnas de ``COLUMNS_TO_DROP`` eliminadas. La entrada no se muta.
        """
        # DECISIÓN: copia defensiva para no mutar el DataFrame del llamante.
        df = X.copy()

        # --- Title -----------------------------------------------------------
        # Operación vectorizada (str.extract), sin loops.
        titles = df[COL_NAME].str.extract(TITLE_REGEX, expand=False)
        titles = titles.replace(TITLE_REPLACEMENTS)
        # Agrupa cualquier título fuera de los comunes en 'Rare'.
        titles = titles.where(titles.isin(COMMON_TITLES), other=RARE_TITLE)
        df[COL_TITLE] = titles

        # --- FamilySize / IsAlone -------------------------------------------
        df[COL_FAMILY_SIZE] = df[COL_SIBSP] + df[COL_PARCH] + SOLO_FAMILY_SIZE
        df[COL_IS_ALONE] = (df[COL_FAMILY_SIZE] == SOLO_FAMILY_SIZE).astype(int)

        # --- Deck ------------------------------------------------------------
        # Primera letra de Cabin; 'Unknown' cuando es nulo (vectorizado).
        df[COL_DECK] = df[COL_CABIN].str[0].fillna(UNKNOWN_DECK)

        # --- Drop columnas no usadas ----------------------------------------
        # errors='ignore' por si el test de Kaggle no trae alguna columna.
        df = df.drop(columns=list(COLUMNS_TO_DROP), errors="ignore")
        return df


def make_feature_pipeline() -> Pipeline:
    """Construye el pipeline de features (sin clasificador).

    Compone ``TitanicFeatureDeriver`` con un ``ColumnTransformer`` que:
        - Numéricas (``Age``, ``Fare``, ``FamilySize``): imputación por mediana +
          ``StandardScaler``.
        - Categóricas (``Pclass``, ``Sex``, ``Embarked``, ``Title``, ``Deck``,
          ``IsAlone``): imputación por moda + ``OneHotEncoder(handle_unknown='ignore')``.

    El científico de datos debe encadenar su clasificador detrás de este pipeline
    (ej. ``Pipeline([("features", make_feature_pipeline()), ("clf", ...)])``) para
    que TODO se fitee dentro de la validación cruzada (ADR 004, sin leakage).

    Returns:
        sklearn.pipeline.Pipeline: Pipeline con pasos ``"derive"`` y ``"preprocess"``
        que produce una matriz numérica densa lista para un estimador.
    """
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            # DECISIÓN: handle_unknown='ignore' para categorías nunca vistas en CV
            #   o en el test de Kaggle (ej. un Deck/Title ausente del fold de train).
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )

    return Pipeline(
        steps=[
            ("derive", TitanicFeatureDeriver()),
            ("preprocess", preprocessor),
        ]
    )


def load_raw(path: str) -> pd.DataFrame:
    """Carga el CSV crudo del Titanic.

    Args:
        path (str): Ruta al archivo CSV crudo.

    Returns:
        pd.DataFrame: DataFrame con las columnas originales sin transformar.
    """
    return pd.read_csv(path)


def split_X_y(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separa features (X) del target (y = ``Survived``).

    Args:
        df (pd.DataFrame): DataFrame crudo que contiene la columna ``Survived``.

    Returns:
        tuple[pd.DataFrame, pd.Series]: Par ``(X, y)`` donde ``X`` excluye la
        columna target e ``y`` es la serie ``Survived``.
    """
    y = df[TARGET_COLUMN]
    X = df.drop(columns=[TARGET_COLUMN])
    return X, y


def get_feature_names(fitted_pipeline: Pipeline) -> list[str]:
    """Recupera los nombres de columnas tras la transformación (post One-Hot).

    Útil para mapear importancias/coeficientes del modelo a features legibles.

    Args:
        fitted_pipeline (sklearn.pipeline.Pipeline): Pipeline YA fiteado, ya sea el
            devuelto por :func:`make_feature_pipeline` o uno que lo contenga como
            paso ``"preprocess"`` (p. ej. el pipeline completo con clasificador).

    Returns:
        list[str]: Nombres de las columnas de salida del ``ColumnTransformer``,
        en el orden de la matriz transformada.

    Raises:
        ValueError: Si no se encuentra el paso ``"preprocess"`` (ColumnTransformer)
            dentro del pipeline.
    """
    # DECISIÓN: localizamos el ColumnTransformer por nombre de paso para soportar
    #   tanto el pipeline de features solo como el pipeline completo con clasificador.
    if "preprocess" not in fitted_pipeline.named_steps:
        raise ValueError(
            "El pipeline no contiene un paso 'preprocess' (ColumnTransformer)."
        )
    preprocessor = fitted_pipeline.named_steps["preprocess"]
    return list(preprocessor.get_feature_names_out())
