"""Generación del submission de Kaggle para la clasificación Titanic.

Carga el pipeline ganador persistido con ``joblib`` (que incluye derivación de
features + preprocesamiento + clasificador), lee un CSV de test estilo Kaggle (las
MISMAS columnas crudas que el train, pero SIN la columna ``Survived``), aplica el
MISMO pipeline para predecir y escribe ``outputs/submission.csv`` con el formato
exigido por Kaggle: dos columnas, ``PassengerId`` y ``Survived``.

Cumple ADR 004: el preprocesamiento con estado vive dentro del pipeline serializado
y se aplica tal cual fue fiteado en CV/train, sin re-ajustar nada sobre el test
(sin data leakage). La imputación por mediana cubre el nulo de ``Fare`` típico del
test de Kaggle y ``handle_unknown='ignore'`` tolera categorías nuevas en
``Title``/``Deck``.

Ejecutar con el intérprete del repo:
    .venv/bin/python -m src.models.predict --test-csv ruta/al/test.csv

Si no se pasa ``--test-csv``, por defecto usa el CSV crudo de train (quitando
``Survived``), útil como verificación de humo (smoke test) del formato de salida.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from src.features.build_features import TARGET_COLUMN

# --- Rutas (absolutas, derivadas de la raíz del repo) -----------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH: Path = (
    PROJECT_ROOT / "outputs" / "models" / "best_model_svc.joblib"
)
DEFAULT_TEST_CSV: Path = PROJECT_ROOT / "data" / "raw" / "Titanic-Dataset.csv"
DEFAULT_SUBMISSION_PATH: Path = PROJECT_ROOT / "outputs" / "submission.csv"

# --- Nombres de columnas de salida (formato Kaggle) -------------------------
ID_COLUMN: str = "PassengerId"
SUBMISSION_COLUMNS: list[str] = [ID_COLUMN, TARGET_COLUMN]


def load_model(model_path: Path) -> Pipeline:
    """Carga el pipeline ganador serializado con joblib.

    Args:
        model_path (Path): Ruta al artefacto ``.joblib`` del mejor modelo. Debe
            contener un ``sklearn.pipeline.Pipeline`` completo (features + clf).

    Returns:
        sklearn.pipeline.Pipeline: Pipeline fiteado listo para ``predict``.

    Raises:
        FileNotFoundError: Si el artefacto no existe en la ruta indicada.
    """
    if not model_path.exists():
        raise FileNotFoundError(
            f"No se encontró el artefacto del modelo en: {model_path}. "
            "Ejecuta primero 'src.models.train' para generarlo."
        )
    return joblib.load(model_path)


def load_test_data(test_csv: Path) -> pd.DataFrame:
    """Carga el CSV de test estilo Kaggle (columnas crudas, sin ``Survived``).

    Si el CSV trae la columna ``Survived`` (p. ej. cuando se usa el propio train
    como verificación de humo), se descarta para emular un test real de Kaggle.

    Args:
        test_csv (Path): Ruta al CSV de test con las columnas crudas del Titanic.

    Returns:
        pd.DataFrame: DataFrame con las columnas crudas, sin la columna target.

    Raises:
        FileNotFoundError: Si el CSV no existe en la ruta indicada.
        KeyError: Si falta la columna identificadora ``PassengerId``.
    """
    if not test_csv.exists():
        raise FileNotFoundError(f"No se encontró el CSV de test en: {test_csv}.")

    df = pd.read_csv(test_csv)
    if ID_COLUMN not in df.columns:
        raise KeyError(
            f"El CSV de test debe contener la columna '{ID_COLUMN}'; "
            f"columnas encontradas: {list(df.columns)}."
        )
    # DECISIÓN: descartamos 'Survived' si viene (smoke test sobre train) para que
    #   la entrada sea idéntica en forma a un test real de Kaggle.
    if TARGET_COLUMN in df.columns:
        df = df.drop(columns=[TARGET_COLUMN])
    return df


def make_submission(model: Pipeline, test_df: pd.DataFrame) -> pd.DataFrame:
    """Predice la supervivencia y arma el DataFrame de submission de Kaggle.

    Aplica el MISMO pipeline ganador (derivación + preprocesamiento + clasificador)
    sobre las columnas crudas del test, sin re-ajustar ningún transformador.

    Args:
        model (sklearn.pipeline.Pipeline): Pipeline ganador fiteado.
        test_df (pd.DataFrame): Columnas crudas del test, incluyendo
            ``PassengerId`` y SIN ``Survived``.

    Returns:
        pd.DataFrame: DataFrame con exactamente las columnas
        ``[PassengerId, Survived]`` y ``Survived`` como enteros 0/1.
    """
    predictions = model.predict(test_df)
    submission = pd.DataFrame(
        {
            ID_COLUMN: test_df[ID_COLUMN].to_numpy(),
            # DECISIÓN: Kaggle exige enteros 0/1; forzamos int por si el
            #   clasificador devuelve floats.
            TARGET_COLUMN: pd.Series(predictions).astype(int).to_numpy(),
        }
    )
    return submission[SUBMISSION_COLUMNS]


def write_submission(submission: pd.DataFrame, out_path: Path) -> None:
    """Escribe el submission a disco en formato CSV sin índice.

    Args:
        submission (pd.DataFrame): DataFrame con columnas ``[PassengerId, Survived]``.
        out_path (Path): Ruta destino del CSV (se crean los directorios padre).
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(out_path, index=False)


def parse_args() -> argparse.Namespace:
    """Parsea los argumentos de línea de comandos.

    Returns:
        argparse.Namespace: Argumentos con ``model_path``, ``test_csv`` y
        ``out_path`` como objetos ``Path``.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Genera outputs/submission.csv aplicando el pipeline Titanic ganador "
            "a un CSV de test estilo Kaggle."
        )
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help=f"Ruta al artefacto .joblib (default: {DEFAULT_MODEL_PATH}).",
    )
    parser.add_argument(
        "--test-csv",
        type=Path,
        default=DEFAULT_TEST_CSV,
        help=(
            "Ruta al CSV de test (columnas crudas, sin Survived). "
            f"Default: el train como smoke test ({DEFAULT_TEST_CSV})."
        ),
    )
    parser.add_argument(
        "--out-path",
        type=Path,
        default=DEFAULT_SUBMISSION_PATH,
        help=f"Ruta del CSV de salida (default: {DEFAULT_SUBMISSION_PATH}).",
    )
    return parser.parse_args()


def main() -> None:
    """Orquesta la carga del modelo, la predicción y la escritura del submission."""
    args = parse_args()

    model = load_model(args.model_path)
    test_df = load_test_data(args.test_csv)
    submission = make_submission(model, test_df)
    write_submission(submission, args.out_path)

    n_rows = len(submission)
    n_survived = int(submission[TARGET_COLUMN].sum())
    print(f"[LOAD]  Modelo     -> {args.model_path}")
    print(f"[LOAD]  Test CSV   -> {args.test_csv} ({n_rows} filas)")
    print(
        f"[PRED]  Survived=1: {n_survived} / {n_rows} "
        f"({n_survived / n_rows:.1%})"
    )
    print(f"[SAVE]  Submission -> {args.out_path}")
    print(f"[OK]    Columnas: {list(submission.columns)}")


if __name__ == "__main__":
    main()
