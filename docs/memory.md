# memory.md — Decisiones de arquitectura

<!-- INSTRUCCIÓN PARA IA: Este archivo es contexto persistente del proyecto.
     Leerlo completo antes de generar cualquier código, sugerir estructuras
     o proponer nombres. Si una decisión aquí documentada entra en conflicto
     con una solicitud, señalarlo antes de proceder. -->

> **Propósito:** registro vivo de las decisiones de arquitectura del proyecto.  
> Actualizar cada vez que se tome una decisión no trivial — no solo al inicio.  
> Cada sección tiene un campo `Estado` para indicar si la decisión está vigente, en revisión o superada.

---

## 0. Problema a resolver

> **Tarea:** clasificación binaria — predecir si un pasajero del Titanic **sobrevivió** (`Survived` ∈ {0, 1}).
> Caso de referencia "Titanic - Machine Learning from Disaster" (Kaggle).

| Aspecto | Definición | Estado |
|---------|-----------|--------|
| Tipo de problema | Clasificación binaria supervisada | ✅ Vigente |
| Variable objetivo | `Survived` (0 = no sobrevivió, 1 = sobrevivió) | ✅ Vigente |
| Datos | `data/raw/Titanic-Dataset.csv` — 891 filas, 12 columnas | ✅ Vigente |
| Métrica primaria | **F1** y **AUC-ROC** (selección del mejor modelo) | ✅ Vigente |
| Métrica secundaria | Accuracy (comparabilidad con leaderboard de Kaggle) | ✅ Vigente |
| Validación | Cross-validation estratificada (`StratifiedKFold`, k=5) | ✅ Vigente |
| Entregable | Reporte HTML (`outputs/`) con EDA + comparación de modelos + auditoría | ✅ Vigente |

**Pipeline de agentes (crew) usado para resolverlo** — ver ADR 002:
analista (EDA) → ingeniero de features → científico de datos (entrena/compara) →
revisor (auditoría + posible reentrenamiento) → comunicación (reporte HTML) → QA (gate de performance).

**Features derivados acordados** (ingeniería de variables):
`Title` (extraído de `Name`: Mr/Mrs/Miss/Master/Rare), `FamilySize` (`SibSp + Parch + 1`),
`IsAlone` (`FamilySize == 1`), `Deck` (primera letra de `Cabin`, `Unknown` si nulo).

---

## 1. Lenguaje y versiones

| Componente | Versión | Estado | Notas |
|------------|---------|--------|-------|
| Python | 3.14.5 | ✅ Vigente | Definido en `pyproject.toml` |
| ... | ... | ... | ... |

**Dependencias principales** — ver `requirements.txt` para la lista completa.

| Librería | Versión mínima | Propósito | Estado |
|----------|---------------|-----------|--------|
| pandas | 3.0 | manipulación tabular | ✅ Vigente |
| numpy | 2.5 | operaciones vectorizadas | ✅ Vigente |
| scikit-learn | 1.9 | modelado, pipelines, CV | ✅ Vigente |
| matplotlib / seaborn | 3.11 / 0.13 | visualización (EDA, reporte) | ✅ Vigente |
| joblib | 1.5 | serialización de modelos (`.joblib`) | ✅ Vigente |
| **xgboost** | **3.3** | gradient boosting (modelo candidato) | ⚠️ Ver ADR 003 |
| SQLAlchemy | ... | acceso a PostgreSQL | ⏸️ No usado en este proyecto |
| neo4j | ... | acceso a Neo4j | ⏸️ No usado en este proyecto |

**Criterio de actualización de dependencias:**

```
# DECISIÓN: las versiones se fijan con == en producción y con >= en desarrollo.
# Actualizar solo con PR dedicado, tests pasando y revisión de senior.
# Nunca actualizar dependencias dentro de un PR de feature.
```

---

## 2. Patrones de diseño

### 2.1 Patrón general

```
# DECISIÓN: [describir el patrón central — pipeline funcional, OOP, etc.]
# Alternativas evaluadas: ...
# Criterio de elección: ...
# Estado: [Vigente / En revisión / Superado]
```

### 2.2 Acceso a datos

```
# DECISIÓN: todo acceso a PostgreSQL pasa por funciones en src/utils/db.py.
# Ningún notebook ni módulo de src/ abre conexiones directamente.
# Patrón: context manager con connection pooling (ver src/constants.py → DB_POOL_SIZE).
# Estado: Vigente
```

### 2.3 Acceso a S3

```
# DECISIÓN: todo acceso a S3 pasa por src/utils/storage.py.
# Rutas siguen la estructura: s3://{bucket}/{entorno}/{proyecto}/{fecha}/
# La IA no puede modificar storage.py sin aprobación senior (ver constitution.md).
# Estado: Vigente
```

### 2.4 Manejo de errores

```
# DECISIÓN: [raise explícito vs logging vs retorno de None — documentar aquí]
# Estado: ...
```

### 2.5 Configuración

```
# DECISIÓN: configuración via variables de entorno — nunca valores hardcodeados.
# Seeds y constantes numéricas van a src/constants.py.
# Secrets via AWS Secrets Manager — nunca en .env commiteado.
# Estado: Vigente
```

---

## 3. Convenciones de nombrado

### Python

| Elemento | Convención | Ejemplo |
|----------|-----------|---------|
| Módulos y archivos | `snake_case` | `feature_engineering.py` |
| Clases | `PascalCase` | `LuxuryScoreModel` |
| Funciones y métodos | `snake_case` | `compute_price_index()` |
| Variables | `snake_case` | `raw_features` |
| Constantes | `UPPER_SNAKE_CASE` | `RANDOM_STATE` |
| Variables privadas | `_snake_case` | `_internal_cache` |
| Type aliases | `PascalCase` | `FeatureMatrix = pd.DataFrame` |

### Datos y columnas

```
# DECISIÓN: [snake_case / camelCase / otro — definir aquí]
# Prefijos de columnas: [feature_, pred_, id_, ts_, etc. — lo que aplique]
# Estado: ...
```

### Archivos de datos y artefactos

```
# Patrón de nombres para archivos en S3:
# {entidad}_{versión}_{fecha}.{ext}
# Ejemplo: property_features_v2_2026-06-25.parquet
#
# Modelos entrenados:
# {modelo}_{target}_{fecha}.joblib
# Ejemplo: xgb_price_2026-06-25.joblib
```

### Tests

```
# Nomenclatura obligatoria (ver constitution.md):
# test_{función}_{escenario}_{resultado_esperado}
# Ejemplo: test_normalize_features_empty_df_raises_value_error
```

### Ramas Git

```
# feature/{ticket}-{descripcion-corta}
# fix/{ticket}-{descripcion-corta}
# experiment/{descripcion-corta}
# Ver constitution.md → Estrategia de ramas
```

---

## 4. Estructura de directorios

```
titanic/
├── docs/
│   ├── constitution.md     # reglas del equipo — no modificar sin aprobación senior
│   └── memory.md           # este archivo — decisiones de arquitectura
├── data/
│   ├── raw/                # datos originales — read-only, nunca al repo
│   ├── processed/          # outputs de pipelines de transformación
│   └── external/           # fuentes externas: catálogos, shapefiles, APIs
├── notebooks/
│   └── EDA.ipynb           # exploración inicial — nunca va a producción
├── src/
│   ├── constants.py        # seeds, umbrales, parámetros fijos — sin magic numbers
│   ├── eda.py              # análisis exploratorio reproducible → figuras + eda_results.json
│   ├── features/           # ingeniería de variables
│   │   ├── __init__.py
│   │   └── build_features.py  # pipeline sklearn anti-leakage (ADR 004)
│   ├── models/             # entrenamiento, evaluación, inferencia
│   │   ├── __init__.py
│   │   ├── train.py        # entrena/compara 4 modelos con CV, selecciona por F1
│   │   ├── audit.py        # auditoría del modelo ganador (confusión, errores, leakage)
│   │   └── predict.py      # inferencia → submission de Kaggle
│   ├── report/             # generación del reporte
│   │   ├── __init__.py
│   │   └── build_report.py # arma el HTML autocontenido desde los JSON + figuras
│   └── utils/              # helpers transversales
│       ├── __init__.py
│       ├── db.py           # [por crear] conexiones a PostgreSQL y Neo4j
│       └── storage.py      # [por crear] acceso a S3 — único punto de entrada
├── tests/
│   ├── fixtures/           # solo datos sintéticos — nunca datos de producción
│   └── conftest.py
└── outputs/                # artefactos generados — no al repo, van a S3
```

**Reglas de la estructura:**

- `src/` es el único código que va a producción — notebooks nunca
- Agregar carpetas o módulos nuevos requiere actualizar este archivo y aprobación senior (ver `constitution.md`)
- `src/utils/db.py` y `src/utils/storage.py` son puntos de entrada únicos — ningún otro módulo abre conexiones directamente

---

## 5. Registro de decisiones (ADR ligero)

> Agregar una entrada cada vez que se tome una decisión arquitectónica relevante.  
> No borrar entradas superadas — marcarlas como `⚠️ Superado` y documentar qué las reemplazó.

| # | Fecha | Decisión | Alternativas | Motivo | Estado |
|---|-------|----------|-------------|--------|--------|
| 001 | 2026-06-30 | Estructura de directorios inicial | cookiecutter-ds-simple, src-layout flat | consistencia con stack dd3tech y reglas de IA de la constitución | ✅ Vigente |
| 002 | 2026-06-30 | Resolver Titanic con un **crew de 6 agentes** (EDA → features → modelado → revisión → comunicación → QA) con loop de reentrenamiento revisor↔científico | un solo script monolítico; notebook único | separación de responsabilidades, auditoría independiente del modelo, reproducibilidad verificada por un agente revisor | ✅ Vigente |
| 003 | 2026-06-30 | Agregar **xgboost 3.3** (+ `joblib`, runtime `libomp`) a las dependencias | quedarse solo con sklearn (HistGradientBoosting como sustituto) | solicitado explícitamente por el dueño del proyecto como modelo candidato a comparar; aprobación senior registrada aquí conforme a Regla 5 de `ai_workflow.md` | ✅ Vigente |
| 004 | 2026-06-30 | Pipeline de features como `ColumnTransformer`/`Pipeline` de sklearn fiteado **dentro** de cada fold de CV | imputar/escalar sobre el dataset completo antes de CV | evita **data leakage**; garantiza que el mismo preprocesamiento aplique a train y al test de Kaggle | ✅ Vigente |
| 005 | 2026-06-30 | Agregar módulos `src/eda.py`, `src/models/{train,audit,predict}.py` y paquete `src/report/` | un único script monolítico en `src/` | un módulo por responsabilidad del crew (ADR 002); facilita revisión, reuso y trazabilidad | ✅ Vigente |
| 006 | 2026-06-30 | Agregar `.gitignore` estándar dd3tech y dejar de trackear `data/raw/Titanic-Dataset.csv` | seguir trackeando datos crudos | la constitución prohíbe commitear datos; el CSV ya estaba en el commit inicial. Se deja de trackear hacia adelante (purgarlo del historial requiere reescritura + decisión senior) | ✅ Vigente |

---

*Última actualización: 2026-06-30 — mantener sincronizado con el estado real del proyecto.*
