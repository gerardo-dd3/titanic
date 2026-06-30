# titanic

Predecir quiénes sobrevivieron al Titanic

**Autor:** Gerardo G  
**Python:** 3.14.5

> ⚠️ **Antes de escribir código**, lee [`docs/constitution.md`](docs/constitution.md), [`docs/memory.md`](docs/memory.md) y [`docs/ai_workflow.md`](docs/ai_workflow.md).  
> Toda contribución debe ser consistente con las decisiones ahí documentadas.

## Estructura

```
titanic/
├── docs/
│   ├── constitution.md   # reglas del equipo — leer antes de codear
│   ├── memory.md         # decisiones de arquitectura del proyecto
│   └── ai_workflow.md    # protocolo de trabajo con IA generativa
├── data/
│   ├── raw/              # datos originales — nunca modificar, nunca al repo
│   ├── processed/        # datos transformados listos para modelado
│   └── external/         # fuentes externas (shapefiles, catálogos, etc.)
├── notebooks/            # exploración — nunca van a producción
├── src/                  # código productivo
│   ├── constants.py      # seeds, magic numbers, umbrales globales
│   ├── features/         # ingeniería de variables
│   ├── models/           # entrenamiento, inferencia
│   └── utils/            # helpers compartidos
├── tests/
│   ├── fixtures/         # solo datos sintéticos — nunca datos reales
│   └── conftest.py
└── outputs/              # artefactos, reportes, figuras — no al repo
```

## Contrato del módulo

> Completar estas secciones al inicio de cada proyecto, antes de escribir código productivo.  
> Son el contrato que comparten quienes construyen el módulo y quienes lo consumen.

### Entradas

<!-- ¿Qué datos recibe el módulo? Describir cada input con tipo, rango esperado y origen. -->

| Campo | Tipo | Rango / Valores válidos | Origen |
|-------|------|------------------------|--------|
| ...   | ...  | ...                    | ...    |

### Salidas esperadas

<!-- ¿Qué debe devolver? Describir formato, tipo y estructura. -->

| Campo | Tipo | Formato | Notas |
|-------|------|---------|-------|
| ...   | ...  | ...     | ...   |

### Restricciones clave

<!-- Rendimiento, memoria, compatibilidad de versiones, obligaciones regulatorias. -->

- **Rendimiento:** ...
- **Memoria:** ...
- **Compatibilidad:** Python 3.14.5, ver `requirements.txt`
- **Regulación:** <!-- LFPDPPP, CNBV, Ley Fintech — lo que aplique al proyecto -->

### Casos límite

<!-- Qué debe pasar ante: entradas vacías, nulls, outliers extremos, tipos inesperados, bordes del dominio. -->

| Caso | Entrada | Comportamiento esperado |
|------|---------|------------------------|
| DataFrame vacío | `df` con 0 filas | ... |
| Nulos en columna crítica | `NaN` en `col_x` | ... |
| Outlier extremo | valor fuera de rango | ... |
| Tipo inesperado | `str` donde se espera `float` | ... |
| ... | ... | ... |

### Decisión metodológica

<!-- ¿Por qué este enfoque y no otro? Documentar alternativas descartadas y criterio de elección. -->

```
# DECISIÓN: se eligió [enfoque] sobre [alternativas] porque...
# Alternativas evaluadas: ...
# Trade-offs aceptados: ...
# Revisado por: (senior)
```

---

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Convenciones de commits (dd3tech)

```
[tipo][AI:herramienta?] descripción corta en imperativo
```

Ejemplos:
```
feat[AI:Claude] agregar normalización de features por segmento
fix agregar manejo de nulos en pipeline de ingesta
test agregar fixtures sintéticos para modelo de scoring
```

Ver `docs/constitution.md` para la lista completa de tipos y reglas de IA.

## Antes de hacer commit

```bash
# Limpiar outputs de notebooks
jupyter nbconvert --clear-output --inplace notebooks/*.ipynb

# Tests con cobertura mínima (≥ 80%)
pytest --cov=src --cov-fail-under=80
```
