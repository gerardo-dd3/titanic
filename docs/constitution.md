# Constitución del equipo DS — dd3tech

<!-- INSTRUCCIÓN PARA IA: Lee este archivo completo antes de generar
     cualquier código. Todas las sugerencias deben ser consistentes
     con las decisiones aquí documentadas. Si algo entra en conflicto
     con estas reglas, señálalo antes de proceder. -->

---

## Reglas de seguridad (no negociables)

- Ningún dato con PII viaja fuera del entorno aprobado
- Credenciales solo via variables de entorno — nunca hardcodeadas ni en notebooks
- Sin requests a APIs externas desde notebooks sin aprobación senior
- Logs nunca deben contener valores de features individuales ni IDs de usuarios
- Accesos a AWS solo mediante SSH — nunca credenciales en código o archivos de configuración versionados
- Secrets gestionados via AWS Secrets Manager o variables de entorno del sistema — nunca en `.env` commiteados

---

## Stack de datos e infraestructura

### Bases de datos

- **PostgreSQL — inventory**: base de datos de inventario; usar siempre connection pooling (SQLAlchemy con `pool_size` explícito)
- **PostgreSQL — monopolio**: base de datos transaccional; queries de escritura deben ser transaccionales con rollback explícito
- **Neo4j**: instancia en AWS; usar driver oficial `neo4j-python`; queries en Cypher — no concatenar strings para construir queries (riesgo de injection)
- Regla general: ninguna query se construye por concatenación de strings — usar parámetros enlazados siempre (`:param` en SQLAlchemy, `$param` en Cypher)

### Herramientas de visualización y BI

- **Hex**: plataforma principal para notebooks compartidos y dashboards; el código que vaya a Hex debe ser autocontenido, bien documentado y sin dependencias de entorno local

### Infraestructura cloud

- **AWS**: entorno de cómputo y almacenamiento principal
- Acceso a instancias solo por SSH — nunca exponer puertos innecesarios
- Datos en S3: rutas con estructura `s3://{bucket}/{entorno}/{proyecto}/{fecha}/`

---

## Estándares de calidad mínimos

### Cobertura y correctitud

- Cobertura de tests: mínimo 80% en `src/`
- Toda función pública tiene docstring en formato Google Style con tipos de entrada, salida y descripción de parámetros
- Sin magic numbers — usar constantes nombradas en `src/constants.py` o en el módulo correspondiente
- Reproducibilidad: `random_state` y seeds siempre declarados explícitamente y centralizados en configuración

### Rendimiento y optimización

- Queries a PostgreSQL deben tener `EXPLAIN ANALYZE` revisado antes de ir a producción para tablas > 100k filas
- Queries a Neo4j deben usar índices declarados — verificar con `PROFILE` antes de producción
- Operaciones sobre DataFrames: preferir operaciones vectorizadas sobre loops; documentar cuando un loop sea inevitable y por qué
- Carga de datos: usar chunking explícito para datasets > 500MB — nunca cargar en memoria sin estimación previa del tamaño
- Conexiones a bases de datos: siempre cerrar explícitamente o usar context managers (`with engine.connect() as conn`)

### Documentación

- Cada módulo en `src/` tiene un docstring de nivel de módulo que describe su propósito
- Funciones complejas incluyen un ejemplo de uso en el docstring (sección `Examples:`)
- Decisiones no evidentes en el código se documentan con un comentario `# DECISIÓN:` que explica el porqué
- Notebooks en Hex: primera celda siempre es Markdown con propósito, autor, fecha y dependencias

---

## Convenciones de testing

- Tests escritos antes del código (TDD)
- Nomenclatura: `test_{función}_{escenario}_{resultado_esperado}`
- Fixtures de datos en `tests/fixtures/` — nunca datos reales de producción, solo datos sintéticos
- Un assert por test cuando sea posible
- Tests de integración con bases de datos usan bases de datos de prueba dedicadas — nunca apuntar a `inventory` o `monopolio` de producción en tests
- Mocks para conexiones a AWS, Neo4j y PostgreSQL en tests unitarios — usar `pytest-mock` o `unittest.mock`
- Tests de queries críticas incluyen verificación del plan de ejecución (no solo el resultado)

---

## Restricciones regulatorias — México

- **Ley Federal de Protección de Datos Personales en Posesión de los Particulares (LFPDPPP)**: aplica a cualquier dato que identifique o pueda identificar a una persona física
- **Modelos de crédito**: cumplimiento con regulación de la CNBV; cualquier variable usada en scoring debe estar documentada y ser explicable
- **Datos bancarios**: cumplimiento con CNBV y Ley para Regular las Instituciones de Tecnología Financiera (Ley Fintech)
- **Datos de salud**: cumplimiento con NOM-024-SSA3-2010 y LFPDPPP
- Regla operativa: ante duda sobre si un dato es PII o está regulado, tratar como si lo fuera y consultar antes de usar

---

## Estándares de Git

### Archivos prohibidos en el repositorio (nunca commitear)

**Credenciales y configuración sensible**
- `.env` y cualquier variante (`.env.local`, `.env.production`, etc.)
- Archivos de configuración con credenciales: `config.yml`, `settings.py` con valores hardcodeados
- Claves SSH o certificados: `*.pem`, `*.key`, `*.p12`, `*.pfx`
- Archivos de configuración de AWS: `~/.aws/credentials`, `aws-config.json`
- Tokens de acceso a APIs o servicios

**Datos**
- Cualquier archivo de datos: `*.csv`, `*.parquet`, `*.json` con datos reales
- Dumps de bases de datos: `*.sql`, `*.dump`, `*.bak`
- Archivos de S3 descargados localmente
- Outputs de modelos con datos embebidos
- Fixtures de tests con datos reales de producción — solo datos sintéticos en `tests/fixtures/`

**Artefactos de entorno y ejecución**
- Entornos virtuales: `venv/`, `.venv/`, `env/`, `conda-env/`
- Cache de Python: `__pycache__/`, `*.pyc`, `*.pyo`, `.pytest_cache/`
- Notebooks con outputs: los `.ipynb` se commitean **sin outputs ejecutados** — limpiar con `jupyter nbconvert --clear-output` antes del commit
- Modelos entrenados: `*.pkl`, `*.joblib`, `*.h5`, `*.pt` — van a S3, no al repo
- Archivos de IDEs con rutas locales: `.vscode/settings.json`, `.idea/`, `*.DS_Store`

### .gitignore mínimo obligatorio para todo proyecto

Ver `.gitignore` en la raíz del proyecto — es el estándar mínimo de dd3tech.

### Convenciones de commits

**Formato obligatorio:**
```
[tipo][AI:herramienta?] descripción corta en imperativo

Cuerpo opcional explicando el porqué, no el qué.
```

**Tipos:**
| Tipo | Cuándo usarlo |
|------|---------------|
| `feat` | Nueva funcionalidad |
| `fix` | Corrección de bug |
| `refactor` | Cambio sin nueva funcionalidad ni corrección de bug |
| `test` | Agregar o modificar tests |
| `docs` | Documentación únicamente |
| `chore` | Mantenimiento: dependencias, configuración |
| `data` | Cambios en pipelines o esquemas — nunca datos en sí |

**Sufijo de IA cuando aplique:**
- `[AI:Claude]`, `[AI:Copilot]`, `[AI:Cursor]` — generado con esa herramienta y revisado manualmente
- Sin sufijo AI = código escrito manualmente

**Ejemplos válidos:**
```
feat[AI:Claude] agregar función de normalización de features por segmento
fix agregar manejo de nulos en pipeline de ingesta de inventory
refactor[AI:Copilot] extraer lógica de conexión a Neo4j a clase dedicada
test agregar fixtures sintéticos para modelo de scoring
docs actualizar constitution.md con restricciones de Neo4j
```

### Estrategia de ramas

```
main          ← producción — protegida, solo merge via PR aprobado por senior
└── develop   ← integración — base para todas las ramas de trabajo
    ├── feature/{ticket}-{descripcion-corta}
    ├── fix/{ticket}-{descripcion-corta}
    └── experiment/{descripcion-corta}  ← exploración — nunca va directo a main
```

- Ramas `experiment/` son desechables — se cierran aunque no hagan merge
- Ningún push directo a `main` o `develop` — siempre vía Pull Request
- PRs requieren al menos un review de senior antes de merge
- Ramas de feature se eliminan después del merge

### Pull Requests

**El PR debe incluir:**
- Descripción de qué cambia y por qué
- Si hay código AI-asistido: qué herramienta se usó y qué se validó manualmente
- Referencia al ticket o tarea correspondiente
- Checklist del gate de la Capa 3 completado (ver documento de arquitectura)

**El reviewer senior verifica antes de aprobar:**
- Ningún archivo prohibido incluido en el diff
- Notebooks sin outputs ejecutados
- Tests presentes y pasando con cobertura ≥ 80%
- Código AI-asistido debidamente etiquetado en commits

---

## Lo que la IA no puede hacer sin aprobación senior

- Modificar tests existentes
- Cambiar la estructura de directorios del proyecto
- Añadir dependencias nuevas al proyecto (`requirements.txt`, `pyproject.toml`)
- Modificar archivos de configuración de entorno o infraestructura
- Generar queries DDL (`CREATE`, `ALTER`, `DROP`) sobre `inventory`, `monopolio` o Neo4j
- Proponer cambios en el esquema de base de datos sin revisión de impacto
- Escribir código que acceda directamente a S3 sin pasar por las funciones utilitarias de `src/utils/storage.py`
- Modificar el `.gitignore` para excluir menos archivos de los definidos en este documento
- Generar comandos `git push --force` o equivalentes
- Proponer merges directos a `main` o `develop` sin PR
- Sugerir agregar archivos de datos al repositorio bajo ningún pretexto

---

*Última actualización: 2026-06-30 — cualquier modificación a este archivo requiere revisión y aprobación del equipo senior.*
