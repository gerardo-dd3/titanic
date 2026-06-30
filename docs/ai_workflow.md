# Guía de uso con IA generativa — titanic

<!-- INSTRUCCIÓN PARA IA: Este archivo define el protocolo de trabajo
     entre el científico de datos y las herramientas de IA generativa.
     Leerlo completo antes de iniciar cualquier sesión de desarrollo.
     No modificar sin aprobación senior. -->

> Este documento está basado en el framework **"Ten Simple Rules for AI-Assisted
> Coding in Science"** (arXiv:2510.22254) y adaptado al stack y contexto regulatorio
> de dd3tech. El objetivo es que la IA sea un acelerador controlado — no una caja negra.

---

## Principio general

La IA generativa produce **borradores**, no código de producción.
El científico de datos es el responsable final de todo lo que se commitea.
La estructura de este repositorio está diseñada para que ese rol sea ejercible:
los archivos de contexto alimentan a la IA, y las capas de revisión impiden
que código sin verificar llegue a `main`.

---

## Qué leer antes de abrir el chat con la IA

Antes de iniciar una sesión de desarrollo con IA, el científico de datos debe
haber leído y tener disponibles estos tres archivos. Son el contexto que la IA
necesita para generar código consistente con el proyecto:

| Archivo | Propósito | ¿Quién puede modificarlo? |
|---------|-----------|--------------------------|
| `docs/constitution.md` | Reglas de seguridad, stack, Git, regulación | Solo senior + aprobación del equipo |
| `docs/memory.md` | Lenguaje, versiones, patrones, nombrado, estructura | Solo senior tras ADR documentado |
| `README.md` → sección *Contrato del módulo* | Entradas, salidas, restricciones, casos límite, decisión metodológica | El DS dueño del módulo, antes de codear |

**El flujo correcto es:**

```
Leer constitution.md + memory.md
        ↓
Completar el Contrato del módulo en README.md
        ↓
Abrir el EDA (notebooks/EDA.ipynb) y responder las 4 preguntas diagnósticas
        ↓
Iniciar sesión de IA con ese contexto cargado
        ↓
Revisar, testear y etiquetar el código generado antes de commitear
```

---

## Las 10 reglas y cómo se aplican en esta estructura

### Regla 1 — Proporciona contexto explícito antes de pedir código

**Qué dice el paper:** los LLMs generan código mucho mejor cuando reciben
contexto del dominio, restricciones técnicas y ejemplos concretos antes del
prompt.

**Cómo se implementa aquí:**

Pegar al inicio de cada sesión de IA el contenido de `docs/constitution.md`
y `docs/memory.md`. Muchos IDEs (Cursor, Copilot, Claude Code) permiten
marcar archivos como "siempre incluidos en el contexto" — usar esa función.

```
# Prompt de apertura recomendado:
"Estoy trabajando en [descripción breve].
Aquí está el contexto del proyecto: [pegar constitution.md]
Aquí están las decisiones de arquitectura: [pegar memory.md]
El módulo que voy a desarrollar tiene este contrato: [pegar sección README]"
```

El campo `<!-- INSTRUCCIÓN PARA IA -->` al inicio de cada archivo de docs
cumple exactamente esta función cuando los archivos se pasan como contexto.

---

### Regla 2 — Trata el código generado como un borrador

**Qué dice el paper:** el código de IA es un punto de partida, no un
entregable. Debe ser leído línea a línea, igual que se revisaría un PR de
un colaborador junior.

**Cómo se implementa aquí:**

- Todo código generado por IA que se commitea lleva el sufijo `[AI:Claude]`,
  `[AI:Copilot]` o `[AI:Cursor]` en el mensaje de commit (ver `constitution.md`).
- El sufijo solo se usa cuando el DS leyó y validó el código — no es una
  etiqueta de "generado sin revisar".
- El reviewer senior verifica en el PR que el código etiquetado como AI-asistido
  haya sido efectivamente inspeccionado.

```
# Correcto — código revisado y entendido:
feat[AI:Claude] agregar normalización de features por segmento

# Incorrecto — nunca hacer esto:
feat[AI:Claude] (copiar y pegar sin leer)
```

---

### Regla 3 — Escribe los tests antes de pedir el código (TDD con IA)

**Qué dice el paper:** definir el comportamiento esperado antes de generar
la implementación reduce alucinaciones y hace la revisión más objetiva.

**Cómo se implementa aquí:**

La convención de testing de `constitution.md` ya es TDD:
tests escritos antes del código, nomenclatura `test_{función}_{escenario}_{resultado}`.

El flujo con IA es:

```
1. El DS escribe el test en tests/ describiendo el comportamiento esperado
2. El DS pide a la IA que implemente la función que pase ese test
3. El DS verifica que la implementación pasa: pytest --cov=src --cov-fail-under=80
4. El DS lee el código generado y lo ajusta si es necesario
5. Commit con etiqueta AI apropiada
```

Esto también reduce el riesgo de que la IA modifique tests existentes
(prohibido sin aprobación senior según `constitution.md`).

---

### Regla 4 — Documenta el propósito antes de la implementación

**Qué dice el paper:** pedir a la IA que primero escriba el docstring y
el contrato de la función, antes de la implementación, mejora la calidad
del código resultante y fuerza al DS a pensar en el diseño.

**Cómo se implementa aquí:**

El *Contrato del módulo* del `README.md` (entradas, salidas, restricciones,
casos límite, decisión metodológica) es exactamente ese paso de diseño previo.
No es decorativo — es el input que la IA necesita para generar código correcto.

Prompt recomendado:

```
"Dado este contrato de función:
- Entrada: [copiar de README → Entradas]
- Salida: [copiar de README → Salidas esperadas]
- Restricciones: [copiar de README → Restricciones clave]
- Casos límite a manejar: [copiar de README → Casos límite]

Primero escribe el docstring en Google Style. Luego implementa la función."
```

---

### Regla 5 — Mantén el control de las dependencias

**Qué dice el paper:** la IA tiende a sugerir librerías nuevas sin considerar
compatibilidad, licencias o mantenimiento. Esto crea deuda técnica silenciosa.

**Cómo se implementa aquí:**

- La IA **no puede** agregar dependencias a `requirements.txt` o `pyproject.toml`
  sin aprobación senior (regla explícita en `constitution.md`).
- Si la IA sugiere una librería nueva, el DS la registra primero como candidata
  en la **Pregunta 3** del `notebooks/EDA.ipynb`, evalúa compatibilidad con el
  stack, y escala al senior antes de instalarla.
- Las versiones se gestionan según `docs/memory.md` → Sección 1.

```
# Si la IA sugiere: "instala xgboost para esto"
# El flujo correcto es:
# 1. Documentar en EDA.ipynb → Pregunta 3 (candidatos evaluados)
# 2. Revisar compatibilidad con Python 3.14.5 y stack actual
# 3. Escalar a senior para aprobación
# 4. Solo entonces: pip install + agregar a requirements.txt con PR dedicado
```

---

### Regla 6 — No compartas datos reales con la IA

**Qué dice el paper:** pegar datos de producción en un chat de IA viola
privacidad, puede incumplir regulación y contamina el contexto del modelo.

**Cómo se implementa aquí:**

- `data/raw/`, `data/processed/` y `data/external/` están en `.gitignore` —
  nunca van al repo ni se comparten fuera del entorno aprobado.
- Los fixtures de tests son **siempre sintéticos** (`tests/fixtures/`).
- Para mostrarle a la IA la estructura de los datos, usar `df.head(0)` (solo
  columnas y tipos, sin filas) o un sample sintético generado con `faker` o
  `numpy.random`.
- Cumplimiento LFPDPPP: ante duda sobre si un dato es PII, tratar como si lo
  fuera (regla de `constitution.md`).

```python
# Correcto — mostrar estructura sin datos reales:
df.dtypes.to_dict()         # tipos
df.describe().to_dict()     # estadísticas agregadas, sin filas individuales
df.head(0)                  # columnas vacías

# Incorrecto — nunca hacer esto:
df.head(20)                 # filas con datos reales al chat de IA
df.to_csv()                 # exportar y adjuntar al chat
```

---

### Regla 7 — Verifica que el código funciona en el entorno real, no solo en el chat

**Qué dice el paper:** la IA no conoce tu entorno. El código que genera
puede pasar en su "mente" pero fallar por versiones, paths, variables de
entorno o conexiones reales.

**Cómo se implementa aquí:**

- Todo código generado por IA se corre localmente en el entorno del DS
  antes de cualquier commit.
- Las conexiones a PostgreSQL, Neo4j y S3 se mockan en tests unitarios
  (regla de `constitution.md`); los tests de integración apuntan a bases
  de prueba dedicadas, nunca a producción.
- El gate mínimo antes de commitear:

```bash
# 1. Tests pasan
pytest --cov=src --cov-fail-under=80

# 2. Sin errores de tipos
mypy src/

# 3. Sin violaciones de estilo
ruff check src/

# 4. Notebooks sin outputs
jupyter nbconvert --clear-output --inplace notebooks/*.ipynb
```

---

### Regla 8 — Registra las decisiones, no solo el código

**Qué dice el paper:** el mayor riesgo del desarrollo asistido por IA no
es el código incorrecto (los tests lo detectan) sino las decisiones
metodológicas implícitas que quedan sin documentar.

**Cómo se implementa aquí:**

Tres mecanismos de registro obligatorios:

| Dónde | Qué registrar | Formato |
|-------|---------------|---------|
| `docs/memory.md` → Sección 5 (ADR) | Decisiones de arquitectura y diseño | Tabla ADR |
| `README.md` → Decisión metodológica | Por qué este enfoque para este módulo | Bloque `# DECISIÓN:` |
| `notebooks/EDA.ipynb` → Preguntas 3 y 4 | Librerías evaluadas y referencias usadas | Tablas + bloque `# DECISIÓN:` |

Cuando la IA proponga un enfoque y el DS lo acepte, debe quedar registrado
con el motivo — no solo "la IA lo sugirió".

---

### Regla 9 — Revisa el código de IA con la misma rigurosidad que el de un junior

**Qué dice el paper:** el code review de código AI-asistido debe ser al
menos tan exhaustivo como el de código humano — y a menudo más, porque la
IA puede producir código plausible pero sutilmente incorrecto.

**Cómo se implementa aquí:**

El PR checklist de `constitution.md` aplica igual para código AI-asistido:

- [ ] Ningún archivo prohibido en el diff
- [ ] Notebooks sin outputs ejecutados
- [ ] Tests presentes y cobertura ≥ 80%
- [ ] Código AI-asistido etiquetado en commits
- [ ] Docstrings en Google Style con tipos
- [ ] Sin magic numbers (constantes en `src/constants.py`)
- [ ] Sin queries construidas por concatenación de strings
- [ ] Sin credenciales hardcodeadas
- [ ] `EXPLAIN ANALYZE` revisado para queries nuevas sobre tablas > 100k filas

El reviewer senior tiene autoridad para rechazar un PR si el código
AI-asistido no fue claramente revisado por el DS.

---

### Regla 10 — Itera con la IA, no te rindas en el primer intento

**Qué dice el paper:** los mejores resultados con IA vienen de sesiones
iterativas: pedir un borrador, dar feedback específico, refinar, volver
a revisar. Un solo prompt rara vez produce código de producción.

**Cómo se implementa aquí:**

Ciclo recomendado por módulo:

```
Iteración 1: pedir el esqueleto (firma, docstring, estructura)
     ↓ revisar que el contrato esté bien capturado
Iteración 2: pedir la implementación del happy path
     ↓ correr tests, identificar gaps
Iteración 3: pedir manejo de casos límite (los del README)
     ↓ correr tests de edge cases
Iteración 4: pedir optimización si hay problemas de rendimiento
     ↓ validar con EXPLAIN ANALYZE o profiler según aplique
Iteración 5: pedir el docstring final completo
     ↓ revisión humana final + commit con etiqueta AI
```

---

## Archivos que no deben modificarse sin aprobación senior

| Archivo | Razón | Quién puede modificarlo |
|---------|-------|------------------------|
| `docs/constitution.md` | Define las reglas de todo el equipo — un cambio no coordinado rompe la consistencia entre proyectos | Solo senior + revisión del equipo completo |
| `docs/memory.md` | Registra decisiones de arquitectura que afectan a todo el proyecto — cambios sin ADR crean inconsistencias silenciosas | Solo senior, con entrada en el ADR (Sección 5) |
| `.gitignore` | Protege contra filtración de datos y credenciales — solo puede hacerse más restrictivo, nunca más permisivo | Solo senior, y solo para agregar exclusiones |
| `src/utils/storage.py` | Punto de entrada único a S3 — modificarlo sin revisión puede romper la trazabilidad de datos | Solo senior |
| `src/utils/db.py` | Maneja connection pooling y transacciones — errores aquí afectan a todos los módulos | Solo senior |
| `src/constants.py` | Centraliza seeds y umbrales — cambios afectan reproducibilidad de todos los experimentos | DS dueño del proyecto + revisión de senior |
| `pyproject.toml` / `requirements.txt` | Cambios de dependencias pueden romper el entorno de otros — siempre en PR dedicado | DS + aprobación senior |
| `tests/conftest.py` | Fixtures compartidos — modificarlos puede invalidar toda la suite de tests | Solo senior |

**La IA no debe proponer cambios en estos archivos.** Si lo hace, señalarlo
al senior antes de proceder.

---

## Secciones indispensables de llenar en cada proyecto

Estas secciones no son opcionales. Un proyecto sin ellas no está listo
para recibir contribuciones — propias ni de la IA.

| Sección | Archivo | Cuándo llenarla | Bloqueante para... |
|---------|---------|-----------------|-------------------|
| Contrato del módulo (entradas, salidas, restricciones, casos límite, decisión metodológica) | `README.md` | Antes de escribir la primera línea de `src/` | Iniciar cualquier sesión de código con IA |
| Preguntas 1 y 2 del EDA (estructura, calidad de datos) | `notebooks/EDA.ipynb` | Al recibir los datos por primera vez | Diseñar el pipeline de features |
| Preguntas 3 y 4 del EDA (librerías, referencias) | `notebooks/EDA.ipynb` | Antes de elegir el stack del modelo | Agregar dependencias nuevas |
| Lenguaje y versiones | `docs/memory.md` → Sección 1 | Al iniciar el proyecto | Cualquier instalación de dependencias |
| Patrones de diseño | `docs/memory.md` → Sección 2 | Antes de crear el primer módulo en `src/` | Code review de PRs |
| Convenciones de nombrado | `docs/memory.md` → Sección 3 | Al iniciar el proyecto | Cualquier generación de código con IA |
| ADR inicial | `docs/memory.md` → Sección 5 | Al tomar la primera decisión arquitectónica | PRs que cambien la estructura del proyecto |
| Resumen ejecutivo del EDA | `notebooks/EDA.ipynb` → Sección 5 | Al cerrar la fase de exploración | Presentar el proyecto a stakeholders o al equipo |

---

*Última actualización: 2026-06-30*  
*Basado en: "Ten Simple Rules for AI-Assisted Coding in Science" — arXiv:2510.22254*
