"""Constantes globales del proyecto.

Centraliza magic numbers, seeds y parámetros fijos.
Ver constitution.md → Estándares de calidad → Sin magic numbers.
"""

# Reproducibilidad — siempre declarar explícitamente
RANDOM_STATE: int = 42

# Umbrales de datos
CHUNK_SIZE_ROWS: int = 50_000       # para lectura de datasets grandes
MAX_IN_MEMORY_MB: int = 500         # alerta si se supera al cargar datos

# DB connection pooling (SQLAlchemy)
DB_POOL_SIZE: int = 5
DB_MAX_OVERFLOW: int = 10
