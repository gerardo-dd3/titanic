"""Generador del reporte HTML final autocontenido para el proyecto Titanic.

Lee los artefactos de las etapas previas (EDA, modelado y auditoría) desde sus
JSON en ``outputs/`` y embebe TODAS las figuras PNG de ``outputs/figures/`` como
data URIs base64, produciendo un único archivo HTML autocontenido
(``outputs/titanic_report.html``) sin dependencias externas: CSS inline y todas
las imágenes incrustadas.

El reporte está organizado en siete secciones (en español): resumen ejecutivo,
EDA, ingeniería de features, modelado, auditoría, conclusiones accionables y cómo
generar el submission de Kaggle.

Ejecutar con el intérprete del repo:
    .venv/bin/python -m src.report.build_report
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

# --- Rutas (absolutas, derivadas de la raíz del repo) -----------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
FIGURES_DIR: Path = OUTPUTS_DIR / "figures"
EDA_JSON: Path = OUTPUTS_DIR / "eda_results.json"
MODEL_JSON: Path = OUTPUTS_DIR / "model_results.json"
AUDIT_JSON: Path = OUTPUTS_DIR / "audit_results.json"
REPORT_HTML: Path = OUTPUTS_DIR / "titanic_report.html"

# --- Constantes de presentación ---------------------------------------------
BEST_MODEL_HIGHLIGHT: str = "SVC"
PNG_MIME_PREFIX: str = "data:image/png;base64,"


def load_json(path: Path) -> dict:
    """Carga un archivo JSON a un diccionario.

    Args:
        path (Path): Ruta al archivo JSON.

    Returns:
        dict: Contenido deserializado del JSON.
    """
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def embed_figure(filename: str) -> str:
    """Lee un PNG de ``outputs/figures/`` y lo devuelve como data URI base64.

    Args:
        filename (str): Nombre del archivo PNG (sin ruta) dentro de figures/.

    Returns:
        str: Cadena ``data:image/png;base64,...`` lista para el atributo ``src``;
        cadena vacía si el archivo no existe.
    """
    path = FIGURES_DIR / filename
    if not path.exists():
        return ""
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"{PNG_MIME_PREFIX}{encoded}"


def figure_block(filename: str, caption: str) -> str:
    """Construye un bloque ``<figure>`` con la imagen embebida y su pie.

    Args:
        filename (str): Nombre del PNG en figures/.
        caption (str): Texto interpretativo a mostrar como pie de figura.

    Returns:
        str: Fragmento HTML del bloque de figura (vacío si la imagen falta).
    """
    src = embed_figure(filename)
    if not src:
        return ""
    return (
        '<figure class="fig">'
        f'<img src="{src}" alt="{caption}" loading="lazy">'
        f"<figcaption>{caption}</figcaption>"
        "</figure>"
    )


def pct(value: float) -> str:
    """Formatea una proporción [0,1] como porcentaje con un decimal.

    Args:
        value (float): Proporción entre 0 y 1.

    Returns:
        str: Cadena como ``"38.4%"``.
    """
    return f"{value * 100:.1f}%"


def metric_card(label: str, value: str, sub: str = "") -> str:
    """Construye una tarjeta de métrica clave.

    Args:
        label (str): Etiqueta superior de la tarjeta.
        value (str): Valor principal grande.
        sub (str): Texto secundario opcional bajo el valor.

    Returns:
        str: Fragmento HTML de la tarjeta.
    """
    sub_html = f'<div class="card-sub">{sub}</div>' if sub else ""
    return (
        '<div class="card">'
        f'<div class="card-label">{label}</div>'
        f'<div class="card-value">{value}</div>'
        f"{sub_html}"
        "</div>"
    )


def build_eda_section(eda: dict) -> str:
    """Construye la sección de EDA del reporte.

    Args:
        eda (dict): Contenido de ``eda_results.json``.

    Returns:
        str: HTML de la sección 2 (EDA).
    """
    dq = eda["data_quality"]
    target = eda["target_distribution"]

    cards = "".join(
        [
            metric_card("Filas", f"{dq['n_rows']:,}", f"{dq['n_cols']} columnas"),
            metric_card("Duplicados", "0", "filas completas"),
            metric_card(
                "Tasa de supervivencia",
                pct(target["overall_survival_rate"]),
                f"{target['counts']['1']} de {dq['n_rows']}",
            ),
            metric_card(
                "Balance de clase",
                f"{pct(target['proportions']['0'])} / "
                f"{pct(target['proportions']['1'])}",
                "no sobrevive / sobrevive",
            ),
        ]
    )

    # Tabla de nulos.
    missing_rows = "".join(
        f"<tr><td>{m['column']}</td>"
        f"<td class='num'>{m['pct_missing']:.2f}%</td></tr>"
        for m in eda["missing"]
    )
    missing_table = (
        "<table><thead><tr><th>Columna</th>"
        "<th class='num'>% nulos</th></tr></thead>"
        f"<tbody>{missing_rows}</tbody></table>"
    )

    # Tabla supervivencia por sexo y clase.
    sex = eda["survival_rates"]["Sex"]
    pclass = eda["survival_rates"]["Pclass"]
    sex_rows = "".join(
        f"<tr><td>{k}</td><td class='num'>{pct(v['survival_rate'])}</td>"
        f"<td class='num'>{v['count']}</td></tr>"
        for k, v in sex.items()
    )
    pclass_rows = "".join(
        f"<tr><td>{k}ª clase</td><td class='num'>{pct(v['survival_rate'])}</td>"
        f"<td class='num'>{v['count']}</td></tr>"
        for k, v in pclass.items()
    )

    findings = "".join(f"<li>{f}</li>" for f in eda["key_findings"])

    figures = "".join(
        [
            figure_block(
                "eda_class_balance.png",
                "Balance de clase: 62% no sobrevive vs 38% sobrevive "
                "(desbalance moderado, manejable con estratificación).",
            ),
            figure_block(
                "eda_survival_by_sex.png",
                "Sexo es el predictor más fuerte: mujeres 74.2% vs hombres 18.9%.",
            ),
            figure_block(
                "eda_survival_by_pclass.png",
                "Pclass discrimina de forma monótona: 1ª 63.0%, 2ª 47.3%, 3ª 24.2%.",
            ),
            figure_block(
                "eda_age_by_survived.png",
                "Distribución de edad por supervivencia: los niños (0-12) "
                "sobreviven más ('women and children first').",
            ),
            figure_block(
                "eda_fare_by_survived.png",
                "Fare: distribución muy sesgada a la derecha (~13% outliers); "
                "tarifas altas correlacionan con mayor supervivencia.",
            ),
            figure_block(
                "eda_correlation_heatmap.png",
                "Correlaciones numéricas: Pclass-Survived = -0.34 (la más fuerte), "
                "Fare-Survived = 0.26.",
            ),
            figure_block(
                "eda_missing_pct.png",
                "Porcentaje de nulos por columna: Cabin 77.1%, Age 19.9%, "
                "Embarked 0.2%.",
            ),
        ]
    )

    return f"""
    <section id="eda">
      <h2><span class="sec-num">2</span> Análisis exploratorio (EDA)</h2>
      <p class="lead">Dataset limpio y de tamaño moderado: 891 pasajeros, sin
      duplicados, con una clase objetivo desbalanceada de forma manejable. La señal
      predictiva se concentra en <strong>Sexo</strong> y <strong>Clase</strong>.</p>
      <div class="cards">{cards}</div>

      <h3>Calidad de datos y valores nulos</h3>
      <p>Tres columnas presentan nulos. <strong>Cabin</strong> (77%) es demasiado
      escasa para usarse fina y se reduce a la inicial de cubierta (Deck);
      <strong>Age</strong> (20%) e <strong>Embarked</strong> (0.2%) se imputan
      dentro del pipeline para evitar fuga de información.</p>
      <div class="two-col">
        {missing_table}
        <div class="callout">
          <strong>Outliers.</strong> Fare tiene ~13% de outliers (Tukey) y una
          distribución muy sesgada; se trata con escalado dentro del pipeline,
          sin recortar filas. Age casi no tiene outliers (1.5%, máx 80).
        </div>
      </div>

      <h3>Supervivencia por sexo y clase</h3>
      <div class="two-col">
        <table><thead><tr><th>Sexo</th><th class="num">Superviv.</th>
        <th class="num">n</th></tr></thead><tbody>{sex_rows}</tbody></table>
        <table><thead><tr><th>Clase</th><th class="num">Superviv.</th>
        <th class="num">n</th></tr></thead><tbody>{pclass_rows}</tbody></table>
      </div>

      <h3>Hallazgos clave</h3>
      <ul class="findings">{findings}</ul>

      <h3>Visualizaciones</h3>
      <div class="gallery">{figures}</div>
    </section>
    """


def build_features_section(eda: dict) -> str:
    """Construye la sección de ingeniería de features.

    Args:
        eda (dict): Contenido de ``eda_results.json`` (para señales de soporte).

    Returns:
        str: HTML de la sección 3 (features).
    """
    derived = [
        (
            "Title",
            "Extraído de Name vía regex; Mlle/Ms→Miss, Mme→Mrs y títulos "
            "poco frecuentes agrupados en 'Rare'.",
            "Mrs/Miss/Master sobreviven mucho; Mr muy poco.",
        ),
        (
            "FamilySize",
            "SibSp + Parch + 1 (numérica).",
            "Relación no lineal: familias de 2-4 sobreviven más que solos o "
            "familias grandes.",
        ),
        (
            "IsAlone",
            "1 si FamilySize == 1, si no 0 (categórica binaria).",
            "Viajar solo reduce la supervivencia (30% vs 51%).",
        ),
        (
            "Deck",
            "Primera letra de Cabin; 'Unknown' si es nulo.",
            "Captura la señal de Cabin (67% con cabina vs 30% sin) sin usar la "
            "categoría fina (77% nulos).",
        ),
    ]
    rows = "".join(
        f"<tr><td><code>{name}</code></td><td>{how}</td><td>{why}</td></tr>"
        for name, how, why in derived
    )

    safeguards = [
        "Transformador de derivación <strong>sin estado</strong>: no aprende "
        "estadísticos del train, solo deriva columnas (seguro ante leakage).",
        "Todo transformador con estado (imputación por mediana/moda, escalado, "
        "one-hot) se fitea <strong>dentro de cada fold</strong> de la CV, nunca "
        "sobre el dataset completo (ADR 004).",
        "<code>handle_unknown='ignore'</code> en el OneHotEncoder tolera "
        "categorías nuevas (un Title o Deck inédito en el test de Kaggle).",
        "La imputación por mediana cubre el nulo de <code>Fare</code> que aparece "
        "en el test de Kaggle: el mismo pipeline sirve train y test.",
        "Identificadores (<code>PassengerId</code>, <code>Name</code>, "
        "<code>Ticket</code>, <code>Cabin</code>) se descartan; ninguna feature "
        "deriva de <code>Survived</code>.",
    ]
    safeguard_items = "".join(f"<li>{s}</li>" for s in safeguards)

    return f"""
    <section id="features">
      <h2><span class="sec-num">3</span> Ingeniería de features</h2>
      <p class="lead">Cuatro features derivadas concentran la señal latente en las
      columnas crudas, todas computadas dentro del pipeline reproducible.</p>

      <h3>Features derivadas</h3>
      <table class="wide"><thead><tr><th>Feature</th><th>Cómo se construye</th>
      <th>Por qué importa</th></tr></thead><tbody>{rows}</tbody></table>

      <h3>Salvaguardas anti-leakage</h3>
      <div class="callout success">
        <ul class="findings">{safeguard_items}</ul>
      </div>

      <p class="note">Tras el preprocesamiento, la matriz final tiene 27 columnas
      numéricas densas (891×27 en train), sin NaN. Numéricas: Age, Fare, FamilySize.
      Categóricas (one-hot): Pclass, Sex, Embarked, Title, Deck, IsAlone.</p>
    </section>
    """


def build_model_section(model: dict) -> str:
    """Construye la sección de modelado.

    Args:
        model (dict): Contenido de ``model_results.json``.

    Returns:
        str: HTML de la sección 4 (modelado).
    """
    metrics = model["metrics_by_model"]
    best = model["best_model"]["name"]

    # Tabla comparativa.
    rows = ""
    for name, m in metrics.items():
        highlight = ' class="winner"' if name == best else ""
        badge = ' <span class="badge">ganador</span>' if name == best else ""
        rows += (
            f"<tr{highlight}><td>{name}{badge}</td>"
            f"<td class='num'>{m['f1_mean']:.4f} "
            f"<span class='std'>± {m['f1_std']:.4f}</span></td>"
            f"<td class='num'>{m['roc_auc_mean']:.4f} "
            f"<span class='std'>± {m['roc_auc_std']:.4f}</span></td>"
            f"<td class='num'>{m['accuracy_mean']:.4f} "
            f"<span class='std'>± {m['accuracy_std']:.4f}</span></td></tr>"
        )
    table = (
        "<table class='wide'><thead><tr><th>Modelo</th>"
        "<th class='num'>F1</th><th class='num'>ROC-AUC</th>"
        "<th class='num'>Accuracy</th></tr></thead>"
        f"<tbody>{rows}</tbody></table>"
    )

    bm = metrics[best]
    cards = "".join(
        [
            metric_card("F1 (CV)", f"{bm['f1_mean']:.3f}", f"± {bm['f1_std']:.3f}"),
            metric_card(
                "ROC-AUC (CV)", f"{bm['roc_auc_mean']:.3f}",
                f"± {bm['roc_auc_std']:.3f}",
            ),
            metric_card(
                "Accuracy (CV)", f"{bm['accuracy_mean']:.3f}",
                f"± {bm['accuracy_std']:.3f}",
            ),
        ]
    )

    # Top features.
    top = model["feature_importance"]["ranked"][:6]
    imp_rows = "".join(
        f"<tr><td class='num'>{i + 1}</td><td><code>{r['feature']}</code></td>"
        f"<td class='num'>{r['importance']:.4f}</td></tr>"
        for i, r in enumerate(top)
    )
    imp_table = (
        "<table><thead><tr><th class='num'>#</th><th>Feature</th>"
        "<th class='num'>Importancia</th></tr></thead>"
        f"<tbody>{imp_rows}</tbody></table>"
    )

    figures = "".join(
        [
            figure_block(
                "model_comparison.png",
                "F1 y ROC-AUC (media ± std, CV estratificada 5-fold) por modelo. "
                "Los cuatro están muy parejos.",
            ),
            figure_block(
                "model_svc_importance.png",
                "Importancia por permutación del modelo ganador (SVC): FamilySize, "
                "Age y Title_Master/Mr dominan.",
            ),
        ]
    )

    return f"""
    <section id="modelado">
      <h2><span class="sec-num">4</span> Modelado</h2>
      <p class="lead">Se compararon cuatro clasificadores con validación cruzada
      estratificada de 5 folds. El criterio de selección fue <strong>F1 medio</strong>
      (desempate por ROC-AUC), apropiado para una clase algo desbalanceada.</p>

      <h3>Comparativa de modelos</h3>
      {table}
      <p class="note">Los cuatro modelos rinden de forma muy similar (F1 entre 0.745
      y 0.776). <strong>SVC</strong> gana por margen estrecho sobre LogisticRegression
      en F1 y accuracy; nota: SVC tiene el ROC-AUC más bajo de los cuatro, así que si
      el caso de uso requiere ranking/probabilidades calibradas conviene reconsiderar
      LogReg o XGBoost.</p>

      <h3>Modelo ganador: {best}</h3>
      <div class="cards">{cards}</div>
      <h4>Features más influyentes (permutación)</h4>
      {imp_table}

      <div class="gallery">{figures}</div>
    </section>
    """


def build_audit_section(audit: dict) -> str:
    """Construye la sección de auditoría.

    Args:
        audit (dict): Contenido de ``audit_results.json``.

    Returns:
        str: HTML de la sección 5 (auditoría).
    """
    cm = audit["confusion_matrix"]
    leak = audit["leakage_check"]
    repro = audit["reproducibility_check"]

    # Matriz de confusión visual.
    cm_html = f"""
    <div class="confusion">
      <table class="cm">
        <thead><tr><th></th><th colspan="2">Predicho</th></tr>
        <tr><th></th><th>No sobrevive</th><th>Sobrevive</th></tr></thead>
        <tbody>
          <tr><th>Real: No</th>
            <td class="cm-tn">{cm['tn']}<small>VN</small></td>
            <td class="cm-fp">{cm['fp']}<small>FP</small></td></tr>
          <tr><th>Real: Sí</th>
            <td class="cm-fn">{cm['fn']}<small>FN</small></td>
            <td class="cm-tp">{cm['tp']}<small>VP</small></td></tr>
        </tbody>
      </table>
      <div class="cm-metrics">
        {metric_card("Precision", f"{cm['precision']:.3f}")}
        {metric_card("Recall", f"{cm['recall']:.3f}")}
        {metric_card("F1", f"{cm['f1']:.3f}")}
      </div>
    </div>
    """

    # Perfiles de error (sex x pclass).
    sxp = audit["error_analysis"]["sex_x_pclass"]
    label_map = {
        "female_class1": "Mujer · 1ª", "female_class2": "Mujer · 2ª",
        "female_class3": "Mujer · 3ª", "male_class1": "Hombre · 1ª",
        "male_class2": "Hombre · 2ª", "male_class3": "Hombre · 3ª",
    }
    sxp_sorted = sorted(sxp.items(), key=lambda kv: kv[1]["error_rate"], reverse=True)
    sxp_rows = "".join(
        f"<tr><td>{label_map.get(k, k)}</td>"
        f"<td class='num'>{pct(v['error_rate'])}</td>"
        f"<td class='num'>{v['n']}</td></tr>"
        for k, v in sxp_sorted
    )
    sxp_table = (
        "<table><thead><tr><th>Perfil</th><th class='num'>Error</th>"
        "<th class='num'>n</th></tr></thead>"
        f"<tbody>{sxp_rows}</tbody></table>"
    )

    error_items = "".join(
        f"<li>{e}</li>" for e in audit["error_analysis"].get("by_segment", {})
        and [
            "El error dominante es por <strong>recall</strong>: 92 falsos negativos "
            "(sobrevivientes reales marcados como muertos) vs 52 falsos positivos. "
            "El modelo es conservador al predecir supervivencia.",
            "Perfil que más falla: <strong>mujeres de 3ª clase</strong> "
            "(error 34.0%, n=144): rompen la heurística 'mujer ⇒ sobrevive'.",
            "Segundo perfil: <strong>hombres de 1ª clase</strong> (error 33.6%, "
            "n=122): rompen 'hombre ⇒ muere' y alimentan los falsos negativos.",
            "Por edad, el grupo 31-45 es el más difícil (20.8%); los niños 0-12 los "
            "más fáciles (8.7%), consistente con 'women and children first'.",
            "Por título, 'Master' (niños varones) casi nunca falla (2.5%); 'Rare' y "
            "'Miss' son los peores.",
        ]
    )

    leak_notes = "".join(f"<li>{n}</li>" for n in leak["notes"])

    figures = "".join(
        [
            figure_block(
                "audit_confusion_matrix.png",
                "Matriz de confusión out-of-fold (cross_val_predict, 5-fold) sobre "
                "las 891 filas.",
            ),
            figure_block(
                "audit_error_by_segment.png",
                "Tasa de error por segmento: el error se concentra en mujeres de 3ª "
                "y hombres de 1ª clase.",
            ),
        ]
    )

    return f"""
    <section id="auditoria">
      <h2><span class="sec-num">5</span> Auditoría</h2>
      <p class="lead">Sin problemas bloqueantes. El modelo pasa los checks de
      <strong>data leakage</strong> y <strong>reproducibilidad</strong>; el cuello
      de botella es el recall.</p>

      <h3>Matriz de confusión</h3>
      {cm_html}

      <h3>Análisis de errores</h3>
      <div class="two-col">
        <ul class="findings">{error_items}</ul>
        <div>
          <h4>Error por perfil (Sexo × Clase)</h4>
          {sxp_table}
        </div>
      </div>

      <h3>Checks de integridad</h3>
      <div class="two-col">
        <div class="callout success">
          <strong>✓ Sin data leakage.</strong> Preprocesamiento fiteado dentro de
          CV; sin features derivadas del target; sin identificadores crudos. Máx.
          |correlación| feature-target = {leak['max_abs_corr_feature_target']:.3f}.
          <ul class="findings small">{leak_notes}</ul>
        </div>
        <div class="callout success">
          <strong>✓ Reproducible.</strong> F1 re-evaluado reproduce exactamente el
          valor reportado (diff = {repro['f1_abs_diff']:.4f}, tolerancia
          ±{repro['tolerance']}). RANDOM_STATE = {repro['random_state']} centralizado
          en <code>src/constants.py</code>; sin seeds hardcodeados.
        </div>
      </div>

      <div class="gallery">{figures}</div>
    </section>
    """


def build_conclusions_section() -> str:
    """Construye la sección de conclusiones accionables.

    Returns:
        str: HTML de la sección 6 (conclusiones).
    """
    items = [
        "<strong>Qué predice la supervivencia.</strong> Sexo y Clase son los "
        "predictores dominantes, reforzados por Title (proxy de sexo+edad+estatus) "
        "y FamilySize. Un buen modelo ya captura el 80%+ de accuracy.",
        "<strong>Subir el recall.</strong> El modelo deja escapar 92 sobrevivientes "
        "reales (falsos negativos). Probar <code>SVC(class_weight='balanced')</code> "
        "o ajustar el umbral de decisión si el coste de un FN es alto.",
        "<strong>Atacar los perfiles difíciles.</strong> Mujeres de 3ª clase y "
        "hombres de 1ª clase concentran el error. Añadir una feature de interacción "
        "Sex×Pclass o de supervivencia por grupo (apellido/ticket), siempre "
        "calculada dentro del fold para no introducir leakage.",
        "<strong>Tuning de hiperparámetros.</strong> Todos los modelos usan defaults; "
        "el ranking está muy ajustado y podría cambiar con GridSearch/RandomizedSearch "
        "en CV anidada. Si interesa ranking probabilístico, XGBoost/LogReg tienen "
        "mejor ROC-AUC que SVC.",
        "<strong>Deuda técnica.</strong> <code>SVC(probability=True)</code> está "
        "deprecado en sklearn 1.9; migrar a <code>CalibratedClassifierCV</code>. "
        "<code>IsAlone</code> es redundante con FamilySize (importancia ≤ 0) y puede "
        "eliminarse.",
    ]
    li = "".join(f"<li>{i}</li>" for i in items)
    return f"""
    <section id="conclusiones">
      <h2><span class="sec-num">6</span> Conclusiones accionables</h2>
      <ul class="findings actions">{li}</ul>
    </section>
    """


def build_kaggle_section() -> str:
    """Construye la sección sobre cómo generar el submission de Kaggle.

    Returns:
        str: HTML de la sección 7 (submission de Kaggle).
    """
    cmd = (
        ".venv/bin/python -m src.models.predict \\\n"
        "    --test-csv data/raw/test.csv \\\n"
        "    --out-path outputs/submission.csv"
    )
    return f"""
    <section id="kaggle">
      <h2><span class="sec-num">7</span> Cómo generar el submission de Kaggle</h2>
      <p class="lead">El script <code>src/models/predict.py</code> carga el pipeline
      ganador, aplica el MISMO preprocesamiento al test y escribe el CSV en el formato
      exigido por Kaggle (<code>PassengerId,Survived</code>).</p>

      <pre class="code">{cmd}</pre>

      <p>Parámetros (todos opcionales, con defaults sensatos):</p>
      <ul class="findings">
        <li><code>--test-csv</code>: CSV de test con las columnas crudas del Titanic
        y sin <code>Survived</code>. Por defecto usa el train como verificación de
        humo del formato.</li>
        <li><code>--model-path</code>: artefacto <code>.joblib</code> del modelo
        (default: <code>outputs/models/best_model_svc.joblib</code>).</li>
        <li><code>--out-path</code>: ruta del CSV de salida (default:
        <code>outputs/submission.csv</code>).</li>
      </ul>
      <div class="callout">
        El pipeline serializado incluye derivación de features, imputación, escalado
        y one-hot. La imputación por mediana cubre el nulo de <code>Fare</code> del
        test de Kaggle y <code>handle_unknown='ignore'</code> tolera categorías
        nuevas, por lo que no hace falta ningún preprocesamiento manual.
      </div>
    </section>
    """


def build_summary_section(eda: dict, model: dict, audit: dict) -> str:
    """Construye el resumen ejecutivo.

    Args:
        eda (dict): Contenido de ``eda_results.json``.
        model (dict): Contenido de ``model_results.json``.
        audit (dict): Contenido de ``audit_results.json``.

    Returns:
        str: HTML de la sección 1 (resumen ejecutivo).
    """
    best = model["best_model"]
    bm = best["metrics"]
    cm = audit["confusion_matrix"]

    cards = "".join(
        [
            metric_card("Modelo ganador", best["name"], "por F1 (CV 5-fold)"),
            metric_card("F1", f"{bm['f1_mean']:.3f}", f"± {bm['f1_std']:.3f}"),
            metric_card("Accuracy", f"{bm['accuracy_mean']:.3f}",
                        f"± {bm['accuracy_std']:.3f}"),
            metric_card("ROC-AUC", f"{bm['roc_auc_mean']:.3f}",
                        f"± {bm['roc_auc_std']:.3f}"),
        ]
    )

    return f"""
    <section id="resumen">
      <h2><span class="sec-num">1</span> Resumen ejecutivo</h2>
      <div class="cards">{cards}</div>
      <p class="lead">Sobre 891 pasajeros del Titanic, la supervivencia se explica
      mejor por <strong>el sexo</strong> (mujeres 74% vs hombres 19%) y
      <strong>la clase del billete</strong> (1ª 63% vs 3ª 24%), reforzados por el
      título social derivado del nombre y el tamaño de la familia. El relato es
      claro: mujeres, niños y pasajeros de primera clase tuvieron prioridad en los
      botes.</p>
      <p>El modelo ganador, un <strong>{best['name']}</strong> con preprocesamiento
      a prueba de fugas dentro de validación cruzada, alcanza
      <strong>F1 = {bm['f1_mean']:.3f}</strong> y
      <strong>accuracy = {bm['accuracy_mean']:.1%}</strong> en CV estratificada de
      5 folds — un resultado sólido y honesto (sin data leakage, totalmente
      reproducible). Su principal limitación es el <strong>recall</strong>: tiende
      a ser conservador y deja escapar {cm['fn']} sobrevivientes reales (falsos
      negativos) frente a {cm['fp']} falsos positivos. Los casos que rompen la
      heurística — mujeres de 3ª clase que murieron y hombres de 1ª que sobrevivieron
      — son el principal margen de mejora.</p>
    </section>
    """


def build_css() -> str:
    """Devuelve el CSS inline del reporte.

    Returns:
        str: Bloque ``<style>`` con todo el CSS.
    """
    return """
    <style>
      :root{
        --ink:#1a2230; --muted:#5b6676; --line:#e3e8ef; --bg:#f6f8fb;
        --accent:#1f6feb; --accent-dark:#0b4ea2; --good:#0f9d58; --warn:#d97706;
        --tn:#d7ece0; --tp:#cfe3fb; --fp:#fde2e1; --fn:#fff0d6;
        --card:#ffffff; --radius:12px;
      }
      *{box-sizing:border-box}
      body{margin:0;color:var(--ink);background:var(--bg);
        font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,
        Arial,sans-serif;line-height:1.6;font-size:16px}
      .wrap{max-width:1040px;margin:0 auto;padding:0 24px 80px}
      header.hero{background:linear-gradient(135deg,#0b4ea2,#1f6feb);color:#fff;
        padding:56px 24px 48px;margin-bottom:8px}
      header.hero .wrap{padding-bottom:0}
      header.hero h1{margin:0 0 8px;font-size:2.1rem;letter-spacing:-.02em}
      header.hero p{margin:0;opacity:.92;font-size:1.05rem;max-width:680px}
      header.hero .meta{margin-top:18px;font-size:.85rem;opacity:.8}
      nav.toc{background:var(--card);border:1px solid var(--line);
        border-radius:var(--radius);padding:14px 18px;margin:24px 0 8px;
        display:flex;flex-wrap:wrap;gap:6px 18px}
      nav.toc a{color:var(--accent-dark);text-decoration:none;font-size:.92rem;
        font-weight:500}
      nav.toc a:hover{text-decoration:underline}
      section{background:var(--card);border:1px solid var(--line);
        border-radius:var(--radius);padding:28px 30px;margin:18px 0}
      h2{font-size:1.5rem;margin:0 0 16px;letter-spacing:-.01em;
        display:flex;align-items:center;gap:12px}
      .sec-num{display:inline-flex;align-items:center;justify-content:center;
        width:34px;height:34px;border-radius:50%;background:var(--accent);
        color:#fff;font-size:1rem;font-weight:700;flex:none}
      h3{font-size:1.15rem;margin:28px 0 12px;color:var(--ink)}
      h4{font-size:1rem;margin:20px 0 10px;color:var(--muted);
        text-transform:uppercase;letter-spacing:.04em;font-weight:700}
      p{margin:0 0 14px}
      p.lead{font-size:1.05rem;color:var(--ink)}
      p.note{font-size:.92rem;color:var(--muted)}
      code{background:#eef2f7;padding:1px 6px;border-radius:5px;
        font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
        font-size:.86em;color:var(--accent-dark)}
      pre.code{background:#0f1b2d;color:#e6edf3;padding:18px 20px;
        border-radius:10px;overflow-x:auto;font-size:.88rem;line-height:1.5;
        font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
      .cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));
        gap:14px;margin:8px 0 6px}
      .card{background:var(--bg);border:1px solid var(--line);
        border-radius:10px;padding:16px 18px}
      .card-label{font-size:.78rem;color:var(--muted);text-transform:uppercase;
        letter-spacing:.04em;font-weight:700}
      .card-value{font-size:1.7rem;font-weight:700;margin-top:4px;
        letter-spacing:-.02em}
      .card-sub{font-size:.82rem;color:var(--muted);margin-top:2px}
      table{border-collapse:collapse;width:100%;margin:8px 0 16px;
        font-size:.93rem}
      table.wide{display:block;overflow-x:auto}
      th,td{text-align:left;padding:9px 12px;border-bottom:1px solid var(--line)}
      thead th{background:var(--bg);font-size:.82rem;text-transform:uppercase;
        letter-spacing:.03em;color:var(--muted)}
      td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
      .std{color:var(--muted);font-size:.85em}
      tr.winner td{background:#eaf3ff;font-weight:600}
      .badge{display:inline-block;background:var(--good);color:#fff;
        font-size:.68rem;padding:2px 8px;border-radius:999px;
        text-transform:uppercase;letter-spacing:.04em;font-weight:700;
        vertical-align:middle}
      .two-col{display:grid;grid-template-columns:1fr 1fr;gap:24px;
        align-items:start}
      ul.findings{margin:8px 0 16px;padding-left:22px}
      ul.findings li{margin-bottom:8px}
      ul.findings.small li{font-size:.86rem;margin-bottom:5px}
      ul.findings.actions li{margin-bottom:14px}
      .callout{background:#fff8ec;border:1px solid #f3e2c0;border-left:4px solid
        var(--warn);border-radius:8px;padding:14px 18px;font-size:.93rem}
      .callout.success{background:#eef9f1;border-color:#cfe9d6;
        border-left-color:var(--good)}
      .gallery{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));
        gap:18px;margin-top:14px}
      figure.fig{margin:0;background:var(--bg);border:1px solid var(--line);
        border-radius:10px;padding:12px;overflow:hidden}
      figure.fig img{display:block;width:100%;height:auto;border-radius:6px}
      figcaption{font-size:.84rem;color:var(--muted);margin-top:10px;line-height:1.45}
      .confusion{display:flex;gap:28px;flex-wrap:wrap;align-items:center}
      table.cm{width:auto;text-align:center}
      table.cm th{text-align:center}
      table.cm td{font-size:1.5rem;font-weight:700;width:130px;height:74px;
        text-align:center;border:2px solid #fff;border-radius:8px;position:relative}
      table.cm td small{display:block;font-size:.62rem;font-weight:700;
        color:var(--muted);text-transform:uppercase;letter-spacing:.05em}
      .cm-tn{background:var(--tn)} .cm-tp{background:var(--tp)}
      .cm-fp{background:var(--fp)} .cm-fn{background:var(--fn)}
      .cm-metrics{display:flex;gap:12px;flex-wrap:wrap}
      .cm-metrics .card{min-width:110px}
      footer{text-align:center;color:var(--muted);font-size:.85rem;
        padding:30px 24px}
      @media(max-width:720px){
        .two-col{grid-template-columns:1fr}
        header.hero h1{font-size:1.6rem}
      }
    </style>
    """


def build_html(eda: dict, model: dict, audit: dict) -> str:
    """Ensambla el documento HTML completo.

    Args:
        eda (dict): Contenido de ``eda_results.json``.
        model (dict): Contenido de ``model_results.json``.
        audit (dict): Contenido de ``audit_results.json``.

    Returns:
        str: Documento HTML completo y autocontenido.
    """
    toc = (
        '<nav class="toc">'
        '<a href="#resumen">1 · Resumen</a>'
        '<a href="#eda">2 · EDA</a>'
        '<a href="#features">3 · Features</a>'
        '<a href="#modelado">4 · Modelado</a>'
        '<a href="#auditoria">5 · Auditoría</a>'
        '<a href="#conclusiones">6 · Conclusiones</a>'
        '<a href="#kaggle">7 · Kaggle</a>'
        "</nav>"
    )

    body = "".join(
        [
            build_summary_section(eda, model, audit),
            build_eda_section(eda),
            build_features_section(eda),
            build_model_section(model),
            build_audit_section(audit),
            build_conclusions_section(),
            build_kaggle_section(),
        ]
    )

    return f"""<!doctype html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Reporte Titanic — Clasificación de supervivencia</title>
{build_css()}
</head>
<body>
<header class="hero">
  <div class="wrap">
    <h1>Titanic — Predicción de supervivencia</h1>
    <p>Reporte end-to-end: análisis exploratorio, ingeniería de features,
    comparación de modelos y auditoría de un clasificador binario reproducible y
    a prueba de data leakage.</p>
    <div class="meta">891 pasajeros · 4 modelos comparados · CV estratificada
    5-fold · RANDOM_STATE = 42</div>
  </div>
</header>
<div class="wrap">
  {toc}
  {body}
</div>
<footer>
  Generado automáticamente desde outputs/*.json y outputs/figures/*.png ·
  Proyecto Titanic · Modelo ganador: {model['best_model']['name']}
</footer>
</body>
</html>"""


def main() -> None:
    """Lee los artefactos, embebe figuras y escribe el reporte HTML."""
    eda = load_json(EDA_JSON)
    model = load_json(MODEL_JSON)
    audit = load_json(AUDIT_JSON)

    html = build_html(eda, model, audit)
    REPORT_HTML.write_text(html, encoding="utf-8")

    size_kb = REPORT_HTML.stat().st_size / 1024
    n_embedded = html.count(PNG_MIME_PREFIX)
    print(f"[SAVE] Reporte HTML -> {REPORT_HTML}")
    print(f"[OK]   Tamaño: {size_kb:.1f} KB · imágenes embebidas: {n_embedded}")


if __name__ == "__main__":
    main()
