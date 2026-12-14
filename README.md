# Rendimiento estudiantil: clasificación de la calificación final

**Autores:** Nicolás Sierra y Juan Manuel Rojas Molina
**Curso:** Inteligencia Artificial (2026-2)

Proyecto de aprendizaje automático supervisado que predice la **calificación final** de un estudiante (`A`, `B`, `C`, `D` o `F`) a partir de variables académicas, personales y del entorno. Se comparan cuatro familias de modelos de clasificación y se analiza críticamente si el resultado es realmente una "predicción" o una fuga de información.

Todo el trabajo está en el notebook [`rendimiento_estudiantil.ipynb`](rendimiento_estudiantil.ipynb).

---

## Contenido

1. [Dataset](#dataset)
2. [Tecnologías y librerías](#tecnologías-y-librerías)
3. [Metodología](#metodología)
   - [1. ETL y análisis exploratorio](#1-etl-extracción-limpieza-y-análisis-exploratorio)
   - [2. Balanceo de clases](#2-balanceo-de-clases)
   - [3. Partición de datos](#3-partición-de-datos-8020)
   - [4. Métricas de evaluación](#4-métricas-de-evaluación)
   - [5–8. Modelos](#58-modelos)
   - [9. Comparación](#9-comparación-de-modelos)
   - [10. Análisis de sensibilidad](#10-análisis-de-sensibilidad-fuga-de-información)
4. [Resultados](#resultados)
5. [Conclusiones](#conclusiones)
6. [Cómo ejecutarlo](#cómo-ejecutarlo)

---

## Dataset

Archivo: [`student_performance_dataset.csv`](student_performance_dataset.csv) — **1000 estudiantes, 12 columnas**, sin nulos ni duplicados.

| Columna original | Nombre en español | Tipo | Descripción |
|---|---|---|---|
| `student_id` | `id_estudiante` | entero | Identificador (no se usa como predictor) |
| `gender` | `genero` | categórica | Male / Female |
| `study_time_hours` | `horas_estudio` | numérica | Horas de estudio |
| `attendance_percent` | `porcentaje_asistencia` | numérica | Asistencia a clase (%) |
| `sleep_hours` | `horas_sueno` | numérica | Horas de sueño |
| `parental_education` | `educacion_parental` | ordinal | None, High School, Bachelors, Masters, PhD |
| `internet_access` | `acceso_internet` | binaria | Yes / No |
| `extracurricular_activities` | `actividades_extracurriculares` | binaria | Yes / No |
| `part_time_job` | `trabajo_medio_tiempo` | binaria | Yes / No |
| `previous_grade` | `nota_previa` | numérica | Nota anterior (0–100) |
| `final_exam_score` | `puntaje_examen_final` | numérica | Puntaje del examen final (0–100) |
| `final_grade` | `calificacion_final` | **objetivo** | A, B, C, D, F |

Distribución de la variable objetivo (muy desbalanceada):

| Clase | Registros | % |
|---|---|---|
| A | 284 | 28.4 % |
| B | 354 | 35.4 % |
| C | 261 | 26.1 % |
| D | 89 | 8.9 % |
| F | 12 | 1.2 % |

---

## Tecnologías y librerías

| Herramienta | Uso en el proyecto |
|---|---|
| **Python 3** | Lenguaje principal |
| **Jupyter / Google Colab** | Entorno de ejecución del notebook |
| **pandas** | Carga, limpieza y transformación de datos |
| **NumPy** | Operaciones numéricas y semilla aleatoria |
| **Matplotlib** y **Seaborn** | Visualizaciones (histogramas, boxplots, mapas de calor, matrices de confusión) |
| **scikit-learn** | Modelos, pipelines, escalado, búsqueda de hiperparámetros, validación cruzada y métricas |
| **SciPy** (`randint`, `loguniform`) | Distribuciones para la búsqueda aleatoria de hiperparámetros |

Componentes de scikit-learn utilizados:

- **Modelos:** `LogisticRegression`, `SVC` (kernel RBF), `DecisionTreeClassifier`, `RandomForestClassifier`
- **Preprocesamiento:** `MinMaxScaler`, `StandardScaler`, `Pipeline`
- **Selección de modelos:** `train_test_split`, `StratifiedKFold`, `cross_validate`, `RandomizedSearchCV`
- **Métricas:** accuracy, balanced accuracy, precision/recall/F1 macro, ROC AUC macro (One-vs-Rest), matriz de confusión, `classification_report`
- **Interpretabilidad:** `feature_importances_`, `permutation_importance`, `plot_tree`, `export_text`

Se usa una sola semilla (`SEED = 42`) en todo el notebook para que los resultados sean reproducibles.

---

## Metodología

### 1. ETL: extracción, limpieza y análisis exploratorio

- **Carga cuidadosa del CSV:** se usa `keep_default_na=False` porque pandas convierte por defecto el texto `"None"` en `NaN`. En este dataset `parental_education = "None"` es una categoría real ("sin educación formal", 102 estudiantes), no un dato faltante.
- **Renombrado de columnas a español**, verificando antes que el número de columnas coincida.
- **Conversión de tipos** con `pd.to_numeric(errors='coerce')` para detectar texto escondido en columnas numéricas.
- **Limpieza de texto** (`strip` + `lower`) y unificación de equivalencias (`y/yes/sí/true/1 → yes`, `m → male`, etc.) **antes** de buscar duplicados e imputar.
- **Duplicados:** búsqueda de registros completos e IDs repetidos (0 encontrados).
- **Nulos:** las filas sin variable objetivo se eliminan (no se imputa la respuesta); el resto se imputaría con mediana (numéricas) y moda (categóricas). No hubo nulos.
- **Validación de rangos lógicos:** asistencia entre 0 y 100, sueño entre 0 y 24 h, notas entre 0 y 100, etc.
- **Outliers** detectados con el criterio IQR; **solo se reportan, no se eliminan** (menos del 1 % por variable y pueden ser estudiantes reales).
- **EDA:** estadísticas descriptivas, histogramas con KDE, boxplots, gráficos de frecuencias, mapa de correlación y boxplots de cada variable por calificación.
- **Codificación:**
  - `educacion_parental` → **ordinal explícito** (none=0 < high school=1 < bachelors=2 < masters=3 < phd=4), en lugar de `cat.codes`, que ordenaría alfabéticamente.
  - Variables binarias → 0/1.
  - `nota_ordinal` (A=4 … F=0) solo para correlaciones; **no** se usa como predictor.

### 2. Balanceo de clases

Se considera desbalance relevante si una clase tiene < 10 % de los registros o si la mayoritaria es > 3 veces la minoritaria. Aquí la razón es **29.5** (F solo tiene 1.2 %).

Decisión: **no se sobremuestrea ni se generan datos sintéticos** antes de dividir (evita fuga entre entrenamiento y prueba). En su lugar se usa `class_weight='balanced'` en todos los modelos y se priorizan métricas **macro**.

### 3. Partición de datos (80/20)

Una sola partición estratificada (`stratify=y`, `random_state=42`): **800 registros de entrenamiento y 200 de prueba**, compartida por todos los modelos para que la comparación sea justa.

Predictores (10): `horas_estudio`, `porcentaje_asistencia`, `horas_sueno`, `nota_previa`, `puntaje_examen_final`, `Cod_educacion_parental`, `Cod_acceso_internet`, `Cod_actividades_extracurriculares`, `Cod_trabajo_medio_tiempo`, `Cod_genero`.

### 4. Métricas de evaluación

Se definen funciones auxiliares reutilizables (`evaluar_modelo`, `validar_cv`, `real_vs_predicho`, `conclusion_auto`) para que todos los modelos se evalúen igual:

- Accuracy y **Balanced Accuracy**
- Precision, Recall y **F1 macro** (cada clase pesa igual)
- ROC AUC macro (One-vs-Rest)
- Matriz de confusión en conteos y normalizada por fila
- Brecha accuracy entrenamiento − prueba (diagnóstico de sobreajuste)
- **Validación cruzada estratificada de 5 folds** solo sobre el conjunto de entrenamiento
- Conclusión automática por modelo generada con los números reales

### 5–8. Modelos

| # | Modelo | Detalles |
|---|---|---|
| 5 | **Regresión logística multinomial** | Modelo base lineal e interpretable. `Pipeline` con `MinMaxScaler`. Se analizan los coeficientes por clase. |
| 6 | **SVM (kernel RBF)** | `Pipeline` con `StandardScaler`. Modelo base + `RandomizedSearchCV` sobre `C` y `gamma` (15 combinaciones). |
| 7 | **Árbol de decisión** | Árbol base + `RandomizedSearchCV` (40 combinaciones) sobre `criterion`, `max_depth`, `min_samples_split`, `min_samples_leaf`, `max_features` y `ccp_alpha` (poda). Importancia de variables y visualización del árbol. |
| 8 | **Random Forest** | Modelo base (100 árboles) + `RandomizedSearchCV` (25 combinaciones) sobre `n_estimators`, `max_depth`, `min_samples_split`, `min_samples_leaf` y `max_features`. Importancia por impureza y **por permutación**. |

Todas las búsquedas optimizan **F1 macro** con validación cruzada estratificada de 5 folds.

### 9. Comparación de modelos

Tabla y gráfico comparativo de todas las métricas en prueba y en validación cruzada.

### 10. Análisis de sensibilidad (fuga de información)

`puntaje_examen_final` es sospechosa de **target leakage**: la calificación final suele calcularse a partir del examen. Se hacen dos pruebas:

1. Reentrenar cada modelo (con sus mejores hiperparámetros) **sin** esa variable y medir la caída de rendimiento.
2. Entrenar un árbol que usa **solo** `puntaje_examen_final` y revisar los rangos del puntaje por calificación.

---

## Resultados

### Con todas las variables (conjunto de prueba, 200 registros)

| Modelo | Accuracy | Balanced Acc | F1 macro | ROC AUC macro | Brecha train-test |
|---|---|---|---|---|---|
| Random Forest ajustado | 0.990 | 0.986 | **0.951** | 1.000 | 0.010 |
| Árbol ajustado | 0.990 | 0.986 | **0.951** | 0.992 | 0.010 |
| Árbol de decisión (base) | 0.990 | 0.986 | **0.951** | 0.992 | 0.010 |
| SVM ajustado | 0.925 | 0.844 | 0.867 | 0.992 | 0.028 |
| Random Forest (base) | 0.975 | 0.790 | 0.780 | 0.999 | 0.025 |
| SVM (base) | 0.870 | 0.711 | 0.691 | 0.982 | 0.075 |
| Regresión logística | 0.765 | 0.588 | 0.589 | 0.943 | 0.025 |

Validación cruzada (5 folds, entrenamiento): los modelos de árbol ajustados alcanzan **F1 macro ≈ 0.996 ± 0.007**, coherente con la prueba.

Mejores hiperparámetros encontrados:

- **SVM:** `C ≈ 31.4`, `gamma ≈ 0.0043`
- **Árbol:** `criterion='gini'`, `max_depth=17`, `min_samples_leaf=8`, `min_samples_split=22`, `ccp_alpha=0.001`
- **Random Forest:** `n_estimators=269`, `max_depth=19`, `min_samples_leaf=3`, `min_samples_split=8`, `max_features=None`

### Sin `puntaje_examen_final`

| Modelo | F1 macro con examen | F1 macro sin examen | Caída |
|---|---|---|---|
| Regresión logística | 0.589 | 0.396 | 0.193 |
| SVM ajustado | 0.867 | 0.436 | 0.431 |
| Árbol ajustado | 0.951 | 0.358 | 0.593 |
| Random Forest ajustado | 0.951 | 0.428 | 0.523 |

### Verificación de la fuga

| Calificación | Puntaje mínimo | Puntaje máximo |
|---|---|---|
| A | 90.0 | 100.0 |
| B | 80.0 | 89.9 |
| C | 70.0 | 79.9 |
| D | 60.0 | 69.9 |
| F | 46.8 | 59.7 |

Un árbol con **solo** `puntaje_examen_final` obtiene **99 % de accuracy**: la calificación final es una regla fija de umbrales sobre el examen (≥90 → A, ≥80 → B, ≥70 → C, ≥60 → D, resto → F). **Fuga confirmada.**

---

## Conclusiones

1. **Con todas las variables**, los modelos de árbol (árbol de decisión y Random Forest ajustado) son los mejores (F1 macro 0.951). Siguiendo el criterio de parsimonia, el modelo recomendado es el **árbol de decisión ajustado**, el más simple e interpretable entre los de mejor rendimiento. La regresión logística y el SVM base se descartan por rendimiento.
2. **Ese resultado no es una predicción real:** se debe casi por completo a `puntaje_examen_final`, del que la calificación se deriva directamente con umbrales. Los árboles brillan porque representan umbrales de forma natural; los modelos lineales o de kernel suave rinden menos.
3. **Si el objetivo es automatizar la calificación** cuando ya existe el examen, bastaría una regla de umbrales sin machine learning.
4. **Si el objetivo es predecir el rendimiento antes del examen** (para intervenir a tiempo), hay que usar los modelos **sin** `puntaje_examen_final`. Su desempeño es mucho menor (F1 macro ≈ 0.36–0.44; el mejor es SVM ajustado) y es el resultado realista que debe reportarse.
5. **Advertencia:** la clase **F** tiene solo 12 registros (≈2 en prueba), así que sus métricas y el F1 macro son muy inestables; por eso la decisión se apoya también en la validación cruzada y en la Balanced Accuracy.

---

## Cómo ejecutarlo

### Opción 1: Google Colab

1. Abrir `rendimiento_estudiantil.ipynb` en [Google Colab](https://colab.research.google.com/).
2. Ejecutar las celdas en orden; en la celda de carga se pedirá subir `student_performance_dataset.csv`.

### Opción 2: Local

```bash
git clone <url-de-este-repositorio>
cd rendimiento-estudiantil
pip install -r requirements.txt
jupyter notebook rendimiento_estudiantil.ipynb
```

El CSV debe estar en la misma carpeta que el notebook.

## Estructura del repositorio

```
rendimiento-estudiantil/
├── rendimiento_estudiantil.ipynb     # Notebook con todo el análisis
├── student_performance_dataset.csv   # Dataset (1000 registros)
├── requirements.txt                  # Dependencias de Python
└── README.md
```
