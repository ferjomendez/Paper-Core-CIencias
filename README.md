# Clasificación de candidatos Kepler: planeta confirmado vs. falso positivo

Código del trabajo de investigación del curso CORE 302 (Universidad Adolfo Ibáñez, semestre 2026-2).
Autor: Fernando José Méndez Carballo.

El trabajo compara tres clasificadores (Random Forest, SVM con núcleo RBF y una red neuronal multicapa) con las cifras publicadas de ExoMiner (Valizadegan et al., 2022) para distinguir planetas confirmados de falsos positivos entre los objetos de interés de Kepler (KOI). **ExoMiner no se reentrena aquí**: sus cifras se toman de su artículo y se comparan con las de este código, con las salvedades que se discuten en el paper (datos, entradas y protocolo de evaluación distintos).

## Qué hace el código

1. Carga la tabla acumulativa de KOI del NASA Exoplanet Archive.
2. Se queda con los KOI etiquetados como `CONFIRMED` (planeta, clase 1) o `FALSE POSITIVE` (clase 0). Los `CANDIDATE` se descartan porque no tienen etiqueta definitiva.
3. Define dos conjuntos de variables:
   - **FS1**: 12 parámetros físicos del tránsito y de la estrella. Es el conjunto principal.
   - **FS2**: FS1 más las cuatro banderas de falso positivo (`koi_fpflag_*`). Esas banderas salen del mismo proceso que genera la etiqueta, así que filtran la respuesta; se usan solo como contraste.
4. Parte los datos 80 % entrenamiento y 20 % prueba **por estrella** (`GroupShuffleSplit`), para que ninguna estrella aparezca en ambos conjuntos. El código lo comprueba explícitamente.
5. Entrena cada modelo dentro de un `Pipeline` (imputación por mediana, `log(1+x)` en variables asimétricas, estandarización, clasificador). El preprocesamiento se ajusta solo con los datos de entrenamiento.
6. Elige los hiperparámetros con búsqueda en rejilla y validación cruzada de 5 pliegues agrupada por estrella (`StratifiedGroupKFold`), usando la PR-AUC como criterio.
7. Evalúa una sola vez en el conjunto de prueba: precisión, recall, F1, exactitud balanceada, tasa de falsos positivos, PR-AUC y ROC-AUC, con intervalos de confianza de 95 % por bootstrap.
8. Compara los modelos entre sí con bootstrap por estrella y calcula el recall a precisión fija (0,95 y 0,99), con su intervalo de confianza.
9. Calcula la importancia de las variables por permutación en el Random Forest.
10. Guarda las figuras y tablas del paper.

Un clasificador de referencia (`DummyClassifier`, predice al azar según la proporción de clases) sirve de piso de comparación.

## Estructura del repositorio

```
.
├── README.md
├── requirements.txt
├── clasificacion_koi.ipynb     # notebook principal, con salidas y comentarios
├── clasificacion_koi.py        # el mismo código como script (se genera desde el notebook)
├── datos/
│   └── cumulative_2026.10.16_05.14.47.csv   # tabla KOI (descargada el 16-10-2026)
├── figuras/                    # figuras en PNG a 300 dpi
└── resultados/                 # tablas en CSV
```

## Requisitos

- Python 3.11 o 3.12.
- Las librerías de `requirements.txt` (numpy, pandas, matplotlib, scikit-learn y Jupyter).

Con otras versiones de las librerías el código puede funcionar, pero los resultados podrían cambiar en las últimas cifras decimales. Las versiones fijadas son las usadas en el paper.

## Cómo ejecutarlo

Desde la carpeta del repositorio:

```bash
# 1. Crear y activar un entorno virtual
python -m venv .venv
source .venv/bin/activate          # en Windows: .venv\Scripts\activate

# 2. Instalar las dependencias
pip install -r requirements.txt
```

Después, una de estas dos opciones:

**Opción A: notebook (recomendada, muestra tablas y gráficos).**

```bash
jupyter notebook clasificacion_koi.ipynb
```

En Jupyter, usar *Kernel > Restart & Run All*.

**Opción B: script en la terminal.**

```bash
python clasificacion_koi.py
```

El script guarda las figuras y tablas sin abrir ventanas.

**Tiempo de ejecución:** unos 10 minutos con 2 núcleos. La parte más lenta es la búsqueda de hiperparámetros.

**Importante:** el código debe ejecutarse con la carpeta del repositorio como directorio de trabajo, porque las rutas `datos/`, `figuras/` y `resultados/` son relativas.

## Resultados que genera

En `resultados/`:

| Archivo | Contenido |
|---|---|
| `tabla1_composicion.csv` | Cantidad de KOI y de estrellas por clase |
| `resultados.csv` | Todas las métricas, intervalos, matrices de confusión y mejores hiperparámetros (4 modelos x 2 conjuntos de variables) |
| `tabla2_metricas_fs1.csv` | Métricas en prueba con FS1 e IC 95 % (Tabla 2 del paper) |
| `tabla3_recall_a_precision.csv` | Recall al fijar la precisión en 0,95 y 0,99 |
| `tabla4_bootstrap_estrellas.csv` | F1 y diferencias de F1 entre modelos, con bootstrap por estrella |
| `tabla5_recall_precision_fija_ic.csv` | Recall a precisión fija con su IC 95 % (Tabla 3 del paper) |

En `figuras/`: `fig1_pr_curvas.png`, `fig2_f1_fs1_vs_fs2.png` y `fig3_importancia_permutacion.png` (las tres del paper), más `figA_disposicion.png`, `figB_histogramas.png`, `apendice_spearman.png`, `apendice_confusion.png` y `apendice_roc.png` (exploración y apéndice).

## Resultados principales (FS1, conjunto de prueba)

| Modelo | Precisión | Recall | F1 | PR-AUC |
|---|---|---|---|---|
| Referencia (azar) | 0,373 | 0,351 | 0,361 | 0,377 |
| Random Forest | 0,883 | 0,930 | 0,906 | 0,954 |
| SVM | 0,842 | 0,937 | 0,887 | 0,950 |
| Red neuronal | 0,900 | 0,901 | 0,900 | 0,956 |

Con FS2 (banderas de falso positivo) los tres modelos superan 0,98 de F1, lo que evidencia filtración de la etiqueta. Los intervalos de confianza y el análisis completo están en el paper y en `resultados/`.

## Datos

- **Fuente:** tabla acumulativa de KOI (`cumulative`) del [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/), descargada el 16 de octubre de 2026 (9.564 filas, 49 columnas). Las columnas están descritas en [esta página](https://exoplanetarchive.ipac.caltech.edu/docs/API_kepcandidate_columns.html).
- La tabla del archivo se actualiza con el tiempo. Por eso el CSV usado se incluye en el repositorio: con una descarga nueva, las cifras pueden cambiar.
- La descarga no incluye la columna `koi_num_transits`, así que FS1 queda con 12 variables.
- Para usar otro archivo, copiarlo a `datos/` y cambiar la variable `ARCHIVO` en la sección 2 del notebook.

## Decisiones de diseño y límites

- **Partición por estrella.** Una misma estrella puede tener varios KOI con las mismas propiedades estelares. Repartirlos entre entrenamiento y prueba inflaría los resultados.
- **FS2 solo como contraste.** Las banderas `koi_fpflag_*` y el puntaje `koi_score` anticipan la etiqueta. `koi_score`, `koi_pdisposition` y las columnas `*_err1` y `*_err2` se excluyen siempre.
- **La imputación por mediana oculta la señal de los faltantes.** Casi todos los datos faltantes están en falsos positivos, y la imputación los vuelve filas normales.
- **La red neuronal no usa pesos de clase.** `MLPClassifier` no admite `class_weight`.
- **Recall a precisión fija.** El umbral se elige sobre el propio conjunto de prueba, así que las cifras son algo optimistas y sus intervalos son amplios.
- **Una sola partición.** Los resultados dependen de la partición elegida (semilla 42).
- **Rejillas de hiperparámetros.** Algunos modelos eligieron un valor en el borde de su rejilla (por ejemplo, la red neuronal con FS1 eligió el tamaño más grande).
- **Comparación con ExoMiner.** Los datos (TCE frente a KOI), la proporción de planetas, las entradas y el protocolo de evaluación son distintos, por lo que las cifras no son equivalentes.

## Reproducibilidad

Todo lo aleatorio usa `RANDOM_STATE = 42`. Con las versiones de `requirements.txt` y el mismo CSV, las tablas se reproducen a esa semilla.


## Referencia

Valizadegan, H., Martinho, M. J. S., Wilkens, L. S., et al. (2022). ExoMiner: A Highly Accurate and Explainable Deep Learning Classifier That Validates 301 New Exoplanets. *The Astrophysical Journal, 926*(2), 120. https://doi.org/10.3847/1538-4357/ac4399
