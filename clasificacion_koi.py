#!/usr/bin/env python
# coding: utf-8

# # Clasificación de candidatos Kepler (KOI): planeta confirmado vs. falso positivo
# 
# **Trabajo de investigación CORE 302 (Universidad Adolfo Ibáñez).** Autor: Fernando José Méndez Carballo.
# 
# Este notebook entrena y evalúa tres clasificadores (Random Forest, SVM con núcleo RBF y una red neuronal multicapa) para distinguir **planetas confirmados** de **falsos positivos** en la tabla acumulativa de objetos de interés de Kepler (KOI) del NASA Exoplanet Archive. Sus resultados se comparan con las cifras publicadas de ExoMiner (Valizadegan et al., 2022); ExoMiner **no** se reentrena aquí.
# 
# **Cómo está organizado** (cada sección tiene su celda de código comentada):
# 
# 1. Configuración y librerías
# 2. Carga de datos
# 3. Exploración inicial (EDA)
# 4. Conjuntos de variables (FS1 y FS2)
# 5. Filtrado y etiquetas (Tabla 1)
# 6. Partición entrenamiento/prueba por estrella
# 7. Modelos y búsqueda de hiperparámetros
# 8. Evaluación en el conjunto de prueba (Tablas 2 a 5)
# 9. Importancia de variables (Figura 3)
# 10. Figuras y tablas finales (Figuras 1 y 2)
# 11. Exportación de resultados
# 
# **Ejecución completa:** unos 10 minutos en un computador con 2 núcleos (la búsqueda de hiperparámetros es la parte más lenta). Ejecutar con *Kernel > Restart & Run All*.
# 
# **Idea central del diseño:** se usan dos conjuntos de variables. **FS1** contiene solo parámetros físicos del tránsito y de la estrella. **FS2** agrega las banderas de falso positivo (`koi_fpflag_*`), que provienen del mismo proceso que genera la etiqueta y por eso la filtran. FS2 se usa como contraste; los resultados principales se leen con FS1.

# ## 1. Configuración

# In[1]:


# --- Librerías estándar de Python ---
import os, sys, re, warnings, platform

# --- Librerías numéricas, de datos y de gráficos ---
import numpy as np
import pandas as pd
import matplotlib

# Si el código se ejecuta como script (fuera de Jupyter), se usa un backend sin ventanas
# para que las figuras se guarden en disco sin intentar abrirse en pantalla.
if 'ipykernel' not in sys.modules:
    matplotlib.use('Agg')
import matplotlib.pyplot as plt

# --- scikit-learn: preprocesamiento, modelos, validación y métricas ---
import sklearn
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, GridSearchCV
from sklearn.inspection import permutation_importance
from sklearn.metrics import (precision_score, recall_score, f1_score, accuracy_score,
                             balanced_accuracy_score, average_precision_score, roc_auc_score,
                             confusion_matrix, precision_recall_curve, roc_curve)

warnings.filterwarnings('ignore')   # oculta avisos menores para dejar limpia la salida

# --- Reproducibilidad: una sola semilla para todo lo aleatorio ---
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# --- Carpetas de entrada y salida ---
DATOS_DIR = 'datos'          # aquí está el CSV descargado del NASA Exoplanet Archive
FIG_DIR = 'figuras'          # aquí se guardan las figuras (PNG a 300 dpi)
RES_DIR = 'resultados'       # aquí se guardan las tablas (CSV)
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(RES_DIR, exist_ok=True)

# --- Versiones usadas (se citan en la sección de métodos del paper) ---
print('Python      :', sys.version.split()[0])
print('scikit-learn:', sklearn.__version__)
print('pandas      :', pd.__version__, '| numpy:', np.__version__, '| matplotlib:', matplotlib.__version__)
print('RANDOM_STATE:', RANDOM_STATE)

# Estilo general de los gráficos
plt.rcParams.update({'figure.dpi': 100, 'axes.grid': True, 'grid.alpha': 0.3, 'font.size': 10})


# ## 2. Carga de datos
# Tabla acumulativa de KOI descargada del NASA Exoplanet Archive. Cada fila es un objeto de interés de Kepler.

# In[2]:


ARCHIVO = 'cumulative_2026.10.16_05.14.47.csv'
RUTA = os.path.join(DATOS_DIR, ARCHIVO)

# comment='#': el CSV del archivo trae líneas de comentario al inicio que empiezan con '#'
df = pd.read_csv(RUTA, comment='#')
print('df.shape =', df.shape)   # esperado: (9564, 49)

# La fecha de descarga viene en el nombre del archivo (YYYY.MM.DD_HH.MM.SS)
m = re.search(r'(\d{4})\.(\d{2})\.(\d{2})', ARCHIVO)
FECHA_DESCARGA = f'{m.group(1)}-{m.group(2)}-{m.group(3)}'
print('Fecha de descarga (según nombre del archivo):', FECHA_DESCARGA)


# ## 3. Exploración inicial (EDA), antes de filtrar

# In[3]:


# Figura A: cuántos KOI hay en cada disposición (CONFIRMED, FALSE POSITIVE, CANDIDATE)
conteo = df['koi_disposition'].value_counts()
fig, ax = plt.subplots(figsize=(6, 4))
bars = ax.bar(conteo.index, conteo.values, color='0.6', edgecolor='k')
for b, v in zip(bars, conteo.values):      # escribe el número encima de cada barra
    ax.text(b.get_x() + b.get_width()/2, v, str(v), ha='center', va='bottom')
ax.set_xlabel('Disposición (koi_disposition)'); ax.set_ylabel('Número de KOI')
ax.set_title('Figura A. Distribución de la disposición de los KOI')
plt.xticks(rotation=15)
fig.savefig(f'{FIG_DIR}/figA_disposicion.png', dpi=300, bbox_inches='tight'); plt.show()
print(conteo)


# In[4]:


# Figura B: histogramas de cuatro variables clave, separados por clase y con eje x logarítmico
vars_b = ['koi_period', 'koi_depth', 'koi_prad', 'koi_model_snr']
etiquetas = {'koi_period': 'Periodo orbital [días]', 'koi_depth': 'Profundidad del tránsito [ppm]',
             'koi_prad': 'Radio planetario [R$_\\oplus$]', 'koi_model_snr': 'SNR del modelo de tránsito'}

# Solo las dos clases con etiqueta definitiva (se excluyen los CANDIDATE)
sub = df[df['koi_disposition'].isin(['CONFIRMED', 'FALSE POSITIVE'])]
estilo = {'CONFIRMED': dict(color='tab:blue', hatch='//', alpha=0.55),
          'FALSE POSITIVE': dict(color='tab:orange', hatch='..', alpha=0.55)}

fig, axes = plt.subplots(2, 2, figsize=(10, 7))
for ax, v in zip(axes.ravel(), vars_b):
    x = sub.loc[sub[v] > 0, v]                                   # el eje log exige valores > 0
    bins = np.logspace(np.log10(x.min()), np.log10(x.max()), 40)  # 40 intervalos en escala log
    for clase, kw in estilo.items():
        ax.hist(sub.loc[(sub['koi_disposition'] == clase) & (sub[v] > 0), v], bins=bins,
                label=clase, edgecolor='k', linewidth=0.4, **kw)
    ax.set_xscale('log'); ax.set_xlabel(etiquetas[v]); ax.set_ylabel('Frecuencia')
    ax.legend(fontsize=8)
fig.suptitle('Figura B. Distribución de variables clave por clase (eje x logarítmico)')
fig.tight_layout()
fig.savefig(f'{FIG_DIR}/figB_histogramas.png', dpi=300, bbox_inches='tight'); plt.show()


# ## 4. Conjuntos de variables
# - **FS1** (12 variables): parámetros físicos del tránsito y de la estrella. Es el conjunto principal.
# - **FS2** = FS1 + las cuatro banderas de falso positivo (`koi_fpflag_nt`, `_ss`, `_co`, `_ec`). Esas banderas se derivan del mismo vetting que produce la etiqueta, así que **filtran la respuesta**; se usan solo como contraste.
# - Se excluyen siempre: `koi_score` (puntaje de un modelo previo), `koi_pdisposition` (disposición preliminar) y las columnas de incertidumbre `*_err1` y `*_err2`.

# In[5]:


FS1 = ['koi_period', 'koi_duration', 'koi_depth', 'koi_impact', 'koi_model_snr',
       'koi_prad', 'koi_teq', 'koi_insol', 'koi_steff', 'koi_slogg', 'koi_srad', 'koi_kepmag']
FLAGS = ['koi_fpflag_nt', 'koi_fpflag_ss', 'koi_fpflag_co', 'koi_fpflag_ec']
FS2 = FS1 + FLAGS

# NOTA: `koi_num_transits` no viene en esta descarga del archivo, por eso FS1 tiene 12 variables y no 13.
EXCLUIDAS = ['koi_score', 'koi_pdisposition'] + [c for c in df.columns if c.endswith(('_err1', '_err2'))]
assert not set(FS2) & set(EXCLUIDAS)    # seguridad: ninguna variable excluida entra a los modelos

# Variables muy asimétricas: se les aplica log(1+x) dentro del pipeline (ver sección 7)
LOG_COLS = ['koi_period', 'koi_depth', 'koi_prad', 'koi_insol', 'koi_model_snr']

print('FS1:', len(FS1), 'variables | FS2:', len(FS2), 'variables')
print('Excluidas siempre:', len(EXCLUIDAS), 'columnas (koi_score, koi_pdisposition, *_err1, *_err2)')


# In[6]:


# Porcentaje de valores faltantes por variable de entrada (antes de filtrar)
faltantes = (df[FS2].isna().mean() * 100).round(2).rename('% nulos').to_frame()
print(faltantes.sort_values('% nulos', ascending=False))


# In[7]:


# Apéndice: mapa de calor de correlación de Spearman entre las variables de FS1
# (Spearman mide relaciones monótonas y no depende de la escala de cada variable)
corr = df[FS1].corr(method='spearman')
fig, ax = plt.subplots(figsize=(8, 7))
im = ax.imshow(corr, cmap='coolwarm', vmin=-1, vmax=1)
ax.set_xticks(range(len(FS1))); ax.set_xticklabels(FS1, rotation=90)
ax.set_yticks(range(len(FS1))); ax.set_yticklabels(FS1); ax.grid(False)
fig.colorbar(im, label='Correlación de Spearman')
ax.set_title('Apéndice. Correlación de Spearman entre variables (FS1)')
fig.savefig(f'{FIG_DIR}/apendice_spearman.png', dpi=300, bbox_inches='tight'); plt.show()


# ## 5. Filtrado y etiquetas (Tabla 1)
# Se conservan solo los KOI con etiqueta definitiva. Los `CANDIDATE` se descartan porque todavía no son ni planeta ni falso positivo. La etiqueta es `1` para planeta confirmado y `0` para falso positivo.

# In[8]:


df = df[df['koi_disposition'].isin(['CONFIRMED', 'FALSE POSITIVE'])].reset_index(drop=True)
y = (df['koi_disposition'] == 'CONFIRMED').astype(int)   # 1 = planeta, 0 = falso positivo
groups = df['kepid']                                      # identificador de la estrella (se usa para agrupar)

n_pos, n_neg = int(y.sum()), int((1 - y).sum())
tabla1 = pd.DataFrame({
    'Clase': ['CONFIRMED (planeta, 1)', 'FALSE POSITIVE (0)', 'Total'],
    'N': [n_pos, n_neg, len(y)],
    'Proporción': [n_pos/len(y), n_neg/len(y), 1.0]})
print(tabla1.to_string(index=False))
print(f'Razón de desbalance (mayoritaria/minoritaria): {max(n_pos,n_neg)/min(n_pos,n_neg):.2f}')
print('kepid únicos:', groups.nunique(), 'de', len(df), 'KOI')   # una estrella puede tener varios KOI

# Se agrega cuántas estrellas distintas hay en cada clase y se guarda la Tabla 1
tabla1['kepid únicos'] = [df.loc[y == 1, 'kepid'].nunique(), df.loc[y == 0, 'kepid'].nunique(), groups.nunique()]
tabla1.to_csv(f'{RES_DIR}/tabla1_composicion.csv', index=False)


# In[9]:


# Diagnóstico (no modifica nada): valores faltantes por clase.
# Resultado clave: casi todos los datos faltantes están en los falsos positivos, así que "faltar" ya delata la clase.
nulos_clase = df[FS2].isna().groupby(df['koi_disposition']).mean().mul(100).round(2).T
print(nulos_clase)
print(pd.crosstab(df[FS1].isna().any(axis=1), df['koi_disposition'], margins=True))


# ## 6. Partición entrenamiento/prueba por estrella
# Una misma estrella puede tener varios KOI con las mismas propiedades estelares. Si esos KOI quedaran repartidos entre entrenamiento y prueba, el modelo vería en entrenamiento información de la prueba. Para evitarlo se parte **por estrella** (`GroupShuffleSplit`): todas las filas de una estrella van al mismo lado.

# In[10]:


# 80 % de las estrellas para entrenamiento y 20 % para prueba (una sola partición)
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
idx_train, idx_test = next(gss.split(df[FS2], y, groups=groups))
y_train, y_test = y.iloc[idx_train], y.iloc[idx_test]
groups_train, groups_test = groups.iloc[idx_train], groups.iloc[idx_test]

# Comprobación explícita: no debe haber ninguna estrella en ambos conjuntos
compartidas = set(groups_train) & set(groups_test)
print('Estrellas compartidas train/test:', compartidas, '| n =', len(compartidas))
assert len(compartidas) == 0
print(f'Entrenamiento: {len(idx_train)} KOI, {groups_train.nunique()} estrellas | '
      f'Prueba: {len(idx_test)} KOI, {groups_test.nunique()} estrellas')
print(f'Proporción de planetas  train: {y_train.mean():.3f} | test: {y_test.mean():.3f}')

# Validación cruzada interna (solo dentro del entrenamiento) para elegir hiperparámetros:
# 5 pliegues que respetan la proporción de clases y no separan una misma estrella
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


# ## 7. Modelos y búsqueda de hiperparámetros
# Cada modelo es un `Pipeline` con estos pasos: imputación por mediana, `log(1+x)` en las variables asimétricas, estandarización y clasificador. El imputador y el escalador se ajustan **solo con los datos de entrenamiento de cada pliegue**, para que nada de la prueba influya en ellos.
# 
# **Métrica de selección:** `average_precision` (PR-AUC). Con clases desbalanceadas, la exactitud puede ser alta prediciendo siempre la clase mayoritaria. La PR-AUC evalúa directamente la clase de interés (planeta) en todos los umbrales.
# 
# **Limitación:** `MLPClassifier` no admite `class_weight`, así que la red neuronal no compensa el desbalance durante el entrenamiento, a diferencia de Random Forest y SVM.

# In[11]:


def _log1p_cols(X, idx):
    """Aplica log(1+x) solo a las columnas indicadas en `idx`.
    Los valores negativos se recortan a 0 antes del logaritmo (por seguridad numérica)."""
    X = np.array(X, dtype=float, copy=True)
    X[:, idx] = np.log1p(np.clip(X[:, idx], 0, None))
    return X

def make_pipeline(features, clf):
    """Construye el pipeline común a todos los modelos:
    imputar -> log1p -> estandarizar -> clasificador."""
    idx = [features.index(c) for c in LOG_COLS]     # posición de las columnas que llevan log1p
    return Pipeline([
        ('imputer', SimpleImputer(strategy='median')),                           # rellena faltantes con la mediana
        ('log1p', FunctionTransformer(_log1p_cols, kw_args={'idx': idx})),      # reduce asimetría
        ('scaler', StandardScaler()),                                            # media 0 y desviación 1
        ('clf', clf)])                                                           # el clasificador

def modelos(features):
    """Devuelve, para cada modelo, (pipeline, rejilla de hiperparámetros).
    Los nombres 'clf__x' indican el parámetro `x` del paso 'clf' del pipeline."""
    return {
        # Referencia: predice al azar según la proporción de clases; sirve como piso de comparación.
        'Referencia': (make_pipeline(features, DummyClassifier(strategy='stratified', random_state=RANDOM_STATE)), None),
        # Random Forest con pesos de clase balanceados
        'Random Forest': (make_pipeline(features, RandomForestClassifier(class_weight='balanced', random_state=RANDOM_STATE, n_jobs=-1)),
                          {'clf__n_estimators': [200, 500, 1000], 'clf__max_depth': [10, 20, 30, None],
                           'clf__min_samples_leaf': [1, 3, 5]}),
        # SVM con núcleo radial (RBF) y pesos de clase balanceados
        'SVM': (make_pipeline(features, SVC(kernel='rbf', class_weight='balanced', random_state=RANDOM_STATE)),
                {'clf__C': [1, 10, 100, 1000, 10000], 'clf__gamma': ['scale', 0.001, 0.01, 0.1]}),
        # Red neuronal multicapa con detención temprana (usa parte del entrenamiento como validación interna)
        'Red neuronal': (make_pipeline(features, MLPClassifier(early_stopping=True, max_iter=500, random_state=RANDOM_STATE)),
                         {'clf__hidden_layer_sizes': [(32,), (64, 32), (128, 64)], 'clf__alpha': [1e-4, 1e-3, 1e-2]}),
    }


# In[12]:


import time

FEATURES = {'FS1': FS1, 'FS2': FS2}
fitted, best_params, cv_scores = {}, {}, {}     # modelos entrenados, mejores hiperparámetros y PR-AUC de la CV

# Para cada conjunto de variables y cada modelo: buscar la mejor configuración con validación cruzada
# usando SOLO el conjunto de entrenamiento, y reentrenar el mejor modelo con todo el entrenamiento.
for fs_name, feats in FEATURES.items():
    Xtr = df.iloc[idx_train][feats]
    for name, (pipe, grid) in modelos(feats).items():
        t0 = time.time()
        if grid is None:
            # La referencia no tiene hiperparámetros: solo se ajusta
            pipe.fit(Xtr, y_train); best, cvs = {}, np.nan
        else:
            gs = GridSearchCV(pipe, grid, scoring='average_precision', cv=cv, refit=True, n_jobs=-1)
            gs.fit(Xtr, y_train, groups=groups_train)   # `groups` evita separar una estrella entre pliegues
            pipe, best, cvs = gs.best_estimator_, gs.best_params_, gs.best_score_
        fitted[(name, fs_name)], best_params[(name, fs_name)], cv_scores[(name, fs_name)] = pipe, best, cvs
        print(f'{fs_name} | {name:14s} | PR-AUC CV = {cvs:.4f} | {best} | {time.time()-t0:.0f} s')


# ## 8. Evaluación en el conjunto de prueba
# Cada modelo y conjunto de variables se evalúa **una sola vez** sobre el conjunto de prueba. Los intervalos de confianza de 95 % se obtienen por *bootstrap* (1.000 remuestreos con semilla fija) para precisión, recall y F1.

# In[13]:


def scores_of(pipe, X):
    """Puntaje continuo de la clase planeta: probabilidad si el modelo la entrega,
    o distancia al hiperplano (decision_function) en caso contrario (SVM)."""
    if hasattr(pipe, 'predict_proba'):
        return pipe.predict_proba(X)[:, 1]
    return pipe.decision_function(X)

def prf(yt, yp):
    """Precisión, recall y F1 de la clase positiva (planeta), calculados a mano
    para poder repetirlos rápido en cada remuestreo del bootstrap."""
    tp = np.sum((yt == 1) & (yp == 1)); fp = np.sum((yt == 0) & (yp == 1)); fn = np.sum((yt == 1) & (yp == 0))
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2*p*r / (p + r) if p + r else 0.0
    return p, r, f

N_BOOT = 1000                      # número de remuestreos bootstrap
yt = y_test.to_numpy()
rows, test_scores, test_pred, cms = [], {}, {}, {}   # filas de resultados, puntajes, predicciones, matrices de confusión

for (name, fs_name), pipe in fitted.items():
    Xte = df.iloc[idx_test][FEATURES[fs_name]]
    s = scores_of(pipe, Xte)             # puntajes continuos (para PR-AUC, ROC-AUC y curvas)
    yp = pipe.predict(Xte)               # predicción con el umbral por defecto del modelo
    test_scores[(name, fs_name)], test_pred[(name, fs_name)] = s, yp
    tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
    cms[(name, fs_name)] = np.array([[tn, fp], [fn, tp]])

    # Bootstrap por filas del conjunto de prueba: IC 95 % de precisión, recall y F1
    rng = np.random.default_rng(RANDOM_STATE)
    boots = np.array([prf(yt[i], yp[i]) for i in (rng.integers(0, len(yt), len(yt)) for _ in range(N_BOOT))])
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)

    # Recall alcanzable al exigir precisión >= PREC_REF (el umbral se elige sobre la propia prueba)
    PREC_REF = 0.95
    pr_, rc_, _ = precision_recall_curve(yt, s)
    ok = pr_[:-1] >= PREC_REF
    rec_at_p = rc_[:-1][ok].max() if ok.any() else np.nan

    p, r, f = prf(yt, yp)
    rows.append({'Modelo': name, 'Variables': fs_name,
                 'Precisión': p, 'Precisión IC95': (lo[0], hi[0]),
                 'Recall': r, 'Recall IC95': (lo[1], hi[1]),
                 'F1': f, 'F1 IC95': (lo[2], hi[2]),
                 'Exactitud': accuracy_score(yt, yp), 'Exactitud balanceada': balanced_accuracy_score(yt, yp),
                 'Tasa FP': fp / (fp + tn),                          # falsos positivos / todos los negativos reales
                 'PR-AUC': average_precision_score(yt, s),
                 'ROC-AUC': roc_auc_score(yt, s), f'Recall@Prec>={PREC_REF}': rec_at_p,
                 'TN': tn, 'FP': fp, 'FN': fn, 'TP': tp,
                 'PR-AUC CV (train)': cv_scores[(name, fs_name)],
                 'Mejores parámetros': str(best_params[(name, fs_name)])})

results = pd.DataFrame(rows).set_index(['Modelo', 'Variables'])
pd.set_option('display.width', 250, 'display.max_columns', 40)
print(results.drop(columns=['Mejores parámetros']).round(3).to_string())


# In[14]:


# Matrices de confusión de todos los modelos: [[VN, FP], [FN, VP]]
for (name, fs_name), cm in cms.items():
    print(f'{name} / {fs_name}: [[TN={cm[0,0]}, FP={cm[0,1]}], [FN={cm[1,0]}, TP={cm[1,1]}]]')


# ### Recall a precisión fija (Tabla 3 del análisis)
# Para validar planetas nuevos se exige una precisión muy alta. Aquí se calcula el recall que cada modelo logra al fijar la precisión en 0,95 y 0,99, que es la forma en que ExoMiner reporta su desempeño. **Ojo:** el umbral se elige sobre el propio conjunto de prueba, así que estas cifras son algo optimistas.

# In[15]:


filas3 = []
for name in ['Random Forest', 'SVM', 'Red neuronal']:
    pr_, rc_, th_ = precision_recall_curve(yt, test_scores[(name, 'FS1')])
    for objetivo in [0.95, 0.99]:
        ok = pr_[:-1] >= objetivo                    # umbrales que alcanzan la precisión objetivo
        if ok.any():
            j = np.where(ok)[0][np.argmax(rc_[:-1][ok])]   # entre ellos, el de mayor recall
            filas3.append({'Modelo': name, 'Precisión objetivo': objetivo, 'Recall alcanzado': rc_[j],
                           'Umbral': th_[j], 'Precisión en ese umbral': pr_[j], 'Nota': ''})
        else:
            filas3.append({'Modelo': name, 'Precisión objetivo': objetivo, 'Recall alcanzado': 0.0,
                           'Umbral': np.nan, 'Precisión en ese umbral': np.nan, 'Nota': 'no alcanzable'})
tabla3 = pd.DataFrame(filas3)
print(tabla3.round(4).to_string(index=False))
tabla3.to_csv(f'{RES_DIR}/tabla3_recall_a_precision.csv', index=False)


# ### Comparación entre modelos con bootstrap por estrella
# Aquí se remuestrean **estrellas completas** (no filas), porque los KOI de una misma estrella no son independientes. Se estima el F1 de cada modelo y la diferencia de F1 entre pares de modelos. Si el intervalo de la diferencia contiene el 0, no se puede distinguir un modelo del otro.

# In[16]:


rng = np.random.default_rng(RANDOM_STATE)
# Una lista de arreglos: cada arreglo tiene las posiciones (en la prueba) de los KOI de una estrella
grupos = list(pd.Series(np.arange(len(yt))).groupby(groups_test.values).apply(np.array))
mods = ['Random Forest', 'SVM', 'Red neuronal']

f1_boot = {m: [] for m in mods}
for _ in range(1000):
    sorteo = rng.integers(0, len(grupos), len(grupos))           # sorteo de estrellas con reposición
    filas = np.concatenate([grupos[i] for i in sorteo])           # todas las filas de esas estrellas
    for m in mods:
        f1_boot[m].append(prf(yt[filas], test_pred[(m, 'FS1')][filas])[2])
f1_boot = {m: np.array(v) for m, v in f1_boot.items()}

filas4 = []
for m in mods:      # F1 de cada modelo con su IC 95 %
    lo, hi = np.percentile(f1_boot[m], [2.5, 97.5])
    filas4.append({'Comparación': f'F1 {m}', 'Media': f1_boot[m].mean(), 'P2.5': lo, 'P97.5': hi, 'Contiene 0': ''})
for a, b in [('Random Forest', 'SVM'), ('Random Forest', 'Red neuronal'), ('SVM', 'Red neuronal')]:
    d = f1_boot[a] - f1_boot[b]      # diferencia pareada: se usa el mismo sorteo de estrellas para ambos modelos
    lo, hi = np.percentile(d, [2.5, 97.5])
    filas4.append({'Comparación': f'{a} - {b}', 'Media': d.mean(), 'P2.5': lo, 'P97.5': hi, 'Contiene 0': 'sí' if lo <= 0 <= hi else 'no'})
tabla4 = pd.DataFrame(filas4)
print(tabla4.round(4).to_string(index=False))
tabla4.to_csv(f'{RES_DIR}/tabla4_bootstrap_estrellas.csv', index=False)


# ### Intervalo de confianza del recall a precisión fija (Tabla 5 del análisis)
# El recall a precisión 0,99 depende de un umbral muy extremo y es inestable con pocos datos. Para medir esa inestabilidad se repite el cálculo en cada remuestreo de estrellas **volviendo a elegir el umbral cada vez**.

# In[17]:


def recall_a_precision(y_true, score, objetivo):
    """Mayor recall posible entre los umbrales que alcanzan la precisión `objetivo`
    (0 si ningún umbral la alcanza)."""
    pr_, rc_, _ = precision_recall_curve(y_true, score)
    ok = pr_[:-1] >= objetivo
    return rc_[:-1][ok].max() if ok.any() else 0.0

rng = np.random.default_rng(RANDOM_STATE)
boot_rp = {(m, o): [] for m in mods for o in (0.95, 0.99)}
for _ in range(1000):
    sorteo = rng.integers(0, len(grupos), len(grupos))           # sorteo de estrellas con reposición
    filas = np.concatenate([grupos[i] for i in sorteo])
    for m in mods:
        for o in (0.95, 0.99):
            boot_rp[(m, o)].append(recall_a_precision(yt[filas], test_scores[(m, 'FS1')][filas], o))

filas5 = []
for (m, o), v in boot_rp.items():
    v = np.array(v); lo, hi = np.percentile(v, [2.5, 97.5])
    filas5.append({'Modelo': m, 'Precisión objetivo': o,
                   'Recall (prueba)': recall_a_precision(yt, test_scores[(m, 'FS1')], o),   # valor sobre la prueba completa
                   'Media bootstrap': v.mean(), 'P2.5': lo, 'P97.5': hi})
tabla5 = pd.DataFrame(filas5)
print(tabla5.round(3).to_string(index=False))
tabla5.to_csv(f'{RES_DIR}/tabla5_recall_precision_fija_ic.csv', index=False)


# ## 9. Importancia de variables (Figura 3)
# Se usa **importancia por permutación** del Random Forest con FS1 sobre el conjunto de prueba: se mezcla al azar una variable a la vez y se mide cuánto cae la PR-AUC. No se usa `feature_importances_` porque se sesga con variables continuas.

# In[18]:


_old = plt.rcParams.copy()   # se guardan los parámetros de estilo para restaurarlos al final
# Tamaño y letra pequeños: la figura se inserta en una sola columna del paper
plt.rcParams.update({'font.size': 7, 'axes.labelsize': 7, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'legend.fontsize': 5.5})

rf1 = fitted[('Random Forest', 'FS1')]
Xte1 = df.iloc[idx_test][FS1]
# 10 repeticiones por variable; se mide la caída de PR-AUC al permutarla
pi = permutation_importance(rf1, Xte1, y_test, n_repeats=10, scoring='average_precision',
                            random_state=RANDOM_STATE, n_jobs=-1)
imp = pd.DataFrame({'media': pi.importances_mean, 'std': pi.importances_std}, index=FS1).sort_values('media')
print(imp.sort_values('media', ascending=False).round(4))

fig, ax = plt.subplots(figsize=(3.1, 2.9))
ax.barh(imp.index, imp['media'], xerr=imp['std'], color='0.55', edgecolor='k', capsize=1.5)
ax.set_xlabel('Disminución de PR-AUC al permutar la variable\n(media ± desv. est., 10 repeticiones)')
fig.savefig(f'{FIG_DIR}/fig3_importancia_permutacion.png', dpi=300, bbox_inches='tight'); plt.show()
plt.rcParams.update(_old)


# ## 10. Figuras y tablas finales

# In[19]:


# Tabla 2: métricas en prueba con FS1, con IC 95 % entre corchetes
def fmt(v, ci): return f'{v:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]'
t2 = results.xs('FS1', level='Variables')
tabla2 = pd.DataFrame({
    'Precisión [IC95]': [fmt(r['Precisión'], r['Precisión IC95']) for _, r in t2.iterrows()],
    'Recall [IC95]':    [fmt(r['Recall'], r['Recall IC95']) for _, r in t2.iterrows()],
    'F1 [IC95]':        [fmt(r['F1'], r['F1 IC95']) for _, r in t2.iterrows()],
    'Exactitud bal.': t2['Exactitud balanceada'].round(3).values,
    'Tasa FP': t2['Tasa FP'].round(3).values,
    'PR-AUC': t2['PR-AUC'].round(3).values,
    'ROC-AUC': t2['ROC-AUC'].round(3).values}, index=t2.index)
tabla2.index.name = 'Modelo'
print('Tabla 2. Métricas en prueba, FS1 (clase planeta)'); print(tabla2.to_string())
tabla2.to_csv(f'{RES_DIR}/tabla2_metricas_fs1.csv')


# In[20]:


_old = plt.rcParams.copy()
plt.rcParams.update({'font.size': 7, 'axes.labelsize': 7, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'legend.fontsize': 5.5})

# Figura 1: curvas precisión-recall en la prueba (FS1), con la prevalencia como línea de base
estilos = {'Referencia': ('0.5', ':'), 'Random Forest': ('tab:blue', '-'),
           'SVM': ('tab:red', '--'), 'Red neuronal': ('tab:green', '-.')}   # color y estilo de línea por modelo
fig, ax = plt.subplots(figsize=(3.1, 2.7))
for name, (c, ls) in estilos.items():
    pr_, rc_, _ = precision_recall_curve(yt, test_scores[(name, 'FS1')])
    ax.plot(rc_, pr_, color=c, ls=ls, lw=1.2, label=f"{name} (PR-AUC = {results.loc[(name,'FS1'),'PR-AUC']:.3f})")
ax.axhline(yt.mean(), color='k', ls=(0, (1, 3)), lw=1, label=f'Prevalencia ({yt.mean():.2f})')   # un clasificador al azar
ax.set_xlabel('Recall (clase planeta)'); ax.set_ylabel('Precisión (clase planeta)')
ax.set_xlim(0, 1.01); ax.set_ylim(0, 1.02); ax.legend(loc='lower left')
fig.savefig(f'{FIG_DIR}/fig1_pr_curvas.png', dpi=300, bbox_inches='tight'); plt.show()
plt.rcParams.update(_old)


# In[21]:


_old = plt.rcParams.copy()
plt.rcParams.update({'font.size': 7, 'axes.labelsize': 7, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'legend.fontsize': 5.5})

# Figura 2: F1 de cada modelo con FS1 y con FS2 (muestra cuánto sube el F1 cuando se filtra la etiqueta)
nombres = ['Random Forest', 'SVM', 'Red neuronal']; w = 0.38; x = np.arange(len(nombres))
fig, ax = plt.subplots(figsize=(3.1, 2.5))
b1 = ax.bar(x - w/2, [results.loc[(n, 'FS1'), 'F1'] for n in nombres], w, color='0.85', edgecolor='k', hatch='//', label='FS1 (sin banderas)')
b2 = ax.bar(x + w/2, [results.loc[(n, 'FS2'), 'F1'] for n in nombres], w, color='0.35', edgecolor='k', label='FS2 (con banderas fpflag)')
for b in list(b1) + list(b2):      # valor numérico encima de cada barra
    ax.text(b.get_x() + b.get_width()/2, b.get_height(), f'{b.get_height():.2f}', ha='center', va='bottom', fontsize=6)
ax.set_xticks(x); ax.set_xticklabels(nombres); ax.set_ylim(0, 1.12)
ax.set_ylabel('F1 (clase planeta)'); ax.set_xlabel('Modelo'); ax.legend(loc='lower right')
fig.savefig(f'{FIG_DIR}/fig2_f1_fs1_vs_fs2.png', dpi=300, bbox_inches='tight'); plt.show()
plt.rcParams.update(_old)


# **Nota sobre FS2.** Las banderas `koi_fpflag_*` se derivan del mismo proceso de vetting que produce la etiqueta (`koi_disposition`), por lo tanto filtran la etiqueta. Un desempeño cercano a 1 con FS2 es esperable y no indica capacidad real de descubrimiento: es parte de lo que se muestra. Los resultados principales deben leerse con FS1.

# In[22]:


# Apéndice: matrices de confusión (FS1) y curvas ROC (FS1)
fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
for ax, name in zip(axes, estilos):
    cm = cms[(name, 'FS1')]
    ax.imshow(cm, cmap='Greys'); ax.grid(False)
    for i in range(2):
        for j in range(2):      # número dentro de cada celda de la matriz
            ax.text(j, i, cm[i, j], ha='center', va='center', color='red' if cm[i, j] > cm.max()/2 else 'k', fontsize=12)
    ax.set_xticks([0, 1]); ax.set_xticklabels(['Falso pos.', 'Planeta']); ax.set_yticks([0, 1]); ax.set_yticklabels(['Falso pos.', 'Planeta'])
    ax.set_xlabel('Predicho'); ax.set_ylabel('Real'); ax.set_title(name)
fig.suptitle('Apéndice. Matrices de confusión en prueba (FS1)')
fig.savefig(f'{FIG_DIR}/apendice_confusion.png', dpi=300, bbox_inches='tight'); plt.show()

fig, ax = plt.subplots(figsize=(5.5, 5))
for name, (c, ls) in estilos.items():
    fpr, tpr, _ = roc_curve(yt, test_scores[(name, 'FS1')])
    ax.plot(fpr, tpr, color=c, ls=ls, lw=2, label=f"{name} (AUC = {results.loc[(name,'FS1'),'ROC-AUC']:.3f})")
ax.plot([0, 1], [0, 1], color='k', lw=0.8, ls=(0, (1, 3)))      # diagonal: clasificador al azar
ax.set_xlabel('Tasa de falsos positivos'); ax.set_ylabel('Tasa de verdaderos positivos (recall)')
ax.legend(loc='lower right', fontsize=8); ax.set_title('Apéndice. Curvas ROC en prueba (FS1)')
fig.savefig(f'{FIG_DIR}/apendice_roc.png', dpi=300, bbox_inches='tight'); plt.show()


# ## 11. Exportación de resultados

# In[23]:


# Tabla completa de métricas, intervalos y mejores hiperparámetros de los 8 casos (4 modelos x 2 conjuntos)
results.to_csv(f'{RES_DIR}/resultados.csv')
print('Guardado:', f'{RES_DIR}/resultados.csv,', len(results), 'filas')


# In[24]:


# Resumen con los datos que se citan en la sección de métodos del paper
print('=== Información para Métodos ===')
print('Fecha de descarga      :', FECHA_DESCARGA)
print('Archivo                :', ARCHIVO)
print('KOI totales / filtrados:', len(df), 'KOI (CONFIRMED + FALSE POSITIVE)')
print(f'Entrenamiento          : {len(idx_train)} KOI ({groups_train.nunique()} estrellas), planetas = {y_train.mean():.3f}')
print(f'Prueba                 : {len(idx_test)} KOI ({groups_test.nunique()} estrellas), planetas = {y_test.mean():.3f}')
print('Estrellas compartidas  :', len(compartidas))
print('Python                 :', platform.python_version())
print('scikit-learn           :', sklearn.__version__)
print('Semilla (RANDOM_STATE) :', RANDOM_STATE)
print('CV interna             : StratifiedGroupKFold(5, shuffle=True) | scoring = average_precision')
print('Bootstrap              :', N_BOOT, 'remuestreos, IC 95 %')
for k, v in best_params.items():
    print('best_params', k, v)

