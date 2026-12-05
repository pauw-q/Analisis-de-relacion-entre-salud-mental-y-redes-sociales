"""
smmh_utils.py
Funciones compartidas por el notebook (analisis_smmh.ipynb) y el dashboard (app_streamlit.py).

Proyecto: Análisis de la relación entre el uso de redes sociales y la salud mental
(Administración de Proyectos de TI, ESCOM-IPN). Análisis EXPLORATORIO: describe asociaciones,
no establece causalidad ni realiza diagnósticos.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

# --------------------------------------------------------------------------------------
# Configuración
# --------------------------------------------------------------------------------------
DATA_PATH = Path(__file__).resolve().parent / "data" / "smmh.csv"

# Si es True, los registros contradictorios (dicen NO usar redes pero reportan plataformas y horas)
# se excluyen del análisis principal. Cámbialo a False para conservarlos.
EXCLUIR_INCONSISTENTES = True
EDAD_MAX_PLAUSIBLE = 80          # edades mayores se marcan como inválidas (NaN)

# Variables de uso de redes sociales
USO_VARS = ["HorasUso_ord", "Frecuencia", "NumPlataformas"]

# Indicadores tipo Likert (1-5) asociados con salud mental / bienestar
INDICADORES = [
    "Distraction", "Restlessness", "Anxiety", "ConcentrationDifficulty", "SelfComparision",
    "PostSentiment", "ValidationSeeking", "Depression", "ActivityInterestVariance", "Sleeplessness",
]
# PostSentiment no tiene dirección documentada (¿1 = muy negativo o 1 = muy positivo?),
# por eso se analiza por separado y NO entra a los índices ni al clustering.
INDICADORES_CLUSTER = [i for i in INDICADORES if i != "PostSentiment"]

# Índices exploratorios (promedio de ítems, escala 1-5). Edita este diccionario para probar otras agrupaciones.
INDICES = {
    "Idx_Malestar":  ["Anxiety", "Depression", "Sleeplessness", "ActivityInterestVariance"],
    "Idx_Atencion":  ["Distraction", "Restlessness", "ConcentrationDifficulty"],
    "Idx_Social":    ["SelfComparision", "ValidationSeeking"],
}

ETIQUETAS = {
    # uso
    "HorasUso_ord": "Horas de uso diario (1=<2h, 2=2-5h, 3=>5h)",
    "Frecuencia": "Frecuencia de uso (1-5)",
    "NumPlataformas": "Número de plataformas",
    # indicadores
    "Distraction": "Distracción",
    "Restlessness": "Inquietud / desasosiego",
    "Anxiety": "Ansiedad",
    "ConcentrationDifficulty": "Dificultad de concentración",
    "SelfComparision": "Comparación social",
    "PostSentiment": "Sentimiento ante comparaciones*",
    "ValidationSeeking": "Búsqueda de validación",
    "Depression": "Depresión",
    "ActivityInterestVariance": "Variación de interés en actividades",
    "Sleeplessness": "Problemas de sueño",
    # índices
    "Idx_Malestar": "Índice de malestar emocional",
    "Idx_Atencion": "Índice de atención y desasosiego",
    "Idx_Social": "Índice de comparación y validación social",
}

ORDEN_HORAS = ["Menos de 2 h", "2 a 5 h", "Más de 5 h"]
ORDEN_EDAD = ["13-17", "18-22", "23-29", "30-39", "40+"]
PLATAFORMAS = ["Facebook", "Instagram", "YouTube", "Twitter", "Snapchat", "Discord", "Reddit", "Pinterest", "TikTok"]

_TRAD = {
    "Genero": {"Female": "Femenino", "Male": "Masculino", "Non binary": "No binario", "Trans": "Trans"},
    "EstadoCivil": {"Single": "Soltero/a", "Married": "Casado/a", "In a relationship": "En una relación", "Divorced": "Divorciado/a"},
    "Ocupacion": {"University Student": "Estudiante universitario", "School Student": "Estudiante de escuela",
                  "Salaried Worker": "Trabajador asalariado", "Retired": "Jubilado/a"},
    "Organizacion": {"University": "Universidad", "Company": "Empresa", "School": "Escuela", "Government": "Gobierno"},
    "HorasUso": {"Less than 2": "Menos de 2 h", "2 to 5": "2 a 5 h", "More than 5": "Más de 5 h"},
}


# --------------------------------------------------------------------------------------
# Carga y limpieza
# --------------------------------------------------------------------------------------
def cargar_crudo(path: Path | str = DATA_PATH) -> pd.DataFrame:
    """Lee el CSV tal cual viene (utf-8-sig elimina el BOM del encabezado)."""
    return pd.read_csv(path, encoding="utf-8-sig")


def limpiar(df_crudo: pd.DataFrame, excluir_inconsistentes: bool = EXCLUIR_INCONSISTENTES):
    """
    Limpia y prepara el dataset.

    Devuelve (df, reporte):
      df       -> DataFrame limpio con variables derivadas (índices, ordinales, dummies de plataforma)
      reporte  -> dict con los conteos para los indicadores de calidad del proyecto
    """
    df = df_crudo.copy()
    reporte = {"registros_originales": len(df), "variables_originales": df.shape[1]}

    # 1) Nombres de columna: quitar espacios (p. ej. 'Age ', 'Occupation ', 'ActivityInterest Variance')
    df.columns = [c.strip().replace(" ", "") for c in df.columns]
    df = df.rename(columns={
        "Age": "Edad", "Gender": "Genero", "RelationshipStatus": "EstadoCivil", "Occupation": "Ocupacion",
        "Organization": "Organizacion", "SocialMedia": "UsaRedes", "SocialMediaPlatforms": "Plataformas",
        "NumberofSocialMediaPlatforms": "NumPlataformas", "HoursSpent": "HorasUso", "Frequency": "Frecuencia",
    })

    # 2) Texto: quitar espacios sobrantes ('More than 5 ', 'Non binary ')
    for c in df.select_dtypes(exclude="number").columns:
        df[c] = df[c].astype(str).str.strip()

    reporte["valores_faltantes"] = int(df.isna().sum().sum())
    reporte["duplicados"] = int(df.duplicated().sum())

    # 3) Edad: corregir decimal (26.7) e invalidar valores no plausibles (91)
    reporte["edades_decimales"] = int((df["Edad"] % 1 != 0).sum())
    df["Edad"] = df["Edad"].round()
    invalida = df["Edad"] > EDAD_MAX_PLAUSIBLE
    reporte["edades_invalidas"] = int(invalida.sum())
    df.loc[invalida, "Edad"] = np.nan

    # 4) Traducir categorías (los valores originales están en inglés)
    for col, mapa in _TRAD.items():
        df[col] = df[col].map(mapa).fillna(df[col])

    # 5) Registros contradictorios: responden 'No' a usar redes pero reportan plataformas y horas
    df["Flag_NoUsaRedes"] = df["UsaRedes"].str.lower().eq("no")
    reporte["inconsistentes_no_usa_redes"] = int(df["Flag_NoUsaRedes"].sum())
    if excluir_inconsistentes:
        df = df.loc[~df["Flag_NoUsaRedes"]].copy()

    # 6) Variables derivadas
    df["HorasUso"] = pd.Categorical(df["HorasUso"], categories=ORDEN_HORAS, ordered=True)
    df["HorasUso_ord"] = df["HorasUso"].cat.codes + 1
    df["GrupoEdad"] = pd.cut(df["Edad"], bins=[12, 17, 22, 29, 39, 120], labels=ORDEN_EDAD)
    df["GeneroAgrupado"] = df["Genero"].where(df["Genero"].isin(["Femenino", "Masculino"]), "Otro (no binario/trans)")
    for p in PLATAFORMAS:
        df[f"Plat_{p}"] = df["Plataformas"].str.contains(rf"\b{p}\b", regex=True)
    for nombre, items in INDICES.items():
        df[nombre] = df[items].mean(axis=1)

    reporte["registros_validos"] = len(df)
    reporte["variables_utilizadas"] = len(USO_VARS) + len(INDICADORES) + 5  # uso + indicadores + demográficas
    return df.reset_index(drop=True), reporte


def cargar_datos(path: Path | str = DATA_PATH, excluir_inconsistentes: bool = EXCLUIR_INCONSISTENTES):
    return limpiar(cargar_crudo(path), excluir_inconsistentes)


# --------------------------------------------------------------------------------------
# Estadística
# --------------------------------------------------------------------------------------
def fdr_bh(p: np.ndarray) -> np.ndarray:
    """Corrección de Benjamini-Hochberg (controla la tasa de falsos descubrimientos)."""
    p = np.asarray(p, dtype=float)
    n = len(p)
    if n == 0:
        return p
    orden = np.argsort(p)
    ajustado = p[orden] * n / (np.arange(n) + 1)
    ajustado = np.minimum.accumulate(ajustado[::-1])[::-1]
    out = np.empty(n)
    out[orden] = np.clip(ajustado, 0, 1)
    return out


def fuerza_asociacion(r: float) -> str:
    a = abs(r)
    if a < 0.10:
        return "despreciable"
    if a < 0.30:
        return "débil"
    if a < 0.50:
        return "moderada"
    return "fuerte"


def cronbach_alpha(items: pd.DataFrame) -> float:
    items = items.dropna()
    k = items.shape[1]
    if k < 2:
        return np.nan
    return k / (k - 1) * (1 - items.var(ddof=1).sum() / items.sum(axis=1).var(ddof=1))


def spearman_tabla(df: pd.DataFrame, xs: list[str], ys: list[str]) -> pd.DataFrame:
    """Spearman para cada par (x, y) con IC95% (aprox. Fisher) y p ajustado por FDR-BH."""
    filas = []
    for x in xs:
        for y in ys:
            d = df[[x, y]].dropna()
            rho, p = stats.spearmanr(d[x], d[y])
            n = len(d)
            z, se = np.arctanh(rho), 1.06 / np.sqrt(max(n - 3, 1))   # error estándar para Spearman
            filas.append({"x": x, "y": y, "rho": rho, "p": p, "n": n,
                          "ic_inf": np.tanh(z - 1.96 * se), "ic_sup": np.tanh(z + 1.96 * se)})
    t = pd.DataFrame(filas)
    t["p_fdr"] = fdr_bh(t["p"].values)
    t["significativa"] = t["p_fdr"] < 0.05
    t["fuerza"] = t["rho"].apply(fuerza_asociacion)
    return t


def kruskal_tabla(df: pd.DataFrame, grupo: str, ys: list[str]) -> pd.DataFrame:
    """Kruskal-Wallis por grupo, con tamaño del efecto epsilon² y p ajustado (FDR-BH)."""
    filas = []
    for y in ys:
        d = df[[grupo, y]].dropna()
        muestras = [g[y].values for _, g in d.groupby(grupo, observed=True) if len(g) > 1]
        if len(muestras) < 2:
            continue
        H, p = stats.kruskal(*muestras)
        n = len(d)
        filas.append({"variable": y, "H": H, "p": p, "epsilon2": H * (n + 1) / (n ** 2 - 1), "n": n})
    t = pd.DataFrame(filas)
    if len(t):
        t["p_fdr"] = fdr_bh(t["p"].values)
    return t


def mannwhitney_tabla(df: pd.DataFrame, mascara: pd.Series, ys: list[str]) -> pd.DataFrame:
    """Compara 'mascara=True' vs 'mascara=False' con Mann-Whitney. r_rb>0 => el primer grupo puntúa más alto."""
    filas = []
    for y in ys:
        a, b = df.loc[mascara, y].dropna(), df.loc[~mascara, y].dropna()
        if len(a) < 5 or len(b) < 5:
            continue
        U, p = stats.mannwhitneyu(a, b, alternative="two-sided")
        filas.append({"variable": y, "n_si": len(a), "n_no": len(b), "media_si": a.mean(), "media_no": b.mean(),
                      "r_rb": 2 * U / (len(a) * len(b)) - 1, "p": p})
    t = pd.DataFrame(filas)
    if len(t):
        t["p_fdr"] = fdr_bh(t["p"].values)
    return t


# --------------------------------------------------------------------------------------
# Perfiles (clustering) -- implementado solo con NumPy (sin scikit-learn)
# --------------------------------------------------------------------------------------
def _dist2(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Distancias euclidianas al cuadrado entre filas de A y de B."""
    return ((A[:, None, :] - B[None, :, :]) ** 2).sum(axis=2)


def _kmeans(Z: np.ndarray, k: int, n_init: int = 20, semilla: int = 42, max_iter: int = 300) -> np.ndarray:
    """K-means con inicialización k-means++ y varios reinicios; devuelve las etiquetas de menor inercia."""
    rng = np.random.default_rng(semilla)
    mejor_inercia, mejores = np.inf, None
    for _ in range(n_init):
        centros = [Z[rng.integers(len(Z))]]
        for _ in range(1, k):
            d2 = _dist2(Z, np.array(centros)).min(axis=1)
            centros.append(Z[rng.choice(len(Z), p=d2 / d2.sum())])
        centros = np.array(centros)
        for _ in range(max_iter):
            etiquetas = _dist2(Z, centros).argmin(axis=1)
            nuevos = np.array([Z[etiquetas == j].mean(axis=0) if (etiquetas == j).any() else centros[j] for j in range(k)])
            if np.allclose(nuevos, centros):
                break
            centros = nuevos
        etiquetas = _dist2(Z, centros).argmin(axis=1)
        inercia = ((Z - centros[etiquetas]) ** 2).sum()
        if inercia < mejor_inercia:
            mejor_inercia, mejores = inercia, etiquetas
    return mejores


def _silueta(Z: np.ndarray, etiquetas: np.ndarray) -> float:
    """Coeficiente de silueta medio (1 = grupos muy separados)."""
    D = np.sqrt(_dist2(Z, Z))
    grupos = np.unique(etiquetas)
    a = np.zeros(len(Z))
    b = np.full(len(Z), np.inf)
    for c in grupos:
        m = etiquetas == c
        if m.sum() > 1:
            a[m] = D[np.ix_(m, m)].sum(axis=1) / (m.sum() - 1)
        for c2 in grupos:
            if c2 != c:
                b[m] = np.minimum(b[m], D[np.ix_(m, etiquetas == c2)].mean(axis=1))
    s = (b - a) / np.maximum(np.maximum(a, b), 1e-12)
    s[np.isin(etiquetas, [c for c in grupos if (etiquetas == c).sum() == 1])] = 0
    return float(s.mean())


def segmentar(df: pd.DataFrame, k: int = 3, cols: list[str] | None = None, semilla: int = 42):
    """
    K-means sobre indicadores estandarizados. Devuelve (df_con_perfil, info).
    Los perfiles se ordenan de menor a mayor promedio de puntuación.
    """
    cols = cols or INDICADORES_CLUSTER
    X = df[cols].dropna()
    Z = ((X - X.mean()) / X.std(ddof=0).replace(0, 1)).values

    sil = {kk: _silueta(Z, _kmeans(Z, kk, semilla=semilla)) for kk in range(2, 7)}

    etiquetas = _kmeans(Z, k, semilla=semilla)
    orden = X.assign(_c=etiquetas).groupby("_c")[cols].mean().mean(axis=1).sort_values().index
    renombrar = {viejo: nuevo for nuevo, viejo in enumerate(orden, start=1)}
    perfil = pd.Series(etiquetas, index=X.index).map(renombrar)

    # PCA por descomposición en valores singulares (Z ya está centrada)
    _, S, Vt = np.linalg.svd(Z, full_matrices=False)
    coords = Z @ Vt[:2].T
    varianza = (S ** 2 / (S ** 2).sum())[:2]

    out = df.copy()
    out["Perfil"] = perfil.map(lambda n: f"Perfil {n}" if pd.notna(n) else np.nan)
    info = {
        "silhouette": sil,
        "pca": pd.DataFrame(coords, index=X.index, columns=["PC1", "PC2"]).assign(Perfil=perfil.map(lambda n: f"Perfil {n}")),
        "varianza_explicada": varianza,
        "cols": cols,
    }
    return out, info


# --------------------------------------------------------------------------------------
# Robustez y plataformas
# --------------------------------------------------------------------------------------
def spearman_parcial(df: pd.DataFrame, x: str, y: str, controles: list[str]) -> dict:
    """
    Correlación parcial de Spearman: rangos de x e y, se elimina (OLS) el efecto de los controles
    (numéricos o categóricos -> dummies) y se correlacionan los residuos.
    """
    d = df[[x, y] + controles].dropna().copy()
    C = pd.get_dummies(d[controles], drop_first=True, dtype=float)
    C.insert(0, "const", 1.0)
    C = C.values

    def residuos(v):
        r = stats.rankdata(v)
        beta, *_ = np.linalg.lstsq(C, r, rcond=None)
        return r - C @ beta

    r = np.corrcoef(residuos(d[x].values), residuos(d[y].values))[0, 1]
    gl = len(d) - 2 - (C.shape[1] - 1)
    t = r * np.sqrt(gl / (1 - r ** 2))
    return {"x": x, "y": y, "rho_parcial": r, "p": 2 * stats.t.sf(abs(t), gl), "n": len(d)}


def spearman_parcial_tabla(df, xs, ys, controles):
    t = pd.DataFrame([spearman_parcial(df, x, y, controles) for x in xs for y in ys])
    t["p_fdr"] = fdr_bh(t["p"].values)
    return t


def plataformas_tabla(df: pd.DataFrame, ys: list[str]) -> pd.DataFrame:
    """Usuarios vs no usuarios de cada plataforma (Mann-Whitney, r_rb) con FDR global."""
    partes = []
    for p in PLATAFORMAS:
        t = mannwhitney_tabla(df, df[f"Plat_{p}"], ys)
        if len(t):
            t.insert(0, "plataforma", p)
            partes.append(t)
    t = pd.concat(partes, ignore_index=True)
    t["p_fdr"] = fdr_bh(t["p"].values)
    return t
