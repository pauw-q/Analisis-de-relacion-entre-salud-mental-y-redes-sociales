"""
Dashboard: Uso de redes sociales y salud mental (smmh.csv)
Ejecutar desde la carpeta del proyecto:   streamlit run app_streamlit.py

Análisis EXPLORATORIO: describe asociaciones; no establece causalidad ni diagnostica.
"""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import smmh_utils as u

st.set_page_config(page_title="Redes sociales y salud mental", page_icon="📊", layout="wide")

L = u.ETIQUETAS
INDICES = list(u.INDICES)
CORTO = {"HorasUso_ord": "Horas de uso", "Frecuencia": "Frecuencia de uso", "NumPlataformas": "N.º de plataformas"}
MEDIDAS = u.INDICADORES + INDICES
N_MIN = 30   # tamaño mínimo para mostrar pruebas estadísticas
PALETA = px.colors.qualitative.Safe


# ----------------------------------------------------------------------------- datos
@st.cache_data(show_spinner=False)
def datos(excluir: bool):
    return u.cargar_datos(excluir_inconsistentes=excluir)


@st.cache_data(show_spinner=False)
def correlaciones(df: pd.DataFrame, ys: tuple):
    return u.spearman_tabla(df, u.USO_VARS, list(ys))


@st.cache_data(show_spinner=False)
def plataformas(df: pd.DataFrame):
    return u.plataformas_tabla(df, INDICES)


@st.cache_data(show_spinner=False)
def perfiles(df: pd.DataFrame, k: int):
    return u.segmentar(df, k=k)


def etiqueta_corta(c):
    return CORTO.get(c, L.get(c, c))


def fmt_p(p):
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


# ----------------------------------------------------------------------------- barra lateral
with st.sidebar:
    st.header("Filtros")
    excluir = st.toggle("Excluir registros contradictorios", value=True,
                        help="3 personas dicen NO usar redes pero reportan plataformas y horas de uso.")
    df_all, rep = datos(excluir)

    generos = sorted(df_all["Genero"].unique())
    ocup = sorted(df_all["Ocupacion"].unique())
    civil = sorted(df_all["EstadoCivil"].unique())
    f_gen = st.multiselect("Género", generos, default=generos)
    f_ocu = st.multiselect("Ocupación", ocup, default=ocup)
    f_civ = st.multiselect("Estado civil", civil, default=civil)
    e_min, e_max = int(df_all["Edad"].min()), int(df_all["Edad"].max())
    f_edad = st.slider("Edad", e_min, e_max, (e_min, e_max))
    f_hor = st.multiselect("Horas de uso diario", u.ORDEN_HORAS, default=u.ORDEN_HORAS)
    p_min, p_max = int(df_all["NumPlataformas"].min()), int(df_all["NumPlataformas"].max())
    f_np = st.slider("Número de plataformas", p_min, p_max, (p_min, p_max))
    f_plat = st.multiselect("Usa al menos una de estas plataformas", u.PLATAFORMAS, default=[],
                            help="Vacío = sin filtrar por plataforma.")
    if st.button("Restablecer filtros"):
        st.session_state.clear()
        st.rerun()

mask = (df_all["Genero"].isin(f_gen) & df_all["Ocupacion"].isin(f_ocu) & df_all["EstadoCivil"].isin(f_civ)
        & df_all["HorasUso"].isin(f_hor) & df_all["NumPlataformas"].between(*f_np))
mask &= df_all["Edad"].between(*f_edad) | (df_all["Edad"].isna() & (f_edad == (e_min, e_max)))
if f_plat:
    mask &= df_all[[f"Plat_{p}" for p in f_plat]].any(axis=1)
df = df_all.loc[mask].copy()

with st.sidebar:
    st.metric("Registros en el filtro", f"{len(df)} de {len(df_all)}")

# ----------------------------------------------------------------------------- encabezado
st.title("📊 Uso de redes sociales y salud mental")
st.caption("Administración de Proyectos de TI · ESCOM-IPN · Grupo 7AV1 · Dataset `smmh.csv`")
st.info("**Análisis exploratorio.** Muestra asociaciones estadísticas entre respuestas autoreportadas (escala 1-5). "
        "No demuestra causalidad, no es una evaluación clínica y no se generaliza a toda la población.", icon="ℹ️")

if len(df) < N_MIN:
    st.warning(f"Con los filtros actuales quedan {len(df)} registros (< {N_MIN}). "
               "Amplía los filtros para ver pruebas estadísticas estables.")
    if len(df) == 0:
        st.stop()

tab_res, tab_uso, tab_ind, tab_rel, tab_sub, tab_per, tab_dat = st.tabs(
    ["Resumen", "Muestra y uso", "Indicadores", "Relaciones", "Subgrupos", "Perfiles", "Datos y método"])

# ----------------------------------------------------------------------------- 1. Resumen
with tab_res:
    c = st.columns(6)
    c[0].metric("Registros", len(df))
    c[1].metric("Edad mediana", f"{df['Edad'].median():.0f}")
    c[2].metric("Usa > 5 h/día", f"{(df['HorasUso'] == 'Más de 5 h').mean():.0%}")
    c[3].metric("Ansiedad (media 1-5)", f"{df['Anxiety'].mean():.2f}")
    c[4].metric("Depresión (media 1-5)", f"{df['Depression'].mean():.2f}")
    c[5].metric("Problemas de sueño (media)", f"{df['Sleeplessness'].mean():.2f}")

    st.subheader("Asociaciones más fuertes con el filtro actual")
    if len(df) >= N_MIN:
        sp = correlaciones(df, tuple(u.INDICADORES + INDICES))
        top = (sp[sp["significativa"]].assign(a=lambda d: d["rho"].abs()).sort_values("a", ascending=False).head(6))
        if len(top):
            for _, r in top.iterrows():
                st.markdown(f"- **{etiqueta_corta(r.x)}** ↔ **{L[r.y]}**: ρ = {r.rho:.2f} "
                            f"(IC95 % {r.ic_inf:.2f} a {r.ic_sup:.2f}; asociación *{r.fuerza}*)")
            st.caption("ρ de Spearman; significativas tras corrección FDR-BH (p < 0.05). Asociación no implica causalidad.")
        else:
            st.write("No hay asociaciones significativas con este subconjunto.")
    else:
        st.write("Muestra insuficiente para estimar asociaciones.")

    left, right = st.columns(2)
    with left:
        medias = df.groupby("HorasUso", observed=True)[INDICES].mean().reindex(u.ORDEN_HORAS).reset_index()
        largo = medias.melt(id_vars="HorasUso", var_name="Índice", value_name="Media")
        largo["Índice"] = largo["Índice"].map(L)
        fig = px.bar(largo, x="HorasUso", y="Media", color="Índice", barmode="group", color_discrete_sequence=PALETA,
                     labels={"HorasUso": "Horas de uso diario"}, title="Índices promedio según horas de uso")
        fig.update_yaxes(range=[1, 5]).update_layout(legend=dict(orientation="h", y=-.25), margin=dict(t=50))
        st.plotly_chart(fig)
    with right:
        medias = df.groupby("Frecuencia")[INDICES].mean().reset_index().melt(id_vars="Frecuencia", var_name="Índice", value_name="Media")
        medias["Índice"] = medias["Índice"].map(L)
        fig = px.line(medias, x="Frecuencia", y="Media", color="Índice", markers=True, color_discrete_sequence=PALETA,
                      title="Índices promedio según frecuencia de uso (1-5)")
        fig.update_yaxes(range=[1, 5]).update_xaxes(dtick=1).update_layout(legend=dict(orientation="h", y=-.25), margin=dict(t=50))
        st.plotly_chart(fig)

# ----------------------------------------------------------------------------- 2. Muestra y uso
with tab_uso:
    st.subheader("Perfil de la muestra")
    a, b, c3 = st.columns(3)
    for col, var, tit in [(a, "Genero", "Género"), (b, "Ocupacion", "Ocupación"), (c3, "EstadoCivil", "Estado civil")]:
        cnt = df[var].value_counts().rename_axis(var).reset_index(name="n")
        fig = px.bar(cnt, x="n", y=var, orientation="h", text="n", title=tit, color_discrete_sequence=[PALETA[0]])
        fig.update_layout(yaxis=dict(categoryorder="total ascending", title=""), xaxis_title="Registros", margin=dict(t=50))
        col.plotly_chart(fig)
    fig = px.histogram(df.dropna(subset=["Edad"]), x="Edad", nbins=30, title="Distribución de la edad",
                       color_discrete_sequence=[PALETA[1]])
    fig.update_layout(bargap=.05, margin=dict(t=50))
    st.plotly_chart(fig)

    st.subheader("Patrones de uso")
    a, b, c3 = st.columns(3)
    h = df["HorasUso"].value_counts().reindex(u.ORDEN_HORAS).reset_index()
    h.columns = ["HorasUso", "n"]
    a.plotly_chart(px.bar(h, x="HorasUso", y="n", text="n", title="Horas de uso diario", color_discrete_sequence=[PALETA[2]]))
    f = df["Frecuencia"].value_counts().sort_index().reset_index()
    f.columns = ["Frecuencia", "n"]
    b.plotly_chart(px.bar(f, x="Frecuencia", y="n", text="n", title="Frecuencia de uso (1-5)", color_discrete_sequence=[PALETA[3]]))
    n = df["NumPlataformas"].value_counts().sort_index().reset_index()
    n.columns = ["NumPlataformas", "n"]
    c3.plotly_chart(px.bar(n, x="NumPlataformas", y="n", text="n", title="Número de plataformas", color_discrete_sequence=[PALETA[4]]))

    pop = pd.DataFrame({"Plataforma": u.PLATAFORMAS, "% de usuarios": [df[f"Plat_{p}"].mean() * 100 for p in u.PLATAFORMAS]})
    fig = px.bar(pop.sort_values("% de usuarios"), x="% de usuarios", y="Plataforma", orientation="h",
                 text=pop.sort_values("% de usuarios")["% de usuarios"].round(0).astype(int).astype(str) + "%",
                 title="Plataformas utilizadas", color_discrete_sequence=[PALETA[0]])
    fig.update_layout(xaxis_range=[0, 105], margin=dict(t=50))
    st.plotly_chart(fig)

# ----------------------------------------------------------------------------- 3. Indicadores
with tab_ind:
    st.subheader("Distribución de respuestas por indicador")
    orden = df[u.INDICADORES].mean().sort_values().index
    dist = pd.DataFrame({c: df[c].value_counts(normalize=True).reindex(range(1, 6), fill_value=0) * 100 for c in orden}).T
    fig = go.Figure()
    colores = ["#2c7bb6", "#abd9e9", "#ffffbf", "#fdae61", "#d7191c"]
    for nivel, color in zip(range(1, 6), colores):
        fig.add_bar(y=[L[c] for c in dist.index], x=dist[nivel], name=f"Nivel {nivel}", orientation="h", marker_color=color,
                    hovertemplate="%{y}<br>Nivel " + str(nivel) + ": %{x:.1f}%<extra></extra>")
    fig.update_layout(barmode="stack", xaxis_title="% de respuestas", height=460, margin=dict(t=30),
                      legend=dict(orientation="h", y=-.15))
    st.plotly_chart(fig)
    st.caption("1 = nunca / nada … 5 = muy frecuente. *Sentimiento ante comparaciones: la dirección de la escala no está documentada.")

    resumen = pd.DataFrame({"Indicador": [L[c] for c in u.INDICADORES],
                            "Media": df[u.INDICADORES].mean().round(2).values,
                            "Mediana": df[u.INDICADORES].median().values,
                            "Desv. est.": df[u.INDICADORES].std().round(2).values,
                            "% nivel 4-5": (df[u.INDICADORES].ge(4).mean() * 100).round(1).values})
    st.dataframe(resumen.sort_values("Media", ascending=False), hide_index=True)

    st.subheader("Correlación entre indicadores (Spearman)")
    corr = df[u.INDICADORES].corr("spearman")
    nombres = [L[c] for c in corr.columns]
    fig = px.imshow(corr.values, x=nombres, y=nombres, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto")
    fig.update_layout(height=560, margin=dict(t=20))
    st.plotly_chart(fig)

# ----------------------------------------------------------------------------- 4. Relaciones
with tab_rel:
    if len(df) < N_MIN:
        st.warning("Muestra insuficiente para estimar relaciones. Amplía los filtros.")
    else:
        st.subheader("Uso de redes × indicadores")
        sp = correlaciones(df, tuple(MEDIDAS))
        rho = sp.pivot(index="y", columns="x", values="rho").loc[MEDIDAS, u.USO_VARS]
        sig = sp.pivot(index="y", columns="x", values="significativa").loc[MEDIDAS, u.USO_VARS]
        texto = rho.round(2).astype(str) + sig.map(lambda s: " *" if s else "")
        fig = go.Figure(go.Heatmap(z=rho.values, x=[CORTO[c] for c in rho.columns], y=[L[i] for i in rho.index],
                                   text=texto.values, texttemplate="%{text}", colorscale="RdBu_r", zmin=-.8, zmax=.8,
                                   colorbar=dict(title="ρ")))
        fig.update_layout(height=560, margin=dict(t=20), yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig)
        st.caption("ρ de Spearman. * = significativa con p ajustado (FDR-BH) < 0.05. |ρ|: <0.10 despreciable · 0.10-0.29 débil · "
                   "0.30-0.49 moderada · ≥0.50 fuerte. Varios ítems (distracción, inquietud, comparación, validación) hablan del propio "
                   "uso de redes, por lo que parte de la relación puede ser “por construcción”.")

        st.subheader("Explorador de relaciones")
        c1, c2, c3 = st.columns([1, 1, 1])
        x = c1.selectbox("Medida de uso", u.USO_VARS, format_func=lambda v: CORTO[v])
        y = c2.selectbox("Indicador", MEDIDAS, index=MEDIDAS.index("Idx_Malestar"), format_func=lambda v: L[v])
        controlar = c3.checkbox("Controlar por edad y género", help="Correlación parcial de Spearman")

        d = df[[x, y, "Edad", "GeneroAgrupado"]].dropna()
        if d[x].nunique() < 2 or d[y].nunique() < 2:
            st.warning("Con el filtro actual una de las variables es constante.")
        else:
            fila = u.spearman_tabla(d, [x], [y]).iloc[0]
            m = st.columns(4)
            m[0].metric("ρ de Spearman", f"{fila.rho:.2f}", fila.fuerza, delta_color="off")
            m[1].metric("IC 95 %", f"{fila.ic_inf:.2f} a {fila.ic_sup:.2f}")
            m[2].metric("Valor p", fmt_p(fila.p))
            if controlar:
                par = u.spearman_parcial(d, x, y, ["Edad", "GeneroAgrupado"])
                m[3].metric("ρ parcial (edad y género)", f"{par['rho_parcial']:.2f}", f"p {fmt_p(par['p'])}", delta_color="off")
            else:
                m[3].metric("n", int(fila.n))

            d = d.assign(nivel=d[x].astype(int).astype(str))
            orden_n = sorted(d["nivel"].unique(), key=int)
            fig = px.box(d, x="nivel", y=y, category_orders={"nivel": orden_n}, points=False, color_discrete_sequence=[PALETA[0]],
                         labels={"nivel": CORTO[x] + (" (1=<2h, 2=2-5h, 3=>5h)" if x == "HorasUso_ord" else ""), y: L[y]})
            medias = d.groupby("nivel")[y].mean().reindex(orden_n)
            fig.add_scatter(x=medias.index, y=medias.values, mode="lines+markers", name="Media",
                            line=dict(color="crimson"), marker=dict(symbol="diamond", size=9))
            fig.update_layout(height=430, margin=dict(t=20))
            st.plotly_chart(fig)

        st.subheader("Plataformas: usuarios vs. no usuarios")
        pt = plataformas(df)
        if len(pt):
            r_rb = pt.pivot(index="plataforma", columns="variable", values="r_rb").reindex(index=u.PLATAFORMAS, columns=INDICES)
            sg = pt.pivot(index="plataforma", columns="variable", values="p_fdr").reindex(index=u.PLATAFORMAS, columns=INDICES).lt(.05)
            texto = r_rb.round(2).astype(str).where(r_rb.notna(), "n/d") + sg.map(lambda s: " *" if s else "")
            fig = go.Figure(go.Heatmap(z=r_rb.values, x=[L[c].replace("Índice de ", "").capitalize() for c in INDICES], y=r_rb.index,
                                       text=texto.values, texttemplate="%{text}", colorscale="RdBu_r", zmin=-.4, zmax=.4,
                                       colorbar=dict(title="r_rb")))
            fig.update_layout(height=430, margin=dict(t=20), yaxis=dict(autorange="reversed"))
            st.plotly_chart(fig)
            st.caption("r rank-biserial (+ = quienes usan la plataforma puntúan más alto). * p ajustado < 0.05. "
                       "No es un “efecto de la plataforma”: está mezclado con edad y número de plataformas.")
        else:
            st.write("Muestra insuficiente por plataforma con este filtro.")

# ----------------------------------------------------------------------------- 5. Subgrupos
with tab_sub:
    GRUPOS = {"Género": "GeneroAgrupado", "Ocupación": "Ocupacion", "Grupo de edad": "GrupoEdad", "Estado civil": "EstadoCivil",
              "Horas de uso": "HorasUso", "Frecuencia de uso": "Frecuencia", "N.º de plataformas": "NumPlataformas"}
    c1, c2 = st.columns(2)
    g_nombre = c1.selectbox("Comparar por", list(GRUPOS))
    medida = c2.selectbox("Medida", MEDIDAS, index=MEDIDAS.index("Idx_Malestar"), format_func=lambda v: L[v], key="medida_sub")
    g = GRUPOS[g_nombre]

    d = df[[g, medida]].dropna()
    resumen = d.groupby(g, observed=True)[medida].agg(["mean", "sem", "count"]).reset_index()
    resumen = resumen[resumen["count"] > 0]
    resumen["ic"] = 1.96 * resumen["sem"].fillna(0)
    resumen["etiqueta"] = resumen[g].astype(str) + "  (n=" + resumen["count"].astype(str) + ")"
    fig = px.bar(resumen, x="etiqueta", y="mean", error_y="ic", color_discrete_sequence=[PALETA[0]],
                 labels={"etiqueta": g_nombre, "mean": f"Media de {L[medida].lower()}"})
    fig.update_yaxes(range=[1, 5]).update_layout(height=430, margin=dict(t=20))
    st.plotly_chart(fig)
    st.caption("Barras de error = IC 95 % de la media. Grupos con n pequeño tienen intervalos muy amplios.")

    if resumen[g].nunique() >= 2 and len(d) >= N_MIN:
        kw = u.kruskal_tabla(d, g, [medida])
        if len(kw):
            r = kw.iloc[0]
            tam = "despreciable" if r.epsilon2 < .01 else "pequeño" if r.epsilon2 < .06 else "mediano" if r.epsilon2 < .14 else "grande"
            st.markdown(f"**Kruskal-Wallis:** H = {r.H:.1f}, p = {fmt_p(r.p)}, ε² = {r.epsilon2:.3f} (efecto {tam}).")
    st.caption("Con muestras grandes diferencias pequeñas pueden ser significativas: interpreta siempre el tamaño del efecto.")

# ----------------------------------------------------------------------------- 6. Perfiles
with tab_per:
    st.subheader("Perfiles de comportamiento (K-means)")
    st.caption("Agrupa a las personas según sus 9 indicadores estandarizados (sin “Sentimiento ante comparaciones”). "
               "Es exploratorio: describe niveles, no clasifica ni diagnostica.")
    if len(df) < 60:
        st.warning("Se necesitan al menos 60 registros para segmentar. Amplía los filtros.")
    else:
        k = st.slider("Número de perfiles (k)", 2, 5, 3)
        df_p, info = perfiles(df, k)
        sil = pd.Series(info["silhouette"], name="Silueta").round(3)
        st.write("**Coeficiente de silueta por k** (1 = grupos muy separados; < 0.25 = estructura débil):")
        st.dataframe(sil.to_frame().T)

        a, b = st.columns(2)
        pca = info["pca"].reset_index(drop=True)
        fig = px.scatter(pca, x="PC1", y="PC2", color="Perfil", color_discrete_sequence=px.colors.sequential.Viridis[::2],
                         category_orders={"Perfil": sorted(pca["Perfil"].unique())},
                         title=f"Plano PCA ({info['varianza_explicada'].sum():.0%} de la varianza)")
        fig.update_traces(marker=dict(size=7, opacity=.8)).update_layout(legend=dict(orientation="h", y=-.2), margin=dict(t=50))
        a.plotly_chart(fig)

        vars_p = u.INDICADORES_CLUSTER + u.USO_VARS
        medias = df_p.groupby("Perfil")[vars_p].mean().T
        z = medias.sub(medias.mean(axis=1), axis=0).div(medias.std(axis=1).replace(0, 1), axis=0)
        fig = go.Figure(go.Heatmap(z=z.values, x=medias.columns, y=[etiqueta_corta(i) for i in medias.index],
                                   text=medias.round(2).values, texttemplate="%{text}", colorscale="YlOrRd", showscale=False))
        fig.update_layout(title="Promedio por perfil (color = posición relativa)", yaxis=dict(autorange="reversed"), margin=dict(t=50))
        b.plotly_chart(fig)

        comp = pd.DataFrame({"n": df_p["Perfil"].value_counts().sort_index(),
                             "% de la muestra": (df_p["Perfil"].value_counts(normalize=True).sort_index() * 100).round(1),
                             "Edad media": df_p.groupby("Perfil")["Edad"].mean().round(1),
                             "% > 5 h de uso": (df_p.groupby("Perfil")["HorasUso"].apply(lambda s: (s == "Más de 5 h").mean()) * 100).round(1)})
        st.dataframe(comp)

# ----------------------------------------------------------------------------- 7. Datos y método
with tab_dat:
    st.subheader("Indicadores de calidad del proyecto")
    c = st.columns(5)
    c[0].metric("Registros originales", rep["registros_originales"])
    c[1].metric("Registros válidos", rep["registros_validos"])
    c[2].metric("Valores faltantes", rep["valores_faltantes"])
    c[3].metric("Duplicados", rep["duplicados"])
    c[4].metric("Variables utilizadas", rep["variables_utilizadas"])
    st.markdown(
        f"**Limpieza aplicada:** {rep['edades_decimales']} edad decimal corregida (26.7 → 27), {rep['edades_invalidas']} edad no plausible "
        f"(91) marcada como vacía, {rep['inconsistentes_no_usa_redes']} registros contradictorios (dicen no usar redes, pero reportan plataformas "
        "y horas) " + ("excluidos" if excluir else "conservados") + ". Se limpiaron espacios y se tradujeron las categorías al español.")

    st.subheader("Método")
    st.markdown("""
- **Escalas ordinales (1-5)** → correlación de **Spearman**, **Kruskal-Wallis** y **Mann-Whitney**; no se usa Pearson.
- **Corrección por pruebas múltiples:** Benjamini-Hochberg (FDR).
- **Tamaños de efecto:** ρ, ε² (Kruskal-Wallis) y r rank-biserial (Mann-Whitney).
- **Índices exploratorios** (promedio de ítems 1-5): malestar emocional (ansiedad, depresión, sueño, variación de interés), atención y desasosiego
  (distracción, inquietud, dificultad de concentración) y comparación/validación social.
- **Perfiles:** K-means sobre indicadores estandarizados; silueta y PCA para evaluar y visualizar.
""")
    st.subheader("Limitaciones")
    st.markdown("""
- **Asociación ≠ causalidad:** el diseño es transversal.
- **Autoreporte con un solo ítem por constructo:** no son escalas clínicas validadas; no permiten diagnosticar.
- **Muestra pequeña, de conveniencia y joven:** no generalizable; algunos subgrupos tienen n muy bajo.
- **Posible confusión por edad** y solapamiento conceptual entre algunos ítems y el propio uso de redes.
""")

    st.subheader("Datos filtrados")
    mostrar = df.drop(columns=[c for c in df.columns if c.startswith("Plat_")])
    st.dataframe(mostrar, hide_index=True, height=300)
    st.download_button("Descargar CSV filtrado", mostrar.to_csv(index=False).encode("utf-8-sig"),
                       file_name="smmh_filtrado.csv", mime="text/csv")
