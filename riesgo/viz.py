"""Gráficos Altair con títulos de ejes, tooltips y líneas de referencia."""
import altair as alt
import pandas as pd


def line_chart(df, ytitle, xtitle, rules=None, height=280, xtype="T"):
    """Líneas múltiples. `rules` = [(valor, etiqueta)] dibuja umbrales de referencia."""
    d = df.copy()
    d.index.name = "x"
    d = d.reset_index().melt("x", var_name="Serie", value_name="y")
    base = alt.Chart(d).encode(
        x=alt.X(f"x:{xtype}", title=xtitle), y=alt.Y("y:Q", title=ytitle),
        color=alt.Color("Serie:N", title=None, legend=alt.Legend(orient="bottom")),
        tooltip=["x", "Serie", alt.Tooltip("y:Q", format=".2f")])
    ch = base.mark_line()
    if rules:
        r = pd.DataFrame(rules, columns=["y", "label"])
        ch = (alt.Chart(r).mark_rule(strokeDash=[4, 4], opacity=0.6).encode(y="y:Q")
              + alt.Chart(r).mark_text(align="left", dx=4, dy=-5, fontSize=11, opacity=0.8)
              .encode(y="y:Q", text="label:N", x=alt.value(2)) + ch)
    return ch.properties(height=height).interactive()


def bar_chart(s, ytitle, xtitle, height=260, xtype="O"):
    d = s.rename("y").rename_axis("x").reset_index()
    return (alt.Chart(d).mark_bar().encode(
        x=alt.X(f"x:{xtype}", title=xtitle, sort=None), y=alt.Y("y:Q", title=ytitle),
        tooltip=["x", "y"]).properties(height=height))


def reliability_chart(rel, height=260):
    """Curva de fiabilidad: puntos sobre la diagonal = probabilidades bien calibradas."""
    m = float(max(rel["pred"].max(), rel["obs"].max(), 0.05))
    diag = pd.DataFrame({"x": [0, m], "y": [0, m]})
    pts = alt.Chart(rel).mark_circle(size=90).encode(
        x=alt.X("pred:Q", title="Probabilidad predicha (media del grupo)"),
        y=alt.Y("obs:Q", title="Frecuencia observada"),
        tooltip=["pred", "obs", "n"])
    return (pts + alt.Chart(diag).mark_line(strokeDash=[4, 4]).encode(x="x:Q", y="y:Q")
            ).properties(height=height)


def importance_chart(imp, height=240):
    d = imp.rename("Importancia").rename_axis("Variable").reset_index()
    return alt.Chart(d).mark_bar().encode(
        y=alt.Y("Variable:N", sort="-x", title=None),
        x=alt.X("Importancia:Q", title="Caída del AUC al barajar la variable"),
        tooltip=["Variable", alt.Tooltip("Importancia:Q", format=".3f")]).properties(height=height)
