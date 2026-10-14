"""
Frentes finales, caso BIOBJETIVO, TODOS los problemas: matriz de
filas = problemas x columnas = metodos, una run por celda.

Pensado para el repositorio, no para el paper. La version del paper
(plot_fronts_2d.py) muestra 4 problemas y 2 metodos en parejas; aqui son 26
problemas y 5 metodos, y con 5 columnas la disposicion natural es la matriz
pura: el nombre del metodo va como titulo de columna UNA VEZ, en la fila de
arriba, y el del problema girado a la izquierda de su fila.

-----------------------------------------------------------------------------
Decisiones de diseno
-----------------------------------------------------------------------------
* UNA RUN POR CELDA, la de HV mediano (31 runs impares -> es una run real,
  no un promedio que no existe). RUN_SELECTION="best" la cambia por la mejor,
  pero entonces hay que declararlo en el pie de figura.

* Solo el frente NO DOMINADO de esa run. Los final_population_*.csv guardan
  la poblacion completa, asi que sin filtrar aparecen puntos dominados (se
  veia en DTLZ7 con MOEA/D). No cambia que run se elige: un punto dominado no
  aporta hipervolumen.

* EJES COMPARTIDOS POR FILA. Es lo unico imprescindible de la figura: si dos
  celdas de la misma fila tienen limites distintos, comparar las formas no
  significa nada. Como consecuencia, las marcas y los nombres de los ejes van
  solo en la PRIMERA celda de cada fila, que hace de referencia de escala para
  toda la fila; repetirlas cinco veces no informa.

* PUNTO DE REFERENCIA. Solo se usa para ordenar las 31 runs y elegir la
  mediana, no se dibuja. REF_POINTS tiene los que conozco; para el resto se
  deriva del propio problema (nadir de la union de todos los metodos x
  REF_FACTOR). Da igual cual sea mientras sea EL MISMO para los cinco metodos
  de ese problema, que es lo que hace justa la eleccion. Pero al terminar el
  script imprime la lista de problemas que usaron el derivado: pega ahi los
  del experimento si quieres que la run elegida coincida exactamente con la
  mediana de las tablas.
"""

import os
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from pymoo.indicators.hv import Hypervolume
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

# ----------------------------------------------------------------------------
# Configuracion
# ----------------------------------------------------------------------------
OUTNAME = "fronts_2d_todos"
RUN_SELECTION = "median"        # "median" | "best"
N_OBJ = 2

# --- tamanos EN PULGADAS Y PUNTOS DEL PAPEL ----------------------------------
# Mismo idioma que las figuras del paper: el script dibuja grande y el PDF se
# reduce a FIGW_IN, asi que los FS_* son puntos IMPRESOS y PT() convierte.
FIGW_IN = 4.83                  # ancho final (\textwidth de LNCS)
PANEL_W_IN = 3.2                # ancho de celda en unidades del script
PANEL_H_IN = 2.6                # alto de celda en unidades del script

FS_TICK_PT = 5.0
FS_LABEL_PT = 5.5
FS_TITLE_PT = 6.5               # nombre del metodo (titulo de columna)
FS_PROB_PT = 6.0                # nombre del problema (rotulo de fila)
FS_SUPTITLE_PT = 8.0

# Separaciones de la rejilla, en fraccion del tamano de celda.
WSPACE = 0.06                   # columnas: minimo, solo la 1a lleva marcas
HSPACE = 0.34                   # filas: marcas del eje X + "$f_1$"
MARGINS = dict(left=0.055, right=0.995, top=0.988, bottom=0.012)
PROB_LABEL_X_IN = 1.25          # separacion del rotulo de fila, pulgadas script
                                # (tiene que librar las marcas Y el "$f_2$")
CHAR_W_EM = 0.52                # ancho medio de caracter serif, en em
TICKS_PER_AXIS = 3              # a este tamano mas marcas no se leen

POINT_ALPHA = 0.75              # <1 revela puntos superpuestos (colapso)
POINT_SIZE = 18
PF_STYLE = dict(s=3, alpha=0.18, c="grey")   # fondo difuso, nunca protagonista
# Problemas en los que NO dibujar el frente verdadero: en DTLZ5 la curva la
# trazan ya los propios puntos, asi que el gris solo tapa la distribucion.
SHOW_PF = {"DTLZ5": False}
# Frentes verdaderos troceados: se dibujan como puntos, no como linea
# (una linea uniria tramos que no existen).
DISCRETE_PF = {"CF1", "CF2", "CF3", "CF8", "CF9", "CF10"}

# etiqueta -> (patron de fichero, color). MISMA PALETA que las figuras de
# convergencia: el lector compara las dos, no la cambies solo aqui.
METHODS = {
    "MOEA/D-SAWA": ("final_population_{p}_MOEAD_RBF(Axis_M)_DualF.csv", "#c0392b"),
    "MOEA/D":      ("final_population_{p}_MOEAD.csv",                   "#6c3483"),
    "RVEA":        ("final_population_{p}_RVEA.csv",                    "#1f77b4"),
    "NSGA-III":    ("final_population_{p}_NSGA3.csv",                   "#2e8b57"),
    "MOEA/D-AWA":  ("final_population_{p}_MOEADAWA.csv",                "#e08214"),
}

# Los CF llevan el tag "_2D_" y el metodo propuesto corrio con el selector
# greedy, igual que en las figuras de convergencia.
_CF_OVERRIDE = {
    "MOEA/D-SAWA": "final_population_{p}_2D_MOEAD_RBF(Axis_M)_GreedyN.csv",
    "MOEA/D":      "final_population_{p}_2D_MOEAD.csv",
    "RVEA":        "final_population_{p}_2D_RVEA.csv",
    "NSGA-III":    "final_population_{p}_2D_NSGA3.csv",
    "MOEA/D-AWA":  "final_population_{p}_2D_MOEADAWA.csv",
}
PATTERN_OVERRIDES = {p: dict(_CF_OVERRIDE)
                     for p in ("CF1", "CF2", "CF3", "CF4", "CF5", "CF6", "CF7")}

# Orden y grupos de la tabla biobjetivo.
PROBLEMS = ["ZDT1", "ZDT2", "ZDT3", "ZDT4", "ZDT6",
            "DTLZ1", "DTLZ2", "DTLZ3", "DTLZ4", "DTLZ5", "DTLZ6", "DTLZ7",
            "DENT", "Extremely_Concave", "Extremely_Convex",
            "Difficult_to_Approximate", "Convergence_Problem", "Disconnected",
            "Multimodal",
            "CF1", "CF2", "CF3", "CF4", "CF5", "CF6", "CF7"]

# Puntos de referencia conocidos. Los que falten se derivan de los datos;
# el script avisa al final de cuales han sido.
REF_POINTS = {
    "DENT":             [5.0, 5.0],
    "CF1":              [1.1, 1.1],
    "Extremely_Convex": [1.1, 1.1],
    "DTLZ7":            [1.1, 5.5],
}
REF_FACTOR = 1.1                # nadir observado x esto, cuando no hay ref

N_VAR_DTLZ_2D = 11
N_VAR_3D = {"DTLZ1": 7, "DTLZ2": 12, "DTLZ3": 12, "DTLZ4": 12,
            "DTLZ5": 12, "DTLZ6": 12, "DTLZ7": 22}


# ----------------------------------------------------------------------------
def partir_nombre(nombre, max_chars):
    """Parte el nombre por los "_" en lineas de a lo sumo max_chars.

    Los nombres de los problemas inventados ("Difficult_to_Approximate") miden
    girados mas que el alto de su fila y se montaban sobre el rotulo de la
    fila siguiente. Se parten, no se recortan: el nombre del fichero y el de
    la tabla tienen que seguir siendo el mismo.
    """
    lineas, actual = [], ""
    for w in nombre.split("_"):
        cand = w if not actual else actual + "_" + w
        if len(cand) <= max_chars or not actual:
            actual = cand
        else:
            # el "_" se queda al final de la linea: asi el rotulo sigue
            # diciendo cual es el nombre exacto del problema
            lineas.append(actual + "_")
            actual = w
    if actual:
        lineas.append(actual)
    return lineas

def true_front(name, m):
    """Frente verdadero: problems.py -> pymoo -> benchmark.py -> analitico."""
    try:
        from problems import invented_problem
        cfg = invented_problem(name)
        if cfg is not None:
            return np.column_stack((cfg["true_f1"], cfg["true_f2"]))
    except Exception:
        pass

    low = name.lower()
    try:
        from pymoo.problems import get_problem
        if low.startswith("dtlz"):
            nv = N_VAR_DTLZ_2D if m == 2 else N_VAR_3D.get(name.upper(), 12)
            p = get_problem(low, n_obj=m, n_var=nv)
        else:
            p = get_problem(low)
        pf = p.pareto_front()
        if pf is not None and len(pf):
            return pf
    except Exception:
        pass

    if name.upper().startswith("IDTLZ"):
        try:
            from IDTLZ import IDTLZ1, IDTLZ2
            p = {"IDTLZ1": IDTLZ1, "IDTLZ2": IDTLZ2}[name.upper()](n_obj=m)
            pf = p.pareto_front()
            if pf is not None and len(pf):
                return pf
        except Exception:
            pass

    try:
        from benchmark import get_cec2009
        pf = get_cec2009(name.upper()).pareto_front()
        if pf is not None and len(pf):
            return pf
    except Exception:
        pass

    if m == 2 and low.startswith("dtlz7"):
        f1 = np.linspace(0, 1, 2000)
        f2 = 4.0 - f1 * (1.0 + np.sin(3.0 * np.pi * f1))
        F = np.column_stack([f1, f2])
        return F[NonDominatedSorting().do(F, only_non_dominated_front=True)]
    print(f"[aviso] {name}: sin frente verdadero, se dibuja sin el")
    return None


def nondominated(F):
    """Frente no dominado de F, sin duplicados."""
    if len(F) == 0:
        return F
    U = np.unique(np.round(F, 12), axis=0)
    nd = NonDominatedSorting().do(U, only_non_dominated_front=True)
    return U[nd]


def leer_fronts(fname):
    """{run: frente no dominado} de un final_population_*.csv.

    El patron "^f<digitos>$" evita capturar columnas como "feasible", que
    con un startswith("f") se habrian colado como si fueran un objetivo.
    """
    df = pd.read_csv(fname)
    cols = [c for c in df.columns if re.fullmatch(r"f\d+", c)]
    return {run: nondominated(g[cols].to_numpy(dtype=float))
            for run, g in df.groupby("Run")}


def elegir_run(fronts, ref):
    """Run segun RUN_SELECTION. El HV de la poblacion completa y el del
    frente no dominado coinciden, asi que filtrar antes no altera la
    eleccion."""
    ind = Hypervolume(ref_point=np.asarray(ref, dtype=float))
    hv = {run: ind.do(F) for run, F in fronts.items() if len(F)}
    if not hv:
        return None
    runs = sorted(hv, key=hv.get)
    return runs[-1] if RUN_SELECTION == "best" else runs[len(runs) // 2]


# ----------------------------------------------------------------------------
labels = list(METHODS)
ncol, nrow = len(labels), len(PROBLEMS)
m = N_OBJ

SCALE = FIGW_IN / (PANEL_W_IN * ncol)
PT = lambda papel: round(papel / SCALE, 1)
FS_TICK, FS_LABEL = PT(FS_TICK_PT), PT(FS_LABEL_PT)
FS_TITLE, FS_PROB = PT(FS_TITLE_PT), PT(FS_PROB_PT)
FS_SUPTITLE = PT(FS_SUPTITLE_PT)

# rcParams ANTES de crear la figura, o no se aplican a los ejes
plt.rcParams.update({
    "font.family": "serif",
    "font.size": FS_TICK,
    "axes.labelsize": FS_LABEL,
    "axes.titlesize": FS_TITLE,
    "xtick.labelsize": FS_TICK,
    "ytick.labelsize": FS_TICK,
})
FIG_W, FIG_H = PANEL_W_IN * ncol, PANEL_H_IN * nrow
fig = plt.figure(figsize=(FIG_W, FIG_H))
gs = fig.add_gridspec(nrow, ncol, wspace=WSPACE, hspace=HSPACE, **MARGINS)

ref_derivado, fila_izq = [], {}
for i, prob in enumerate(PROBLEMS):
    pf = true_front(prob, m) if SHOW_PF.get(prob, True) else None

    # 1) leer todos los metodos antes de dibujar: hacen falta para el ref
    # derivado y para los limites comunes de la fila
    crudo = {}
    for lab in labels:
        pattern = PATTERN_OVERRIDES.get(prob, {}).get(lab, METHODS[lab][0])
        f = pattern.format(p=prob)
        if not os.path.exists(f):
            print(f"[aviso] falta {f}")
            continue
        crudo[lab] = leer_fronts(f)
    if not crudo:
        continue

    # 2) punto de referencia: el declarado, o el nadir de la union
    ref = REF_POINTS.get(prob)
    if ref is None:
        todos = np.vstack([F for fr in crudo.values() for F in fr.values()
                           if len(F)])
        ref = (todos.max(axis=0) * REF_FACTOR).tolist()
        ref_derivado.append(prob)

    # 3) una run por metodo
    data = {}
    for lab, fronts in crudo.items():
        run = elegir_run(fronts, ref)
        if run is not None:
            data[lab] = fronts[run]
    if not data:
        continue

    # 4) limites comunes de la fila: sin esto, comparar formas no significa
    # nada
    allpts = np.vstack(list(data.values()) + ([pf] if pf is not None else []))
    lo, hi = allpts.min(axis=0), allpts.max(axis=0)
    pad = 0.05 * np.where(hi - lo == 0, 1.0, hi - lo)
    lo, hi = lo - pad, hi + pad

    ax0 = None
    for j, lab in enumerate(labels):
        share = {} if j == 0 else dict(sharex=ax0, sharey=ax0)
        ax = fig.add_subplot(gs[i, j], **share)
        if j == 0:
            ax0 = ax
            fila_izq[prob] = ax
        if i == 0:                      # nombre del metodo: una vez, arriba
            ax.set_title(lab, fontsize=FS_TITLE, fontweight="bold")
        if lab not in data:
            ax.set_xticks([]); ax.set_yticks([])
            continue

        F = data[lab]
        if pf is not None:
            if prob in DISCRETE_PF:
                ax.scatter(pf[:, 0], pf[:, 1], zorder=1, **PF_STYLE)
            else:
                srt = pf[np.argsort(pf[:, 0])]
                ax.plot(srt[:, 0], srt[:, 1], c="grey", lw=1.0, alpha=0.45,
                        zorder=1)
        ax.scatter(F[:, 0], F[:, 1], s=POINT_SIZE, c=METHODS[lab][1], zorder=3,
                   alpha=POINT_ALPHA, edgecolors="white", linewidths=0.3)
        ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1])
        ax.grid(alpha=0.25, lw=0.4)
        ax.xaxis.set_major_locator(MaxNLocator(TICKS_PER_AXIS))
        ax.yaxis.set_major_locator(MaxNLocator(TICKS_PER_AXIS))

        # Marcas y nombres de eje solo en la primera celda de la fila: los
        # cinco paneles comparten limites, asi que hace de referencia de
        # escala para toda la fila.
        if j == 0:
            ax.set_xlabel("$f_1$"); ax.set_ylabel("$f_2$")
        else:
            ax.tick_params(labelleft=False, labelbottom=False)

# Nombre del problema girado a la izquierda de su fila. Va al final porque
# hasta aqui las posiciones de los ejes no son definitivas.
for prob, ax in fila_izq.items():
    b = ax.get_position()
    # Cuantos caracteres caben a lo largo de la fila, con el ancho medio de
    # caracter de una serif. Si aun asi una sola palabra no cabe, se reduce
    # el cuerpo para esa fila.
    alto_in = b.height * FIG_H
    max_chars = max(4, int(alto_in * 72 / (CHAR_W_EM * FS_PROB)))
    lineas = partir_nombre(prob, max_chars)
    largo = max(len(l) for l in lineas)
    fs = FS_PROB if largo <= max_chars else FS_PROB * max_chars / largo
    fig.text(b.x0 - PROB_LABEL_X_IN / FIG_W, b.y0 + b.height / 2,
             "\n".join(lineas), rotation=90, ha="right", va="center",
             linespacing=0.95, fontsize=fs, fontweight="bold")

fig.suptitle(f"Final Pareto front approximations, all biobjective problems "
             f"({RUN_SELECTION}-HV run)",
             fontsize=FS_SUPTITLE, fontweight="bold", y=0.999)
fig.savefig(f"{OUTNAME}.pdf", bbox_inches="tight")
fig.savefig(f"{OUTNAME}.png", dpi=200, bbox_inches="tight")
print(f"guardado: {OUTNAME}.pdf / .png  ({nrow} problemas x {ncol} metodos, "
      f"run: {RUN_SELECTION})")
if ref_derivado:
    print("\n[ref derivado del nadir observado, no declarado en REF_POINTS]")
    print("  " + ", ".join(ref_derivado))
    print("  Solo afecta a QUE run se elige como mediana. Pega los puntos de")
    print("  referencia del experimento en REF_POINTS si quieres que coincida")
    print("  exactamente con la mediana de las tablas.")
