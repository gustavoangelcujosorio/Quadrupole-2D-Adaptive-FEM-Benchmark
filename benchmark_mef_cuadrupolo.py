# -*- coding: utf-8 -*-
"""
Created on Wed Dec  2 14:46:56 2026

@author: gusta
"""

import os
# Fijar ejecución determinista de un solo hilo en álgebra lineal antes de importar NumPy/FEniCS
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import csv
import gc
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Backend no interactivo (suprime avisos Qt/Wayland en WSL)
import matplotlib.pyplot as plt
import matplotlib.tri as tri
import matplotlib.patches as patches
import dolfin
from fenics import *
from mshr import *

set_log_level(LogLevel.ERROR)

# ==============================================================================
# 1. PARÁMETROS FÍSICOS, GEOMÉTRICOS Y EXPERIMENTALES (TABLAS I Y II DEL ARTÍCULO)
# ==============================================================================
L = 1.0          # Semilado del dominio cuadrado [-L, L]^2 [m]
a = 0.3          # Posición simétrica de los polos (+/- a, +/- a) [m]
s = 0.05         # Dispersión del núcleo gaussiano (smearing) [m]
q_eps0 = 1.0     # Razón de acoplamiento q / epsilon_0 = 1.00 V (SI normalizado)
rc = s           # Radio de confinamiento adaptativo r_c = s (Ec. 5) [m]

N_REPETICIONES = 10   # 1 corrida de precalentamiento (JIT) + 10 corridas medidas
N_EVAL = 200          # Rejilla cartesiana común de evaluación (200 x 200 = 40,000 pts)
RES_SEMILLA = 16      # Malla semilla gruesa única para la jerarquía adaptativa A1-A4
MAX_PASADAS = 30      # Límite superior de seguridad en bisección conformante

dominio = Rectangle(Point(-L, -L), Point(L, L))
polos = [(a, a), (-a, a), (-a, -a), (a, -a)]
polos_arr = np.array(polos, dtype=float)
INV_2RC2 = 1.0 / (2.0 * rc**2)

# Expresión analítica exacta de la densidad de carga regularizada (Ec. 3 del artículo)
expresion_rho = (
    f"({q_eps0} / (2.0 * pi * pow({s}, 2))) * ("
    f"  exp(-(pow(x[0]-{a}, 2) + pow(x[1]-{a}, 2)) / (2.0 * pow({s}, 2)))"
    f"- exp(-(pow(x[0]+{a}, 2) + pow(x[1]-{a}, 2)) / (2.0 * pow({s}, 2)))"
    f"+ exp(-(pow(x[0]+{a}, 2) + pow(x[1]+{a}, 2)) / (2.0 * pow({s}, 2)))"
    f"- exp(-(pow(x[0]-{a}, 2) + pow(x[1]+{a}, 2)) / (2.0 * pow({s}, 2)))"
    f")"
)
rho_expr = Expression(expresion_rho, degree=4)

def frontera_dirichlet(x, on_boundary):
    return on_boundary

# Cuadrícula cartesiana común para evaluación de norma L2(Omega) (Ecs. 6 y 7)
x_lin = np.linspace(-L, L, N_EVAL)
y_lin = np.linspace(-L, L, N_EVAL)
X_grid, Y_grid = np.meshgrid(x_lin, y_lin)
pts_eval = np.vstack([X_grid.ravel(), Y_grid.ravel()]).T

# ==============================================================================
# 2. GENERADORES DE MALLA Y RUTINA UNIFICADA DE CRONOMETRAJE
# ==============================================================================
def generar_malla_uniforme(res):
    m = generate_mesh(dominio, res)
    return m, 0, True

def generar_malla_adaptativa_ec5(h_min_cota, h_max_cota, max_pasadas=MAX_PASADAS):
    """Genera triangulación adaptativa mediante bisección conformante guiada por Ec. (5)."""
    m_ad = generate_mesh(dominio, RES_SEMILLA)
    pasadas_realizadas = 0
    convergio = False

    for _ in range(max_pasadas):
        coords = m_ad.coordinates()
        celdas = m_ad.cells()
        v0, v1, v2 = coords[celdas[:, 0]], coords[celdas[:, 1]], coords[celdas[:, 2]]

        # Baricentros y arista máxima al cuadrado (evita raíces cuadradas redundantes)
        mp = (v0 + v1 + v2) / 3.0
        d0 = np.sum((v1 - v0)**2, axis=1)
        d1 = np.sum((v2 - v1)**2, axis=1)
        d2 = np.sum((v0 - v2)**2, axis=1)
        h_celda2 = np.maximum(np.maximum(d0, d1), d2)

        # Evaluación vectorizada exacta de la Ecuación (5) del artículo
        diff = mp[:, None, :] - polos_arr[None, :, :]
        dist2_min = np.min(np.sum(diff**2, axis=2), axis=1)
        h_objetivo = h_min_cota + (h_max_cota - h_min_cota) * (
            1.0 - np.exp(-dist2_min * INV_2RC2)
        )

        mascara = h_celda2 > (h_objetivo**2)
        if not np.any(mascara):
            convergio = True
            break

        marcadores = MeshFunction("bool", m_ad, m_ad.topology().dim(), False)
        marcadores.array()[:] = mascara
        m_ad = refine(m_ad, marcadores)
        pasadas_realizadas += 1

    return m_ad, pasadas_realizadas, convergio

def ejecutar_nivel_mef(etiqueta, descripcion, generador_fn, guardar_geometria=False):
    """Ejecuta 1 corrida de precalentamiento + N_REPETICIONES limpias con paridad estricta."""
    print(f"\nProcesando {etiqueta} ({descripcion})...")
    tm_rep, ts_rep = [], []
    malla = V = bc = u = v = a_var = L_var = phi_h = None
    n_pas, convergio = 0, True

    for rep in range(N_REPETICIONES + 1):
        # 1. Medición exclusiva de generación de malla (T_Malla)
        gc.collect()
        t0_m = time.perf_counter()
        malla, n_pas, convergio = generador_fn()
        dt_m = time.perf_counter() - t0_m

        # Construcción del espacio P1 y forma débil (Ec. 4 del artículo) fuera del bloque medido
        V = FunctionSpace(malla, 'P', 1)
        bc = DirichletBC(V, Constant(0.0), frontera_dirichlet)
        u = TrialFunction(V)
        v = TestFunction(V)
        a_var = dot(grad(u), grad(v)) * dx
        L_var = rho_expr * v * dx
        phi_h = Function(V)

        # 2. Medición exclusiva de ensamblaje y resolución algebraica directa (T_Solv)
        gc.collect()
        t0_s = time.perf_counter()
        solve(a_var == L_var, phi_h, bc)
        dt_s = time.perf_counter() - t0_s

        if rep > 0:
            tm_rep.append(dt_m)
            ts_rep.append(dt_s)

    if not convergio:
        print(f"  [AVISO] {etiqueta}: se alcanzó el tope de {MAX_PASADAS} pasadas con celdas pendientes.")

    # Extraer métricas a posteriori y estadísticas (Tabla III del artículo)
    dof = int(V.dim())
    elem = int(malla.num_cells())
    hmin = float(malla.hmin())
    hmax = float(malla.hmax())
    max_phi = float(np.max(np.abs(phi_h.vector().get_local())))

    tm_mean = float(np.mean(tm_rep))
    tm_std = float(np.std(tm_rep, ddof=1))
    ts_mean = float(np.mean(ts_rep))
    ts_std = float(np.std(ts_rep, ddof=1))
    tt_rep = np.array(tm_rep) + np.array(ts_rep)
    tt_mean = float(np.mean(tt_rep))
    tt_std = float(np.std(tt_rep, ddof=1))

    # Copiar solo arreglos NumPy livianos si se graficará la triangulación
    geom = (malla.coordinates().copy(), malla.cells().copy()) if guardar_geometria else None

    # Interpolación sobre la cuadrícula común de 200x200 (fuera de toda ventana temporal)
    print(f"  Interpolando solución sobre cuadrícula {N_EVAL}x{N_EVAL} para norma L2...")
    phi_interp = np.zeros(len(pts_eval), dtype=np.float64)
    phi_h.set_allow_extrapolation(True)
    for p_idx, pt in enumerate(pts_eval):
        phi_interp[p_idx] = phi_h(Point(pt[0], pt[1]))
    phi_grid = phi_interp.reshape((N_EVAL, N_EVAL))

    # Liberar explícitamente memoria C++ de DOLFIN antes del siguiente nivel
    del phi_h, a_var, L_var, u, v, bc, V, malla
    gc.collect()

    return {
        "etiqueta": etiqueta,
        "pasadas": n_pas,
        "hmin": hmin,
        "hmax": hmax,
        "ratio_h": hmax / hmin,
        "dof": dof,
        "elem": elem,
        "tm_mean": tm_mean,
        "tm_std": tm_std,
        "ts_mean": ts_mean,
        "ts_std": ts_std,
        "tt_mean": tt_mean,
        "tt_std": tt_std,
        "frac_malla_pct": 100.0 * tm_mean / tt_mean,
        "max_phi": max_phi,
        "phi_grid": phi_grid,
        "geom": geom,
    }

# ==============================================================================
# 3. EJECUCIÓN INTERCALADA POR NIVEL (M1->A1->M2->A2->M3->A3->M4->A4)
# ==============================================================================
espec_M = [
    ("M1 (Gruesa)",     32),
    ("M2 (Intermedia)", 64),
    ("M3 (Fina)",       128),
    ("M4 (Ultra-fina)", 256),
]

espec_A = [
    ("A1 (Gruesa)",     0.040, 0.150),
    ("A2 (Intermedia)", 0.020, 0.080),
    ("A3 (Fina)",       0.008, 0.040),
    ("A4 (Ultra-fina)", 0.004, 0.020),
]

res_M = []
res_A = []

print("=" * 128)
print(f"ESTUDIO UNIFICADO MEF: CUASI-UNIFORME (M1-M4) vs. ADAPTATIVO (A1-A4) | INTERCALADO | 1 CARGA + {N_REPETICIONES} CORRIDAS")
print(f"Entorno: DOLFIN {dolfin.__version__} | NumPy {np.__version__} | Backend lineal: {parameters['linear_algebra_backend']}")
print("=" * 128)

for k in range(4):
    nombre_m, res_base = espec_M[k]
    r_m = ejecutar_nivel_mef(
        etiqueta=nombre_m,
        descripcion=f"resolución base {res_base}",
        generador_fn=lambda rb=res_base: generar_malla_uniforme(rb),
        guardar_geometria=False,
    )
    res_M.append(r_m)

    nombre_a, hmin_c, hmax_c = espec_A[k]
    r_a = ejecutar_nivel_mef(
        etiqueta=nombre_a,
        descripcion=f"cotas h_min={hmin_c:.3f} m, h_max={hmax_c:.3f} m",
        generador_fn=lambda h1=hmin_c, h2=hmax_c: generar_malla_adaptativa_ec5(h1, h2),
        guardar_geometria=True,
    )
    res_A.append(r_a)

# ==============================================================================
# 4. ANÁLISIS DE CONVERGENCIA L2, EXTRAPOLACIÓN DE RICHARDSON Y GCI (ECS. 6-10)
# ==============================================================================
def err_l2(f1, f2):
    return float(np.linalg.norm(f1 - f2) / np.linalg.norm(f2))

phi_M4 = res_M[3]["phi_grid"]
phi_A4 = res_A[3]["phi_grid"]

# Par 1: Discrepancias inter-malla de Cauchy (Ec. 6)
eM_cauchy = [err_l2(res_M[k]["phi_grid"], res_M[k + 1]["phi_grid"]) for k in range(3)]
eA_cauchy = [err_l2(res_A[k]["phi_grid"], res_A[k + 1]["phi_grid"]) for k in range(3)]

# Par 2: Validación cruzada homogénea frente al Ground Truth congelado M4 (Ec. 7)
eM_vs_M4 = [err_l2(res_M[k]["phi_grid"], phi_M4) for k in range(3)]  # k = 0,1,2 (M1, M2, M3)
eA_vs_M4 = [err_l2(res_A[k]["phi_grid"], phi_M4) for k in range(4)]  # k = 0,1,2,3 (A1..A4)

# Extrapolación de Richardson y GCI de Roache (Celik et al., 2008; Ecs. 8-10; F_s = 1.25)
def richardson_gci(lista_res, cauchy_list, f_s=1.25):
    """Calcula r_32, r_21, p_obs por punto fijo, error extrapolado y GCI de Roache."""
    d32 = float(np.linalg.norm(lista_res[1]["phi_grid"] - lista_res[2]["phi_grid"]))
    d21 = float(np.linalg.norm(lista_res[2]["phi_grid"] - lista_res[3]["phi_grid"]))
    r32 = float(np.sqrt(lista_res[2]["elem"] / lista_res[1]["elem"]))
    r21 = float(np.sqrt(lista_res[3]["elem"] / lista_res[2]["elem"]))

    p = float(np.log(d32 / d21) / np.log(r21))  # Semilla inicial (caso r constante)
    for _ in range(30):
        q = float(np.log((r21**p - 1.0) / (r32**p - 1.0)))
        p_new = float((np.log(d32 / d21) + q) / np.log(r21))
        if abs(p_new - p) < 1e-10:
            p = p_new
            break
        p = p_new

    e_rich = float(cauchy_list[2] / (r21**p - 1.0))
    return r32, r21, p, e_rich, f_s * e_rich

F_S = 1.25
r32_M, r_eff_M, p_obs_M, e_rich_M4, gci_M4 = richardson_gci(res_M, eM_cauchy, F_S)
r32_A, r_eff_A, p_obs_A, e_rich_A4, gci_A4 = richardson_gci(res_A, eA_cauchy, F_S)

# Métricas comparativas A4 vs M4
coef_nodos = res_A[3]["dof"] / res_M[3]["dof"]
ahorro_dof_pct = (1.0 - coef_nodos) * 100.0
speedup_malla = res_M[3]["tm_mean"] / res_A[3]["tm_mean"]
speedup_solv = res_M[3]["ts_mean"] / res_A[3]["ts_mean"]
speedup_total = res_M[3]["tt_mean"] / res_A[3]["tt_mean"]

# Guardado de tensores Ground Truth y coordenadas comunes
np.save("ground_truth_mef_cuadrupolo.npy", phi_M4)
np.save("ground_truth_mef_adaptativo_A4.npy", phi_A4)
np.save("coordenadas_grid_x.npy", X_grid)
np.save("coordenadas_grid_y.npy", Y_grid)

# Guardado de resumen completo en CSV (Tabla III y métricas Richardson/GCI)
csv_filename = "resumen_metricas_mef.csv"
with open(csv_filename, mode="w", newline="", encoding="utf-8") as f_csv:
    writer = csv.writer(f_csv)
    writer.writerow([
        "Familia", "Nivel", "Pasadas", "h_min_m", "h_max_m", "hmax_hmin",
        "DoF", "Elementos", "T_Malla_mean_s", "T_Malla_std_s",
        "T_Solv_mean_s", "T_Solv_std_s", "T_Total_mean_s", "T_Total_std_s",
        "Pct_T_Malla", "max_phi_V", "Err_L2_Cauchy_prev", "Err_L2_vs_M4",
        "r_eff_23", "r_eff_34", "p_obs", "Err_Richardson_est", "GCI_Roache_Fs125"
    ])
    for idx, r in enumerate(res_M):
        writer.writerow([
            "Cuasi-uniforme", r["etiqueta"], r["pasadas"],
            f"{r['hmin']:.6f}", f"{r['hmax']:.6f}", f"{r['ratio_h']:.4f}",
            r["dof"], r["elem"],
            f"{r['tm_mean']:.6f}", f"{r['tm_std']:.6f}",
            f"{r['ts_mean']:.6f}", f"{r['ts_std']:.6f}",
            f"{r['tt_mean']:.6f}", f"{r['tt_std']:.6f}",
            f"{r['frac_malla_pct']:.2f}", f"{r['max_phi']:.6f}",
            f"{eM_cauchy[idx - 1]:.6e}" if idx > 0 else "",
            f"{eM_vs_M4[idx]:.6e}" if idx < 3 else "0.000000e+00",
            f"{r32_M:.4f}" if idx == 3 else "",
            f"{r_eff_M:.4f}" if idx == 3 else "",
            f"{p_obs_M:.4f}" if idx == 3 else "",
            f"{e_rich_M4:.6e}" if idx == 3 else "",
            f"{gci_M4:.6e}" if idx == 3 else "",
        ])
    for idx, r in enumerate(res_A):
        writer.writerow([
            "Adaptativa", r["etiqueta"], r["pasadas"],
            f"{r['hmin']:.6f}", f"{r['hmax']:.6f}", f"{r['ratio_h']:.4f}",
            r["dof"], r["elem"],
            f"{r['tm_mean']:.6f}", f"{r['tm_std']:.6f}",
            f"{r['ts_mean']:.6f}", f"{r['ts_std']:.6f}",
            f"{r['tt_mean']:.6f}", f"{r['tt_std']:.6f}",
            f"{r['frac_malla_pct']:.2f}", f"{r['max_phi']:.6f}",
            f"{eA_cauchy[idx - 1]:.6e}" if idx > 0 else "",
            f"{eA_vs_M4[idx]:.6e}",
            f"{r32_A:.4f}" if idx == 3 else "",
            f"{r_eff_A:.4f}" if idx == 3 else "",
            f"{p_obs_A:.4f}" if idx == 3 else "",
            f"{e_rich_A4:.6e}" if idx == 3 else "",
            f"{gci_A4:.6e}" if idx == 3 else "",
        ])

# Impresión de tablas en consola
def imprimir_tabla(titulo, lista_res):
    print("\n" + "=" * 134)
    print(titulo)
    print("=" * 134)
    print(
        f"{'Malla':<16} | {'Pas.':<4} | {'h_min':<7} | {'h_max':<7} | {'hmax/hmin':<9} | "
        f"{'DoF':<7} | {'Elem.':<7} | {'T.Malla (s)':<15} | {'T.Solv (s)':<15} | {'%Malla':<6} | {'max|phi|'}"
    )
    print("-" * 134)
    for r in lista_res:
        tm_s = f"{r['tm_mean']:.4f}±{r['tm_std']:.4f}"
        ts_s = f"{r['ts_mean']:.4f}±{r['ts_std']:.4f}"
        print(
            f"{r['etiqueta']:<16} | {r['pasadas']:<4} | {r['hmin']:<7.4f} | {r['hmax']:<7.4f} | "
            f"{r['ratio_h']:<9.2f} | {r['dof']:<7} | {r['elem']:<7} | {tm_s:<15} | {ts_s:<15} | "
            f"{r['frac_malla_pct']:>5.1f}% | {r['max_phi']:.4f}"
        )
    print("-" * 134)

imprimir_tabla("RESUMEN 1: JERARQUÍA CUASI-UNIFORME M1-M4 (MEDIA +/- STD SOBRE 10 CORRIDAS)", res_M)
for k in range(3):
    print(f"  Cauchy M{k+1}->M{k+2}: {eM_cauchy[k]*100:.3f}% ({eM_cauchy[k]:.5e}) | vs M4 (M{k+1}): {eM_vs_M4[k]*100:.3f}% ({eM_vs_M4[k]:.5e})")
print(f"  Richardson M4 (r32={r32_M:.4f}, r21={r_eff_M:.4f}, p_obs={p_obs_M:.3f}): e_rel≈{e_rich_M4*100:.3f}% | GCI_M4 (Fs=1.25)={gci_M4*100:.3f}%")
if eM_cauchy[2] < 1e-3:
    print("  >> GROUND TRUTH CERTIFICADO: e_{M3->M4} < 1e-3 (0.1%). M4 queda congelada como referencia oficial.")
else:
    print(f"  >> [ADVERTENCIA] e_{{M3->M4}} = {eM_cauchy[2]:.3e} >= 1e-3: se requiere mayor resolución para certificar el Ground Truth.")

imprimir_tabla("RESUMEN 2: JERARQUÍA ADAPTATIVA A1-A4 (EC. 5 | MEDIA +/- STD SOBRE 10 CORRIDAS)", res_A)
for k in range(3):
    print(f"  Cauchy A{k+1}->A{k+2}: {eA_cauchy[k]*100:.3f}% ({eA_cauchy[k]:.5e}) | vs M4 (A{k+1}): {eA_vs_M4[k]*100:.3f}% ({eA_vs_M4[k]:.5e})")
print(f"  Validación cruzada final A4<->M4: {eA_vs_M4[3]*100:.3f}% ({eA_vs_M4[3]:.5e})")
print(f"  Richardson A4 (r32={r32_A:.4f}, r21={r_eff_A:.4f}, p_obs={p_obs_A:.3f}): e_rel≈{e_rich_A4*100:.3f}% | GCI_A4 (Fs=1.25)={gci_A4*100:.3f}%")
if eA_vs_M4[3] < 1e-3 and gci_A4 < 1e-3:
    print("  >> LÍNEA BASE EFICIENTE VALIDADA: e_{A4<->M4} < 1e-3 y GCI_A4 < 1e-3.")
else:
    print(f"  >> [ADVERTENCIA] Criterio combinado no satisfecho (e_A4<->M4={eA_vs_M4[3]:.3e}, GCI_A4={gci_A4:.3e}).")

print("\n" + "=" * 134)
print("CONTRASTE DIRECTO DE EFICIENCIA EN ALTA RESOLUCIÓN (A4 vs. M4 EN IGUALDAD DE HARDWARE)")
print("=" * 134)
print(f"  Ahorro de DoF:         {ahorro_dof_pct:.2f}% ({res_A[3]['dof']} vs. {res_M[3]['dof']} DoF)")
print(f"  Aceleración T.Malla:   {speedup_malla:.2f}x ({res_A[3]['tm_mean']:.4f} s vs. {res_M[3]['tm_mean']:.4f} s)")
print(f"  Aceleración T.Solv:    {speedup_solv:.2f}x ({res_A[3]['ts_mean']:.4f} s vs. {res_M[3]['ts_mean']:.4f} s)")
print(f"  Aceleración T.Total:   {speedup_total:.2f}x ({res_A[3]['tt_mean']:.4f} s vs. {res_M[3]['tt_mean']:.4f} s)")
print(f"  Fracción preproc.:     M4={res_M[3]['frac_malla_pct']:.1f}% | A4={res_A[3]['frac_malla_pct']:.1f}%")
print("=" * 134)
print(f"[OK] Tensores .npy y tabla '{csv_filename}' guardados exitosamente.")

# ==============================================================================
# 5. GENERACIÓN DE FIGURAS DE CALIDAD EDITORIAL (300 DPI)
#    Correspondencia en el artículo:
#    - estudio_convergencia_unificado_mef.png  -> Figura I
#    - malla_adaptativa_diagnostico_zoom.png   -> Figura II
#    - perfil_costo_computacional_mef.png      -> Figura III
#    - cuadrupolo_mef_ground_truth.png         -> Figura IV
# ==============================================================================
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')

COLOR_M = '#1f77b4'   # Azul: familia cuasi-uniforme (M1-M4)
COLOR_A = '#d62728'   # Carmesí: familia adaptativa (A1-A4)

# ------------------------------------------------------------------------------
# FIGURA IV DEL ARTÍCULO: Mapa 2D del potencial electrostático (M4 - Ground Truth)
# ------------------------------------------------------------------------------
fig4_gt, ax1 = plt.subplots(figsize=(7, 6), dpi=300)
vlim = np.max(np.abs(phi_M4))
niveles_fondo = np.linspace(-vlim, vlim, 51)
cax = ax1.contourf(X_grid, Y_grid, phi_M4, levels=niveles_fondo, cmap='RdBu_r')
ticks_cbar = [-0.300, -0.225, -0.150, -0.075, 0.000, 0.075, 0.150, 0.225, 0.300]
cbar = fig4_gt.colorbar(cax, ax=ax1, fraction=0.046, pad=0.04, ticks=ticks_cbar)
cbar.set_label(r'Potencial electrostático $\varphi_{M_4}(x,y)$ [V]', fontsize=11)

niveles_isolineas = [-0.24, -0.18, -0.12, -0.06, 0.06, 0.12, 0.18, 0.24]
lines = ax1.contour(X_grid, Y_grid, phi_M4, levels=niveles_isolineas, colors='k', linewidths=0.5, alpha=0.6)
ax1.clabel(lines, inline=True, fontsize=7, fmt='%.2f')

ax1.axhline(0, color='k', linestyle='-', linewidth=0.5, alpha=0.5)
ax1.axvline(0, color='k', linestyle='-', linewidth=0.5, alpha=0.5)

ax1.plot(0, 0, 'ko', markersize=6, label=r'Punto de silla ($\nabla\varphi = \mathbf{0}$)')
ax1.scatter([a, -a], [a, -a], color='crimson', s=60, edgecolors='k', zorder=5, label='Polos positivos (+q)')
ax1.scatter([-a, a], [a, -a], color='royalblue', s=60, edgecolors='k', zorder=5, label='Polos negativos (-q)')

ax1.set_xlim(-L, L)
ax1.set_ylim(-L, L)
ax1.set_aspect('equal', adjustable='box')
ax1.grid(False)
ax1.set_xlabel('$x$ [m]', fontsize=11)
ax1.set_ylabel('$y$ [m]', fontsize=11)
ax1.set_title(r'Potencial electrostático del cuadrupolo ($M_4$ FEniCS - Ground Truth)', fontsize=12, pad=10)
ax1.legend(loc='upper right', frameon=True, facecolor='white', framealpha=0.92, fontsize=8.5)
plt.tight_layout()
plt.savefig("cuadrupolo_mef_ground_truth.png", dpi=300, bbox_inches='tight')
plt.close(fig4_gt)
print("[OK] Figura IV 'cuadrupolo_mef_ground_truth.png' generada.")

# ------------------------------------------------------------------------------
# FIGURA II DEL ARTÍCULO: Diagnóstico topológico de malla adaptativa (Global + Zoom 10x)
# ------------------------------------------------------------------------------
LW_MALLA = 0.35
escala_mm_por_m = 70.0 / (2.0 * L)
ancho_linea_mm = LW_MALLA * 25.4 / 72.0
h_min_legible = (3.0 * ancho_linea_mm) / escala_mm_por_m  # ~0.0106 m

hmin_A_list = [r["hmin"] for r in res_A]
candidatas = [i for i, h in enumerate(hmin_A_list) if h >= h_min_legible]
idx_g = candidatas[-1] if candidatas else 0
idx_z = len(res_A) - 1

etiq_g = f"A_{idx_g + 1}"
etiq_z = f"A_{idx_z + 1}"
print(f"[DIAGNÓSTICO VISUAL] Umbral h_min >= {h_min_legible:.4f} m -> Global: {etiq_g} | Zoom 10x: {etiq_z}")

radio_zoom = 0.10
zx_min, zx_max = a - radio_zoom, a + radio_zoom
zy_min, zy_max = a - radio_zoom, a + radio_zoom

coords_g, celdas_g = res_A[idx_g]["geom"]
triang_g = tri.Triangulation(coords_g[:, 0], coords_g[:, 1], celdas_g)

coords_z, celdas_z = res_A[idx_z]["geom"]
cx_min = np.min(coords_z[celdas_z, 0], axis=1)
cx_max = np.max(coords_z[celdas_z, 0], axis=1)
cy_min = np.min(coords_z[celdas_z, 1], axis=1)
cy_max = np.max(coords_z[celdas_z, 1], axis=1)
en_zoom = (cx_max >= zx_min) & (cx_min <= zx_max) & (cy_max >= zy_min) & (cy_min <= zy_max)
triang_z = tri.Triangulation(coords_z[:, 0], coords_z[:, 1], celdas_z[en_zoom])

fig2_mesh, (ax_g, ax_z) = plt.subplots(1, 2, figsize=(12.5, 5.8), dpi=300)

ax_g.triplot(triang_g, color=COLOR_M, linewidth=LW_MALLA, alpha=0.85)
ax_g.scatter([a, -a], [a, -a], color='crimson', s=45, edgecolors='k', zorder=5, label='Polos (+q)')
ax_g.scatter([-a, a], [a, -a], color='royalblue', s=45, edgecolors='k', zorder=5, label='Polos (-q)')
ax_g.add_patch(patches.Rectangle(
    (zx_min, zy_min), 2.0 * radio_zoom, 2.0 * radio_zoom,
    linewidth=1.4, edgecolor='black', linestyle='--', facecolor='none', zorder=6,
    label=rf'Región ampliada (${etiq_z}$)'
))
ax_g.set_xlim(-L, L)
ax_g.set_ylim(-L, L)
ax_g.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])
ax_g.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
ax_g.set_aspect('equal', adjustable='box')
ax_g.grid(False)
ax_g.set_xlabel('$x$ [m]', fontsize=11)
ax_g.set_ylabel('$y$ [m]', fontsize=11)
ax_g.set_title(rf'Vista global: Malla adaptativa ${etiq_g}$ ({res_A[idx_g]["dof"]} DoF)', fontsize=12)
ax_g.legend(loc='upper right', fontsize=8.5, frameon=True, facecolor='white', framealpha=0.92)

ax_z.triplot(triang_z, color=COLOR_M, linewidth=LW_MALLA, alpha=0.85)
ax_z.scatter([a], [a], color='crimson', s=55, edgecolors='k', zorder=6, label='Centro del polo (+q)')
ax_z.add_patch(patches.Circle(
    (a, a), s, linewidth=1.5, edgecolor='crimson', linestyle='--', facecolor='none', zorder=5,
    label=rf'Núcleo gaussiano ($r = s = {s:.2f}$ m)'
))
ax_z.set_xlim(zx_min, zx_max)
ax_z.set_ylim(zy_min, zy_max)
ax_z.set_aspect('equal', adjustable='box')
ax_z.grid(False)
ax_z.set_xlabel('$x$ [m]', fontsize=11)
ax_z.set_ylabel('$y$ [m]', fontsize=11)
ax_z.set_title(rf'Acercamiento $10\times$ en polo (+q): ${etiq_z}$ ({res_A[idx_z]["dof"]} DoF)', fontsize=12)
ax_z.legend(loc='upper right', fontsize=8.5, frameon=True, facecolor='white', framealpha=0.92)

plt.tight_layout()
nombre_fig2 = "malla_adaptativa_diagnostico_zoom.png"
plt.savefig(nombre_fig2, dpi=300, bbox_inches='tight')
plt.close(fig2_mesh)
print(f"[OK] Figura II '{nombre_fig2}' generada (Global: {etiq_g} | Zoom 10x: {etiq_z}).")

# ------------------------------------------------------------------------------
# FIGURA I DEL ARTÍCULO: Estudio unificado de convergencia asintótica (2 paneles)
# ------------------------------------------------------------------------------
dof_M = [r["dof"] for r in res_M]
dof_A = [r["dof"] for r in res_A]
phi_max_M = [r["max_phi"] for r in res_M]
phi_max_A = [r["max_phi"] for r in res_A]

fig1_conv, (ax3_a, ax3_b) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=300)

# Panel izquierdo: Estabilización de max|phi| vs DoF (semilogx + inset_axes)
ax3_a.semilogx(dof_M, phi_max_M, 'o-', color=COLOR_M, linewidth=2.0, markersize=7,
               label=r'Cuasi-uniforme ($M_1$--$M_4$)')
ax3_a.semilogx(dof_A, phi_max_A, 's-', color=COLOR_A, linewidth=2.0, markersize=7,
               label=r'Adaptativa ($A_1$--$A_4$)')
ax3_a.set_xlim(550, 160000)
ax3_a.set_ylim(0.3155, 0.3278)
ax3_a.set_xlabel('Grados de libertad (DoF, escala logarítmica)', fontsize=11)
ax3_a.set_ylabel(r'$\max|\varphi_h|$ [V]', fontsize=11)
ax3_a.set_title('Estabilización asintótica del potencial máximo', fontsize=12)
ax3_a.legend(loc='upper center', ncol=2, frameon=True, facecolor='white', framealpha=0.92, fontsize=9)
ax3_a.grid(True, which='both', linestyle='--', alpha=0.5)

ax_ins = ax3_a.inset_axes([0.42, 0.12, 0.55, 0.44])
ax_ins.semilogx(dof_M, phi_max_M, 'o-', color=COLOR_M, linewidth=1.8, markersize=5.5)
ax_ins.semilogx(dof_A, phi_max_A, 's-', color=COLOR_A, linewidth=1.8, markersize=5.5)
ax_ins.set_xlim(1200, 140000)
ax_ins.set_ylim(0.3243, 0.32565)
ax_ins.set_yticks([0.3245, 0.3248, 0.3251, 0.3254])
ax_ins.tick_params(axis='both', labelsize=8)
ax_ins.grid(True, which='both', linestyle=':', alpha=0.6)
ax_ins.set_title('Acercamiento régimen asintótico', fontsize=8.5, pad=3)
ax_ins.annotate('$M_1$', (dof_M[0], phi_max_M[0]), textcoords="offset points", xytext=(4, 4), fontsize=7.5, color=COLOR_M)
ax_ins.annotate('$M_2$', (dof_M[1], phi_max_M[1]), textcoords="offset points", xytext=(-10, -10), fontsize=7.5, color=COLOR_M)
ax_ins.annotate('$M_3$', (dof_M[2], phi_max_M[2]), textcoords="offset points", xytext=(-12, 5), fontsize=7.5, color=COLOR_M)
ax_ins.annotate('$M_4$', (dof_M[3], phi_max_M[3]), textcoords="offset points", xytext=(-14, -10), fontsize=7.5, color=COLOR_M)
ax_ins.annotate('$A_3$', (dof_A[2], phi_max_A[2]), textcoords="offset points", xytext=(5, -8), fontsize=7.5, color=COLOR_A)
ax_ins.annotate('$A_4$', (dof_A[3], phi_max_A[3]), textcoords="offset points", xytext=(4, -9), fontsize=7.5, color=COLOR_A)
ax3_a.indicate_inset_zoom(ax_ins, edgecolor="0.4", linestyle=":", linewidth=0.9)

# Panel derecho: Pares homogéneos en escala log-log vs DoF
ax3_b.loglog(dof_M[1:], eM_cauchy, 'o-', color=COLOR_M, linewidth=2.0, markersize=7,
             label=r'Inter-malla $\epsilon_{M_k \to M_{k+1}}$')
ax3_b.loglog(dof_A[1:], eA_cauchy, 's-', color=COLOR_A, linewidth=2.0, markersize=7,
             label=r'Inter-malla $\epsilon_{A_k \to A_{k+1}}$')
ax3_b.loglog(dof_M[:3], eM_vs_M4, '^--', color=COLOR_M, linewidth=1.7, markersize=6.5, alpha=0.88,
             label=r'Frente a $M_4$: $\epsilon_{M_k \leftrightarrow M_4}$ ($k=1..3$)')
ax3_b.loglog(dof_A, eA_vs_M4, 'D--', color=COLOR_A, linewidth=1.7, markersize=6.5, alpha=0.88,
             label=r'Frente a $M_4$: $\epsilon_{A_k \leftrightarrow M_4}$ ($k=1..4$)')
ax3_b.axhline(1e-3, color='k', linestyle=':', linewidth=1.4, label=r'Umbral $\epsilon_{\mathrm{tol}} = 10^{-3}$ (0.1%)')

x1_tri, x2_tri = 1.2e4, 4.8e4
y1_tri = 2.4e-2
y2_tri = y1_tri * (x1_tri / x2_tri)
ax3_b.plot([x1_tri, x2_tri, x2_tri, x1_tri], [y1_tri, y1_tri, y2_tri, y1_tri],
           color='0.25', linewidth=1.2)
ax3_b.text(np.sqrt(x1_tri * x2_tri), y1_tri * 1.15, r'Pendiente $-1$',
           ha='center', va='bottom', fontsize=8.5, color='0.2')
ax3_b.text(x2_tri * 1.08, np.sqrt(y1_tri * y2_tri),
           r'$\mathcal{O}(\mathrm{DoF}^{-1})$' + '\n' + r'$\equiv \mathcal{O}(h^2)$',
           ha='left', va='center', fontsize=8.5, color='0.2')

ax3_b.set_xlim(600, 220000)
ax3_b.set_ylim(3e-4, 6.0e-2)
ax3_b.set_xlabel('Grados de libertad (DoF, escala logarítmica)', fontsize=11)
ax3_b.set_ylabel(r'Error relativo en norma $L_2(\Omega)$', fontsize=11)
ax3_b.set_title('Convergencia en norma $L_2(\Omega)$: pares homogéneos', fontsize=12)
ax3_b.legend(loc='lower left', frameon=True, facecolor='white', framealpha=0.92, fontsize=8.0)
ax3_b.grid(True, which='both', linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig("estudio_convergencia_unificado_mef.png", dpi=300, bbox_inches='tight')
plt.close(fig1_conv)
print("[OK] Figura I 'estudio_convergencia_unificado_mef.png' generada.")

# ------------------------------------------------------------------------------
# FIGURA III DEL ARTÍCULO: Perfilamiento de costo computacional (T. Malla vs. T. Solv)
# ------------------------------------------------------------------------------
fig3_cost, (ax4_a, ax4_b) = plt.subplots(1, 2, figsize=(13.0, 5.0), dpi=300)

tm_M = [r["tm_mean"] for r in res_M]
ts_M = [r["ts_mean"] for r in res_M]
sm_M = [r["tm_std"] for r in res_M]
ss_M = [r["ts_std"] for r in res_M]

tm_A = [r["tm_mean"] for r in res_A]
ts_A = [r["ts_mean"] for r in res_A]
sm_A = [r["tm_std"] for r in res_A]
ss_A = [r["ts_std"] for r in res_A]

ax4_a.errorbar(dof_M, tm_M, yerr=sm_M, fmt='o-', color=COLOR_M, linewidth=2.0, markersize=6.5, capsize=3,
               label=r'$T_{\mathrm{Malla}}$ cuasi-uniforme ($M_1$--$M_4$)')
ax4_a.errorbar(dof_M, ts_M, yerr=ss_M, fmt='^--', color=COLOR_M, linewidth=1.7, markersize=6.5, capsize=3, alpha=0.82,
               label=r'$T_{\mathrm{Solv}}$ cuasi-uniforme ($M_1$--$M_4$)')
ax4_a.errorbar(dof_A, tm_A, yerr=sm_A, fmt='s-', color=COLOR_A, linewidth=2.0, markersize=6.5, capsize=3,
               label=r'$T_{\mathrm{Malla}}$ adaptativa ($A_1$--$A_4$)')
ax4_a.errorbar(dof_A, ts_A, yerr=ss_A, fmt='D--', color=COLOR_A, linewidth=1.7, markersize=6.5, capsize=3, alpha=0.82,
               label=r'$T_{\mathrm{Solv}}$ adaptativa ($A_1$--$A_4$)')

ax4_a.set_xscale('log')
ax4_a.set_yscale('log')
ax4_a.set_xlabel('Grados de libertad (DoF, escala logarítmica)', fontsize=11)
ax4_a.set_ylabel('Tiempo medio de ejecución [s]', fontsize=11)
ax4_a.set_title('Escalamiento de costos: preprocesamiento vs. solucionador', fontsize=12)
ax4_a.legend(loc='upper left', frameon=True, facecolor='white', framealpha=0.92, fontsize=8.2)
ax4_a.grid(True, which='both', linestyle='--', alpha=0.5)

seleccion = [res_M[2], res_A[2], res_M[3], res_A[3]]
etiquetas_bar = [
    f"$M_3$\n({res_M[2]['dof']} DoF)",
    f"$A_3$\n({res_A[2]['dof']} DoF)",
    f"$M_4$\n({res_M[3]['dof']} DoF)",
    f"$A_4$\n({res_A[3]['dof']} DoF)",
]
x_pos = np.arange(len(seleccion))
vals_malla = np.array([r["tm_mean"] for r in seleccion])
vals_solv = np.array([r["ts_mean"] for r in seleccion])
vals_tot = vals_malla + vals_solv
err_tot = np.array([r["tt_std"] for r in seleccion])

ax4_b.bar(x_pos, vals_malla, width=0.55, color='#2c5d8f', edgecolor='k', linewidth=0.7,
          label=r'Generación de malla ($T_{\mathrm{Malla}}$)')
ax4_b.bar(x_pos, vals_solv, width=0.55, bottom=vals_malla, color='#e68a4d', edgecolor='k', linewidth=0.7,
          yerr=err_tot, capsize=4, error_kw={'elinewidth': 1.2, 'ecolor': 'black'},
          label=r'Resolución algebraica ($T_{\mathrm{Solv}}$)')

y_max_bar = np.max(vals_tot + err_tot) * 1.24
ax4_b.set_ylim(0, y_max_bar)
for i, r in enumerate(seleccion):
    ax4_b.text(
        x_pos[i], vals_tot[i] + err_tot[i] + y_max_bar * 0.02,
        f"{vals_tot[i]:.3f} s\n({r['frac_malla_pct']:.1f}% malla)",
        ha='center', va='bottom', fontsize=8.5, fontweight='bold'
    )

ax4_b.set_xticks(x_pos)
ax4_b.set_xticklabels(etiquetas_bar, fontsize=9.5)
ax4_b.set_ylabel('Tiempo medio del ciclo de simulación [s]', fontsize=11)
ax4_b.set_title(f'Desglose en alta resolución (aceleración $A_4$ vs. $M_4$: {speedup_total:.2f}$\\times$)', fontsize=11.5)
ax4_b.legend(loc='upper left', frameon=True, facecolor='white', framealpha=0.92, fontsize=8.8)
ax4_b.grid(True, axis='y', linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig("perfil_costo_computacional_mef.png", dpi=300, bbox_inches='tight')
plt.close(fig3_cost)
print("[OK] Figura III 'perfil_costo_computacional_mef.png' generada.")