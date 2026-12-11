"""
cct_pieza.py - Temple de piezas de revolución desde STEP (o por tramos): calentamiento por
horno / inducción / llama, traslado y temple, con mapa de fases en la sección.

Usa pieza_core.py (cálculo) y cct_app.py (modelo de Collins). cct_app.py sigue funcionando
por separado, sin cambios.

    python cct_pieza.py
"""

import numpy as np
import pieza_core as P
import cct_app as A

s = A.s
FASES = A.FASES
NOMBRES = A.NOMBRES
COLORES = A.COLORES

MAPAS = [('m', 'Martensita'), ('p', 'Perlita'), ('f', 'Ferrita'), ('b', 'Bainita (sup.+inf.)'),
         ('bu', 'Bainita sup.'), ('bl', 'Bainita inf.'), ('a', 'Austenita retenida'),
         ('aus', 'Zona austenizada'), ('Tmax', 'T máxima alcanzada')]

TIPOS = {'horno': 'Horno', 'induccion': 'Inducción', 'llama': 'Llama', 'aire': 'Aire / traslado',
         'temple': 'Temple'}
PARAMS = {  # campos de cada tipo de etapa: (clave, etiqueta, valor por defecto)
    'horno': [('T', 'T horno (°C)', 850), ('h', 'h conv. (W/m²K)', 20), ('eps', 'ε', 0.8)],
    'induccion': [('Pt', 'Potencia a la pieza (kW)', 37.7), ('delta', 'δ (mm)', 1.5)],
    'llama': [('Pt', 'Potencia a la pieza (kW)', 10)],
    'aire': [],
    'temple': [('T', 'T medio (°C)', 32), ('h', 'h (W/m²K)', 5000)],
}

PRESETS = {
    "Temple total (horno + agua)": [
        {'tipo': 'horno', 'dur': 3600, 'caras': 'todas', 'T': 850, 'h': 20, 'eps': 0.8},
        {'tipo': 'aire', 'dur': 10, 'caras': 'todas'},
        {'tipo': 'temple', 'dur': 600, 'caras': 'todas', 'T': 32, 'h': 5000}],
    "Inducción + ducha": [
        {'tipo': 'induccion', 'dur': 2, 'caras': [2], 'Pt': 37.7, 'delta': 1.5},
        {'tipo': 'aire', 'dur': 0.5, 'caras': 'todas'},
        {'tipo': 'temple', 'dur': 120, 'caras': 'todas', 'T': 25, 'h': 10000}],
    "Llama + ducha": [
        {'tipo': 'llama', 'dur': 10, 'caras': [2], 'Pt': 10},
        {'tipo': 'aire', 'dur': 1, 'caras': 'todas'},
        {'tipo': 'temple', 'dur': 120, 'caras': 'todas', 'T': 25, 'h': 10000}],
}


def frac_b(fr):
    return fr['bu'] + fr['bl']


def valor_mapa(fr, clave):
    if clave == 'b':
        return frac_b(fr)
    return fr[clave]


def desc_etapa(e):
    p = ", ".join(f"{k}={e[k]:g}" for k, _, _ in PARAMS[e['tipo']])
    caras = e.get('caras', 'todas')
    caras = caras if caras == 'todas' else ",".join(str(c) for c in caras)
    return TIPOS[e['tipo']], f"{e['dur']:g}", caras, p


# =====================================================================
# Gráficos (sobre Axes: sirven en la ventana y para guardar)
# =====================================================================
def _tri_espejo(geo):
    import matplotlib.tri as mtri
    z, r, tri = geo['z'] * 1000, geo['r'] * 1000, geo['tri']
    n = len(z)
    return mtri.Triangulation(np.concatenate([z, z]), np.concatenate([r, -r]),
                              np.vstack([tri, tri + n]))


def _ejes_seccion(ax, geo):
    ax.set_aspect('equal')
    ax.set_xlabel('z (mm)')
    ax.set_ylabel('r (mm)')
    ax.axhline(0, color='k', lw=0.6, ls='-.')


def plot_geometria(ax, geo, malla=False):
    z, r = geo['z'] * 1000, geo['r'] * 1000
    if malla:
        tr = _tri_espejo(geo)
        ax.triplot(tr, color='0.8', lw=0.3)
    for f in geo['caras']:
        for sg in f['segs']:
            ax.plot(z[sg], r[sg], color='k', lw=1.4)
            ax.plot(z[sg], -r[sg], color='0.6', lw=0.8)
        mid = f['segs'][len(f['segs']) // 2]
        zm, rm = z[mid].mean(), r[mid].mean()
        ax.annotate(str(f['id']), (zm, rm), xytext=(0, 9), textcoords='offset points',
                    ha='center', fontsize=9, fontweight='bold',
                    bbox=dict(boxstyle='circle,pad=0.2', fc='white', ec='k', lw=0.8))
    _ejes_seccion(ax, geo)
    ax.set_title('Sección longitudinal: caras numeradas (arriba), espejo (abajo)', fontsize=10)


def plot_mapa(ax, fig, geo, valores, titulo, unidad, vmin=None, vmax=None, cmap='viridis'):
    tr = _tri_espejo(geo)
    v = np.concatenate([valores, valores])
    lo = vmin if vmin is not None else float(v.min())
    hi = vmax if vmax is not None else float(v.max())
    if hi - lo < 1.0:                      # campo casi uniforme: rango mínimo de 1 unidad
        lo, hi = lo - 0.5, hi + 0.5
    niveles = np.linspace(lo, hi, 21)
    cs = ax.tricontourf(tr, v, levels=niveles, cmap=cmap)
    z, r = geo['z'] * 1000, geo['r'] * 1000
    for f in geo['caras']:
        for sg in f['segs']:
            ax.plot(z[sg], r[sg], color='k', lw=0.8)
            ax.plot(z[sg], -r[sg], color='k', lw=0.8)
    cb = fig.colorbar(cs, ax=ax, shrink=0.8)
    cb.formatter.set_useOffset(False)
    cb.update_ticks()
    cb.set_label(unidad)
    _ejes_seccion(ax, geo)
    ax.set_title(titulo, fontsize=10)
    return cs, niveles, tr


def plot_curvas(ax, res, sondas, comp, log=False, desde_etapa=0):
    comp = A.completar_comp(comp)
    t, TT = res['t'], res['T']
    for (etq, pw), ls in zip(sondas, ['-', '--', ':', '-.']):
        if pw is None:
            continue
        n, w = pw
        ax.plot(np.maximum(t, 1e-3) if log else t, TT[:, n] @ w, color='k', ls=ls, lw=1.4, label=etq)
    for nom, val in [('Ae3', s.Ae3_Calc(comp)), ('Ae1', s.Ae1_Calc(comp)), ('Bs', s.Bs_Calc(comp)),
                     ('Ms', s.Ms_Calc(comp))]:
        ax.axhline(val, color='gray', lw=0.8, ls='--')
        ax.text(0.005, val + 5, f'{nom}={val}°C', fontsize=8, color='dimgray',
                transform=ax.get_yaxis_transform())
    # límites de etapas
    ei = res['etapa']
    for k in range(1, len(res['etapas'])):
        i = np.argmax(ei >= k)
        tt = max(t[i - 1], 1e-3) if log else t[i - 1]
        ax.axvline(tt, color='0.7', lw=0.8)
    # ventana de tiempo: desde el inicio de la etapa elegida hasta el final
    k0 = min(max(int(desde_etapa), 0), len(res['etapas']) - 1)
    i0 = np.argmax(ei >= k0)
    t0 = t[i0 - 1] if i0 > 0 else t[0]
    if log:
        ax.set_xscale('log')
        ax.set_xlim(max(t0, 1e-3), t[-1])
    else:
        ax.set_xlim(t0, t[-1])
    x0, x1 = ax.get_xlim()
    ancho = (np.log10(x1) - np.log10(x0)) if log else (x1 - x0)
    for k, e in enumerate(res['etapas']):
        idx = np.where(ei == k)[0]
        if not len(idx):
            continue
        a_, b_ = max(t[max(idx[0] - 1, 0)], x0), min(t[idx[-1]], x1)
        if b_ <= a_:
            continue
        frac = ((np.log10(max(b_, 1e-3)) - np.log10(max(a_, 1e-3))) if log else (b_ - a_)) / ancho
        if frac < 0.08:      # etapa angosta en esta vista: sin etiqueta (usar "Ver desde etapa")
            continue
        tm = np.sqrt(max(a_, 1e-3) * b_) if log else (a_ + b_) / 2
        ax.text(tm, 1.01, TIPOS[e['tipo']], transform=ax.get_xaxis_transform(), ha='center',
                fontsize=8, color='dimgray')
    ax.set_xlabel('Tiempo (s)')
    ax.set_ylabel('Temperatura (°C)')
    ax.legend(fontsize=8, loc='upper right')


def plot_perfil(ax, perf, z_mm, umbral):
    d = perf['prof']
    ys = [perf[p] * 100 for p in FASES + ['a']]
    resto = np.clip(100 - sum(ys), 0, None)
    ax.stackplot(d, *ys, colors=[COLORES[p] for p in FASES + ['a']],
                 labels=[NOMBRES[p] for p in FASES + ['a']], edgecolor='none')
    ax.plot(d, perf['aus'] * 100, color='k', lw=1, ls='--', label='Zona austenizada')
    prof = P.profundidad_umbral(perf, 'm', umbral / 100)
    if prof > 0:
        ax.axvline(prof, color='k', lw=1)
        ax.text(prof, 102, f'M ≥ {umbral:g} %: {prof:.2f} mm', ha='center', fontsize=8)
    ax.set_xlim(0, d.max() if len(d) else 1)
    ax.set_ylim(0, 100)
    ax.set_xlabel('Profundidad desde la superficie (mm)')
    ax.set_ylabel('Fracción (%)')
    ax.set_title(f'Perfil radial en z = {z_mm:g} mm', fontsize=10, pad=14)
    ax.legend(loc='upper left', bbox_to_anchor=(1.01, 1), fontsize=8)
    return prof


def sondas_por_defecto(geo, etapas=None):
    """Mitad del cilindro calentado localmente (inducción/llama) o, si no hay, del más largo:
    superficie, R/2 y eje."""
    cil = [f for f in geo['caras'] if f['clase'] == 'cil']
    locales = set()
    for e in etapas or []:
        if e['tipo'] in ('induccion', 'llama') and e.get('caras', 'todas') != 'todas':
            locales.update(e['caras'])
    cil_loc = [f for f in cil if f['id'] in locales]
    if cil_loc:
        cil = cil_loc
    if cil:
        f = max(cil, key=lambda f: f['zmax'] - f['zmin'])
        zm, R = (f['zmin'] + f['zmax']) / 2, f['rmax']
    else:
        zm, R = geo['L'] / 2, geo['Rmax']
    return [(zm, R), (zm, R / 2), (zm, 0.0)], zm


def texto_tabla(geo, etapas, res, fr, comp, G, fr0, perf, z_mm, umbral, sondas, term=None):
    compc = A.completar_comp(comp)
    L = []
    L.append(f"Acero: " + ", ".join(f"{k} {v:g}" for k, v in comp.items() if v) + f"   G = {G:g}")
    L.append(f"Ae3 = {s.Ae3_Calc(compc)} °C   Ae1 = {s.Ae1_Calc(compc)} °C   "
             f"Bs = {s.Bs_Calc(compc)} °C   Ms = {s.Ms_Calc(compc)} °C")
    L.append("Microestructura inicial (normalizado): " +
             ", ".join(f"{NOMBRES[p]} {fr0[p]*100:.0f} %" for p in FASES + ['a'] if fr0[p] > 0))
    L.append("")
    L.append(f"GEOMETRÍA  L = {geo['L']:.1f} mm  Rmax = {geo['Rmax']:.1f} mm  nodos = {len(geo['r'])}  "
             f"eje: {geo['eje']}")
    for f in geo['caras']:
        L.append(f"  Cara {f['id']}: {f['desc']}")
    L.append("")
    L.append("PROCESO")
    for i, e in enumerate(etapas, 1):
        tp, dur, caras, prm = desc_etapa(e)
        L.append(f"  {i}. {tp:<16} {dur:>8} s  caras: {caras:<10} {prm}")
        if e['tipo'] in ('induccion', 'llama') and term is not None:
            ids = [f['id'] for f in geo['caras']] if e['caras'] == 'todas' else e['caras']
            A_ = term.area_caras(ids)
            L.append(f"     -> {e['Pt']:g} kW sobre {A_*1e6:.0f} mm² = {e['Pt']*1e3/A_/1e6:.2f} W/mm² "
                     f"({e['Pt']*1e3*e['dur']/1e3:.1f} kJ en la etapa)")
    L.append("")
    L.append(f"RESULTADOS  (t total = {res['t'][-1]:.1f} s)")
    L.append(f"  T máx. en la pieza: {fr['Tmax'].max():.0f} °C   T mín. de la T máx.: {fr['Tmax'].min():.0f} °C")
    L.append(f"  Nodos austenizados (total o parcial): {(fr['aus'] > 0).sum()} de {len(fr['aus'])}")
    L.append(f"  Perfil en z = {z_mm:g} mm: profundidad con M ≥ {umbral:g} % = "
             f"{P.profundidad_umbral(perf, 'm', umbral / 100):.2f} mm")
    L.append("")
    L.append(f"{'Sonda':<22} " + " ".join(f"{p:>6}" for p in FASES + ['a', 'aus']) + "   Tmax")
    for etq, pw in sondas:
        if pw is None:
            L.append(f"{etq:<22} (fuera de la pieza)")
            continue
        n, w = pw
        vals = [float(fr[p][n] @ w) * 100 for p in FASES + ['a', 'aus']]
        L.append(f"{etq:<22} " + " ".join(f"{v:6.0f}" for v in vals) + f"   {float(fr['Tmax'][n] @ w):.0f}")
    L.append("")
    L.append("Supuestos: ver pestaña Fuentes. La profundidad por fracción de martensita no es la")
    L.append("profundidad efectiva de capa normalizada (que se define por dureza).")
    return "\n".join(L)


FUENTES = """FUENTES Y CRITERIOS - cct_pieza (temple de piezas de revolución)
================================================================================
Todo lo del modelo de transformación, composición, G, k, cp, ρ y h de temple: ver la
pestaña Fuentes de cct_app.py (mismas fuentes). Acá se agrega lo propio de la pieza.

GEOMETRÍA
- STEP (sólido). IGES no se usa: suele traer solo superficies.
- Lectura y mallado: gmsh (OpenCASCADE). Eje de revolución = eje principal de inercia
  con momento distinto (automático) o forzado X/Y/Z. Se verifica que la pieza sea de
  revolución; se corta la media sección (r ≥ 0) y se malla con triángulos.
- Malla refinada en una banda junto a las caras exteriores (necesaria para capturar δ
  de inducción: conviene tamaño en superficie ≤ δ/2).

MODELO TÉRMICO
- Conducción transitoria 2D axisimétrica, elementos finitos P1 (scikit-fem), Euler
  implícito con paso creciente. Ecuación: ρ cp ∂T/∂t = (1/r)∂/∂r(k r ∂T/∂r) + ∂/∂z(k ∂T/∂z) + q'''
  Referencias: Lienhard, A Heat Transfer Textbook 3.ª ed., §5.3-5.5 y §5.8;
  Çengel, Heat Transfer 2.ª ed., cap. 4 (transitorio) y cap. 5 (métodos numéricos).
- Condición de borde por cara (convección + radiación, Robin concentrado en nodos):
     q = h (T∞ - T) + ε σ (T∞⁴ - T⁴), radiación linealizada con T del paso anterior.
  Radiación: Lienhard cap. 10; Çengel cap. 12.
- Verificación: cilindro largo Ø40, h = 5000, contra solución analítica (serie de
  Bessel): diferencia ≈ 3 °C (t = 5-20 s).
- Supuestos: k, ρ, cp constantes; sin calor latente de transformación.

AIRE (caras no elegidas, traslado, pérdidas durante inducción/llama)
- h aire = 10 W/m²K: SUPUESTO dentro del rango de convección natural de gases
  2-25 W/m²K (Çengel, Tabla 1-5).
- ε = 0,80: acero con óxido rugoso ("sheet steel, strong rough oxide"),
  Lienhard Tabla 10.1 (p. 528). Acero pulido: 0,07-0,32 (misma tabla).

HORNO
- T horno, h convectivo del horno (SUPUESTO por defecto: 20 W/m²K) y ε.

INDUCCIÓN (modelo simplificado)
- Generación volumétrica bajo las caras elegidas: q''' = (2·Ps/δ)·exp(-2d/δ)
  (la densidad de corriente decae como exp(-d/δ); la potencia ∝ J² → exp(-2d/δ);
  integrando en d se recupera Ps por unidad de área). Aproximación plana: δ << radio.
- δ = 503·√(ρe/(μr·f)) [m] (ρe resistividad Ω·m, f en Hz). El usuario carga δ.
- NO modela: acople electromagnético, cambio de δ y μr al pasar Curie (~770 °C),
  efecto de bordes de la bobina, eficiencia. Ps es la potencia que entra a la pieza.
- Fuente específica pendiente: ASM Handbook Vol. 4C (Induction Heating) o Rudnev,
  Handbook of Induction Heating. Los libros de transferencia de calor no lo cubren.
- Dato de entrada: potencia total que entra a la pieza (kW), repartida entre las caras
  elegidas en proporción a su área: Ps = P / Σ áreas. NO es la potencia del generador
  (falta la eficiencia de la bobina). La tabla muestra el Ps equivalente (W/mm²).
- Unidades: 1 W/mm² = 100 W/cm² = 1 MW/m².

LLAMA
- Potencia total que entra a la pieza (kW) como flujo uniforme sobre las caras elegidas
  (repartida por área). Sin barrido.
- LIMITACIÓN: con flujo constante la temperatura no se autolimita (una llama real
  entrega q = h_gas·(T_llama - T_sup), que cae al calentarse la pieza). Pendiente:
  modelo convectivo con T_llama y h_llama con fuente (ASM Vol. 4, flame hardening).

TEMPERATURAS DE AVISO Y CORTE
- T aviso (por defecto 1100 °C): SUPUESTO sin fuente; alerta de sobrecalentamiento
  (crecimiento de grano; el modelo no actualiza G). Se informa dónde ocurre.
- T corte (por defecto 1400 °C): SUPUESTO; detiene el cálculo porque por encima de
  la fusión incipiente nada del modelo vale. Pendiente: solidus del acero con fuente.
  Por encima del aviso los resultados metalúrgicos son optimistas.

METALURGIA
- Microestructura inicial: "normalizado" = mismo modelo de Collins con enfriamiento
  lineal a la velocidad indicada (SUPUESTO por defecto 1 °C/s, enfriamiento al aire).
- Austenización: fracción austenizada = (Tmax - Ae1)/(Ae3 - Ae1) entre 0 y 1, con
  Ae1/Ae3 de Grange + ΔAc opcional. SUPUESTO: sin cinética (no depende del tiempo de
  permanencia) y sin corrimiento de Ac1/Ac3 por calentamiento rápido salvo el ΔAc que
  cargue el usuario (pendiente fuente: ASM Vol. 4C / Rudnev).
- Enfriamiento: desde el instante de Tmax, cada nodo austenizado sigue su curva T(t)
  real con transformar_ruta (modelo de Collins). En zona intercrítica la austenita
  transforma con la composición nominal (en realidad está enriquecida en C) y el resto
  conserva la microestructura inicial.
- Sin revenido. Sin dureza (pendiente).

ESTIMACIÓN DE TIEMPOS DE CALENTAMIENTO
- Simula la primera etapa de calentamiento (prolongada si hace falta: hasta 4 h en
  horno, hasta 10x la duración o 120 s en inducción/llama) y reporta cuándo la superficie
  y el centro (mitad del cilindro calentado) cruzan Ae1 y Ae3 (+ΔAc).
- Mismos supuestos que el cálculo completo; sin cinética de austenización. El tiempo de
  permanencia sobre Ae3 no está modelado: queda a criterio.

VISOR DE TEMPERATURA
- Escala de color fija para todo el proceso (mín. y máx. de toda la simulación).
- La reproducción avanza por pasos de cálculo, no por tiempo real: las etapas rápidas
  (temple, inducción) tienen más pasos y se ven más lentas que el horno.

PROFUNDIDAD DE CAPA
- Se informa la profundidad donde la martensita cae por debajo del umbral elegido.
  La profundidad efectiva de capa normalizada se define por dureza (no por fracción).
"""


# =====================================================================
# Ventana
# =====================================================================
def main():
    import threading
    import tkinter as tk
    from tkinter import ttk, messagebox, filedialog
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

    root = tk.Tk()
    root.title("cct_pieza - Temple de piezas de revolución (STEP)")
    root.geometry("1450x900")

    izq = ttk.Frame(root, padding=6)
    izq.pack(side='left', fill='y')
    der = ttk.Notebook(root)
    der.pack(side='right', fill='both', expand=True)

    nb_izq = ttk.Notebook(izq)
    nb_izq.pack(fill='both', expand=True)
    campos = {}

    def campo(parent, etq, clave, valor, fila, nota=""):
        ttk.Label(parent, text=etq).grid(row=fila, column=0, sticky='w', pady=1)
        e = ttk.Entry(parent, width=10)
        e.insert(0, str(valor))
        e.grid(row=fila, column=1, sticky='w', pady=1)
        if nota:
            ttk.Label(parent, text=nota, foreground='gray').grid(row=fila, column=2, sticky='w')
        campos[clave] = e

    # --- Material ---
    tm = ttk.Frame(nb_izq, padding=6)
    nb_izq.add(tm, text="Material")
    filas = [('C', 'C', 0.45, ''), ('Mn', 'Mn', 0.75, ''), ('Si', 'Si', 0.25, ''), ('Ni', 'Ni', 0, ''),
             ('Cr', 'Cr', 0, ''), ('Mo', 'Mo', 0, ''), ('Co', 'Co', 0, ''), ('G (ASTM)', 'G', 8, 'SUPUESTO'),
             ('k (W/mK)', 'k', 40, 'EN 1993-1-2 prom.'), ('ρ (kg/m³)', 'rho', 7850, ''),
             ('cp (J/kgK)', 'cp', 720, 'EN 1993-1-2 prom.'), ('T inicial (°C)', 'T0', 25, ''),
             ('Vel. normalizado (°C/s)', 'vnorm', 1.0, 'SUPUESTO'), ('ΔAc (°C)', 'dAc', 0, 'SUPUESTO'),
             ('Aire: h (W/m²K)', 'ha', 10, 'Çengel T1-5: 2-25'), ('Aire: ε', 'epsa', 0.8, 'Lienhard T10.1'),
             ('Aire: T (°C)', 'Ta', 25, ''),
             ('T aviso (°C)', 'Tav', 1100, 'SUPUESTO'), ('T corte (°C)', 'Tcorte', 1400, 'SUPUESTO')]
    for i, (etq, cl, v, nota) in enumerate(filas):
        campo(tm, etq, cl, v, i, nota)

    # --- Geometría ---
    tg = ttk.Frame(nb_izq, padding=6)
    nb_izq.add(tg, text="Geometría")
    var_origen = tk.StringVar(value='tramos')
    ttk.Radiobutton(tg, text="Por tramos (D x L, mm)", variable=var_origen, value='tramos')\
        .grid(row=0, column=0, columnspan=3, sticky='w')
    e_tramos = ttk.Entry(tg, width=30)
    e_tramos.insert(0, "40x120")
    e_tramos.grid(row=1, column=0, columnspan=3, sticky='w', pady=2)
    ttk.Label(tg, text="ej.: 30x40, 40x60, 25x30", foreground='gray').grid(row=2, column=0, columnspan=3, sticky='w')
    ttk.Radiobutton(tg, text="Archivo STEP", variable=var_origen, value='step')\
        .grid(row=3, column=0, columnspan=3, sticky='w', pady=(8, 0))
    ruta_step = tk.StringVar(value="")

    def elegir_step():
        r = filedialog.askopenfilename(filetypes=[("STEP", "*.step *.stp *.STEP *.STP")])
        if r:
            ruta_step.set(r)
            var_origen.set('step')

    ttk.Button(tg, text="Elegir STEP...", command=elegir_step).grid(row=4, column=0, sticky='w')
    ttk.Label(tg, textvariable=ruta_step, wraplength=260, foreground='gray')\
        .grid(row=5, column=0, columnspan=3, sticky='w')
    ttk.Label(tg, text="Eje de revolución").grid(row=6, column=0, sticky='w', pady=(8, 0))
    cb_eje = ttk.Combobox(tg, values=['Automático', 'X', 'Y', 'Z'], width=11, state='readonly')
    cb_eje.set('Automático')
    cb_eje.grid(row=6, column=1, sticky='w', pady=(8, 0))
    campo(tg, "Malla: tamaño máx. (mm)", 'hmax', 3.0, 7)
    campo(tg, "Malla: en superficie (mm)", 'hsup', 0.75, 8, "≤ δ/2")
    campo(tg, "Malla: banda fina (mm)", 'band', 5.0, 9)
    var_malla = tk.BooleanVar(value=False)
    ttk.Checkbutton(tg, text="Mostrar malla", variable=var_malla).grid(row=10, column=0, columnspan=2, sticky='w')
    lb_caras = tk.Listbox(tg, height=9, width=42)
    lb_caras.grid(row=12, column=0, columnspan=3, sticky='we', pady=4)

    # --- Proceso ---
    tp = ttk.Frame(nb_izq, padding=6)
    nb_izq.add(tp, text="Proceso")
    tv = ttk.Treeview(tp, columns=('n', 'tipo', 'dur', 'caras', 'par'), show='headings', height=8)
    for c, txt_, w in [('n', '#', 25), ('tipo', 'Etapa', 90), ('dur', 's', 50), ('caras', 'Caras', 60),
                       ('par', 'Parámetros', 160)]:
        tv.heading(c, text=txt_)
        tv.column(c, width=w, anchor='w')
    tv.grid(row=0, column=0, columnspan=4, sticky='we')
    etapas = [dict(e) for e in PRESETS["Temple total (horno + agua)"]]

    def refrescar_tv():
        tv.delete(*tv.get_children())
        for i, e in enumerate(etapas, 1):
            tv.insert('', 'end', iid=str(i - 1), values=(i,) + desc_etapa(e))

    def dialogo_etapa(e=None):
        d = tk.Toplevel(root)
        d.title("Etapa")
        d.transient(root)
        d.grab_set()
        e = dict(e) if e else {'tipo': 'temple', 'dur': 60, 'caras': 'todas'}
        ttk.Label(d, text="Tipo").grid(row=0, column=0, sticky='w', padx=6, pady=3)
        cbt = ttk.Combobox(d, values=list(TIPOS.values()), state='readonly', width=16)
        cbt.set(TIPOS[e['tipo']])
        cbt.grid(row=0, column=1, sticky='w', padx=6)
        ttk.Label(d, text="Duración (s)").grid(row=1, column=0, sticky='w', padx=6, pady=3)
        edur = ttk.Entry(d, width=10); edur.insert(0, str(e['dur'])); edur.grid(row=1, column=1, sticky='w', padx=6)
        ttk.Label(d, text="Caras ('todas' o 2,4)").grid(row=2, column=0, sticky='w', padx=6, pady=3)
        ecar = ttk.Entry(d, width=14)
        ecar.insert(0, e['caras'] if e['caras'] == 'todas' else ",".join(map(str, e['caras'])))
        ecar.grid(row=2, column=1, sticky='w', padx=6)
        marco = ttk.Frame(d)
        marco.grid(row=3, column=0, columnspan=2, sticky='w', padx=6, pady=4)
        ent = {}

        def armar(*_):
            for w in marco.winfo_children():
                w.destroy()
            ent.clear()
            tipo = [k for k, v in TIPOS.items() if v == cbt.get()][0]
            for i, (k, etq, dv) in enumerate(PARAMS[tipo]):
                ttk.Label(marco, text=etq).grid(row=i, column=0, sticky='w', pady=2)
                en = ttk.Entry(marco, width=10)
                en.insert(0, str(e.get(k, dv) if e['tipo'] == tipo else dv))
                en.grid(row=i, column=1, sticky='w', padx=6)
                ent[k] = en
            if tipo in ('induccion', 'llama'):
                ttk.Label(marco, text="Las caras no elegidas pierden calor al aire.",
                          foreground='gray').grid(row=9, column=0, columnspan=2, sticky='w')
        cbt.bind('<<ComboboxSelected>>', armar)
        armar()
        res = {}

        def ok():
            try:
                tipo = [k for k, v in TIPOS.items() if v == cbt.get()][0]
                nueva = {'tipo': tipo, 'dur': float(edur.get())}
                c = ecar.get().strip().lower()
                nueva['caras'] = 'todas' if c in ('', 'todas') else [int(x) for x in c.replace(';', ',').split(',') if x.strip()]
                for k, en in ent.items():
                    nueva[k] = float(en.get())
            except ValueError:
                messagebox.showerror("Error", "Revisá los valores de la etapa.", parent=d)
                return
            res['e'] = nueva
            d.destroy()
        ttk.Button(d, text="Aceptar", command=ok).grid(row=4, column=0, columnspan=2, pady=6)
        d.wait_window()
        return res.get('e')

    def agregar():
        e = dialogo_etapa()
        if e:
            etapas.append(e); refrescar_tv()

    def editar(*_):
        sel = tv.selection()
        if sel:
            i = int(sel[0]); e = dialogo_etapa(etapas[i])
            if e:
                etapas[i] = e; refrescar_tv()

    def borrar():
        sel = tv.selection()
        if sel:
            etapas.pop(int(sel[0])); refrescar_tv()

    def mover(dlt):
        sel = tv.selection()
        if sel:
            i = int(sel[0]); j = i + dlt
            if 0 <= j < len(etapas):
                etapas[i], etapas[j] = etapas[j], etapas[i]; refrescar_tv(); tv.selection_set(str(j))

    tv.bind('<Double-1>', editar)
    for i, (txt_, cmd) in enumerate([("Agregar", agregar), ("Editar", editar), ("Borrar", borrar)]):
        ttk.Button(tp, text=txt_, command=cmd).grid(row=1, column=i, sticky='we', pady=3)
    ttk.Button(tp, text="↑", width=3, command=lambda: mover(-1)).grid(row=1, column=3, sticky='w')
    ttk.Button(tp, text="↓", width=3, command=lambda: mover(1)).grid(row=2, column=3, sticky='w')
    ttk.Label(tp, text="Plantilla").grid(row=3, column=0, sticky='w', pady=(8, 0))
    cb_pre = ttk.Combobox(tp, values=list(PRESETS), state='readonly', width=26)
    cb_pre.grid(row=3, column=1, columnspan=3, sticky='w', pady=(8, 0))

    def aplicar_preset(*_):
        etapas[:] = [dict(e) for e in PRESETS[cb_pre.get()]]
        refrescar_tv()
    cb_pre.bind('<<ComboboxSelected>>', aplicar_preset)
    ttk.Label(tp, text="Valores de plantilla: SUPUESTOS de ejemplo.\nCargar los del proceso real.",
              foreground='gray', justify='left').grid(row=4, column=0, columnspan=4, sticky='w', pady=4)
    btn_est = ttk.Button(tp, text="Estimar tiempos de calentamiento")
    btn_est.grid(row=5, column=0, columnspan=4, sticky='we', pady=(6, 2))
    fr_est = ttk.Frame(tp)
    fr_est.grid(row=6, column=0, columnspan=4, sticky='we')
    txt_est = tk.Text(fr_est, height=20, width=46, font=("Courier New", 9), wrap='word')
    sb_est = ttk.Scrollbar(fr_est, command=txt_est.yview)
    txt_est.configure(yscrollcommand=sb_est.set)
    sb_est.pack(side='right', fill='y')
    txt_est.pack(side='left', fill='both', expand=True)
    txt_est.insert('1.0', "Generá la geometría y tocá 'Estimar' para ver cuánto tarda en llegar\n"
                          "a Ae1/Ae3 la superficie y el centro con la primera etapa de calentamiento.")
    txt_est.configure(state='disabled')
    refrescar_tv()

    # --- Abajo: acciones ---
    abajo = ttk.Frame(izq)
    abajo.pack(fill='x', pady=4)
    var_hover = tk.BooleanVar(value=True)
    ttk.Checkbutton(abajo, text="Mostrar valores al pasar el mouse", variable=var_hover).pack(anchor='w')
    btn_geo = ttk.Button(abajo, text="1) Generar geometría y malla")
    btn_geo.pack(fill='x', pady=2)
    btn_calc = ttk.Button(abajo, text="2) Calcular")
    btn_calc.pack(fill='x', pady=2)
    btn_guardar = ttk.Button(abajo, text="Guardar tabla")
    btn_guardar.pack(fill='x', pady=2)
    barra = ttk.Progressbar(abajo, mode='indeterminate')
    barra.pack(fill='x', pady=2)
    estado = ttk.Label(abajo, text="", foreground='darkred', wraplength=280, justify='left')
    estado.pack(anchor='w')

    # --- Pestañas de resultados ---
    pest = {}

    def nueva_pestaña(nombre, controles=None):
        fr = ttk.Frame(der)
        der.add(fr, text=nombre)
        if controles:
            barra_c = ttk.Frame(fr)
            barra_c.pack(fill='x')
            controles(barra_c)
        fig = Figure(figsize=(9.5, 6.5), dpi=100)
        ax = fig.add_subplot(111)
        canvas = FigureCanvasTkAgg(fig, master=fr)
        NavigationToolbar2Tk(canvas, fr)
        canvas.get_tk_widget().pack(fill='both', expand=True)
        pest[nombre] = {'fig': fig, 'ax': ax, 'canvas': canvas}
        return pest[nombre]

    st = {}   # estado del cálculo: geo, res, fr, ...

    nueva_pestaña("Geometría")

    def ctl_temp(b):
        ttk.Label(b, text="Mostrar").pack(side='left')
        cbm = ttk.Combobox(b, values=['T en el instante', 'T máxima alcanzada'], state='readonly', width=18)
        cbm.set('T en el instante'); cbm.pack(side='left', padx=4)
        sc = ttk.Scale(b, from_=0, to=1, orient='horizontal', length=420)
        sc.pack(side='left', padx=6)
        lab = ttk.Label(b, text="t = –"); lab.pack(side='left')
        bplay = ttk.Button(b, text="▶", width=3); bplay.pack(side='left', padx=(10, 2))
        ttk.Label(b, text="Velocidad").pack(side='left')
        cbv = ttk.Combobox(b, values=['Lenta', 'Normal', 'Rápida'], state='readonly', width=7)
        cbv.set('Normal'); cbv.pack(side='left', padx=4)
        st['temp_ctl'] = (cbm, sc, lab)
        st['play'] = {'btn': bplay, 'vel': cbv, 'on': False}

        def reanclar(*_):
            import time
            pl = st['play']
            if pl['on']:
                pl['t0'], pl['f0'] = time.time(), float(sc.get())
        cbv.bind('<<ComboboxSelected>>', reanclar)
        cbm.bind('<<ComboboxSelected>>', lambda *_: dibujar_temp())
        sc.configure(command=lambda *_: dibujar_temp())
    nueva_pestaña("Temperatura", ctl_temp)

    def ctl_fases(b):
        ttk.Label(b, text="Mapa de").pack(side='left')
        cbf = ttk.Combobox(b, values=[n for _, n in MAPAS], state='readonly', width=22)
        cbf.set('Martensita'); cbf.pack(side='left', padx=4)
        st['cb_fase'] = cbf
        cbf.bind('<<ComboboxSelected>>', lambda *_: dibujar_fases())
    nueva_pestaña("Fases", ctl_fases)

    def ctl_curvas(b):
        ttk.Label(b, text="Sondas z,r (mm) separadas por ;").pack(side='left')
        es = ttk.Entry(b, width=40); es.pack(side='left', padx=4)
        vlog = tk.BooleanVar(value=False)
        ttk.Checkbutton(b, text="Tiempo log", variable=vlog, command=lambda: dibujar_curvas()).pack(side='left')
        ttk.Label(b, text="Ver desde etapa").pack(side='left', padx=(8, 0))
        cbe = ttk.Combobox(b, values=['1'], state='readonly', width=18)
        cbe.current(0); cbe.pack(side='left', padx=4)
        cbe.bind('<<ComboboxSelected>>', lambda *_: dibujar_curvas())
        ttk.Button(b, text="Actualizar", command=lambda: (dibujar_curvas(), dibujar_tabla())).pack(side='left', padx=4)
        st['e_sondas'], st['vlog'], st['cb_etapa'] = es, vlog, cbe
    nueva_pestaña("Curvas T(t)", ctl_curvas)

    def ctl_perfil(b):
        ttk.Label(b, text="z (mm)").pack(side='left')
        ez = ttk.Entry(b, width=8); ez.pack(side='left', padx=4)
        ttk.Label(b, text="Umbral martensita (%)").pack(side='left')
        eu = ttk.Entry(b, width=6); eu.insert(0, "50"); eu.pack(side='left', padx=4)
        ttk.Button(b, text="Actualizar", command=lambda: (dibujar_perfil(), dibujar_tabla())).pack(side='left', padx=4)
        st['e_z'], st['e_umbral'] = ez, eu
    nueva_pestaña("Perfil", ctl_perfil)

    fr_tab = ttk.Frame(der); der.add(fr_tab, text="Tabla")
    txt = tk.Text(fr_tab, font=("Courier New", 10)); txt.pack(fill='both', expand=True)
    fr_fu = ttk.Frame(der); der.add(fr_fu, text="Fuentes")
    txt_fu = tk.Text(fr_fu, font=("Courier New", 10), wrap='word')
    sb = ttk.Scrollbar(fr_fu, command=txt_fu.yview); txt_fu.configure(yscrollcommand=sb.set)
    sb.pack(side='right', fill='y'); txt_fu.pack(fill='both', expand=True)
    txt_fu.insert('1.0', FUENTES); txt_fu.configure(state='disabled')

    # ---------------- utilidades ----------------
    def leer_material():
        comp = {el: float(campos[el].get()) for el in ['C', 'Mn', 'Si', 'Ni', 'Cr', 'Mo', 'Co']}
        v = {k: float(campos[k].get()) for k in ['G', 'k', 'rho', 'cp', 'T0', 'vnorm', 'dAc', 'ha', 'epsa', 'Ta',
                                                  'Tav', 'Tcorte']}
        return comp, v

    def limpiar(nombre):
        p = pest[nombre]
        p['fig'].clear()
        p['ax'] = p['fig'].add_subplot(111)
        p['guia'] = None
        p['anot'] = None
        p['cs'] = None
        p['modo'] = None
        return p

    def dibujar_geo():
        p = limpiar("Geometría")
        plot_geometria(p['ax'], st['geo'], var_malla.get())
        p['fig'].tight_layout(); p['canvas'].draw()

    def dibujar_temp():
        if 'res' not in st:
            return
        cbm, sc, lab = st['temp_ctl']
        p = pest["Temperatura"]
        t = st['res']['t']
        if 'Tlim' not in st['res']:
            st['res']['Tlim'] = (float(st['res']['T'].min()), float(st['res']['T'].max()))
        lo, hi = st['res']['Tlim']       # escala fija para todo el proceso
        if cbm.get() == 'T máxima alcanzada':
            p = limpiar("Temperatura")
            v = st['fr']['Tmax']
            lab.config(text="")
            p['valores'] = v
            plot_mapa(p['ax'], p['fig'], st['geo'], v, 'T máxima alcanzada', '°C', cmap='inferno')
            p['cs'] = None
            p['fig'].tight_layout(); p['canvas'].draw_idle()
            return
        i = int(round(float(sc.get()) * (len(t) - 1)))
        v = st['res']['T'][i]
        et = st['res']['etapas'][st['res']['etapa'][i]]
        titulo = f"T en t = {t[i]:.2f} s ({TIPOS[et['tipo']]})"
        lab.config(text=f"t = {t[i]:.2f} s")
        p['valores'] = v
        if p.get('cs') is not None and p.get('modo') == 'inst':
            # camino rápido (reproducción): solo se redibuja el contorno
            p['cs'].remove()
            p['cs'] = p['ax'].tricontourf(p['tr'], np.concatenate([v, v]), levels=p['niveles'], cmap='inferno')
            p['ax'].set_title(titulo, fontsize=10)
            p['canvas'].draw_idle()
            return
        p = limpiar("Temperatura")
        p['valores'] = v
        p['cs'], p['niveles'], p['tr'] = plot_mapa(p['ax'], p['fig'], st['geo'], v, titulo, '°C', lo, hi,
                                                   cmap='inferno')
        p['modo'] = 'inst'
        p['fig'].tight_layout(); p['canvas'].draw_idle()

    def dibujar_fases():
        if 'fr' not in st:
            return
        nom = st['cb_fase'].get()
        clave = [k for k, n in MAPAS if n == nom][0]
        p = limpiar("Fases")
        v = valor_mapa(st['fr'], clave)
        if clave == 'Tmax':
            plot_mapa(p['ax'], p['fig'], st['geo'], v, nom, '°C', cmap='inferno')
        else:
            v = v * 100
            plot_mapa(p['ax'], p['fig'], st['geo'], v, nom, '%', 0, 100)
        p['valores'] = v
        p['fig'].tight_layout(); p['canvas'].draw_idle()

    def leer_sondas():
        txt_s = st['e_sondas'].get().strip()
        pts = []
        for parte in txt_s.split(';'):
            if parte.strip():
                z, r = [float(x) for x in parte.split(',')]
                pts.append((z, r))
        return pts

    def sondas_actuales():
        pts = leer_sondas()
        pw = P.sonda_pesos(st['geo'], pts)
        return [(f"z={z:g}, r={r:g}", w) for (z, r), w in zip(pts, pw)]

    def dibujar_curvas():
        if 'res' not in st:
            return
        p = limpiar("Curvas T(t)")
        try:
            sond = sondas_actuales()
        except ValueError:
            estado.config(text="Sondas: formato z,r; z,r (mm)")
            return
        st['sondas'] = sond
        plot_curvas(p['ax'], st['res'], sond, st['comp'], st['vlog'].get(), st['cb_etapa'].current())
        p['fig'].tight_layout(); p['canvas'].draw_idle()

    def dibujar_perfil():
        if 'fr' not in st:
            return
        p = limpiar("Perfil")
        z = float(st['e_z'].get())
        st['perf'] = P.perfil_radial(st['geo'], st['fr'], z)
        st['z_perf'] = z
        plot_perfil(p['ax'], st['perf'], z, float(st['e_umbral'].get()))
        p['fig'].tight_layout(); p['canvas'].draw_idle()

    def dibujar_tabla():
        if 'fr' not in st:
            return
        txt.delete('1.0', 'end')
        txt.insert('1.0', texto_tabla(st['geo'], st['etapas'], st['res'], st['fr'], st['comp'], st['G'],
                                      st['fr0'], st['perf'], st['z_perf'], float(st['e_umbral'].get()),
                                      st.get('sondas', []), st.get('term')))

    # ---------------- reproducción del visor de temperatura ----------------
    def tick_play():
        import time
        pl = st['play']
        if not pl['on'] or 'res' not in st:
            return
        cbm, sc, lab = st['temp_ctl']
        dur = {'Lenta': 40.0, 'Normal': 15.0, 'Rápida': 6.0}[pl['vel'].get()]   # s de reproducción
        frac = pl['f0'] + (time.time() - pl['t0']) / dur
        if frac >= 1.0:
            sc.set(1.0)
            pl['on'] = False
            pl['btn'].configure(text="▶")
            return
        sc.set(frac)
        root.update_idletasks()
        root.after(30, tick_play)

    def alternar_play():
        if 'res' not in st:
            return
        pl = st['play']
        cbm, sc, lab = st['temp_ctl']
        if not pl['on']:
            if cbm.get() != 'T en el instante':
                cbm.set('T en el instante')
            if float(sc.get()) >= 0.999:
                sc.set(0.0)
            import time
            pl['on'] = True
            pl['t0'], pl['f0'] = time.time(), float(sc.get())
            pl['btn'].configure(text="⏸")
            tick_play()
        else:
            pl['on'] = False
            pl['btn'].configure(text="▶")
    st['play']['btn'].configure(command=alternar_play)

    # ---------------- estimación del calentamiento ----------------
    def escribir_est(texto):
        txt_est.configure(state='normal')
        txt_est.delete('1.0', 'end')
        txt_est.insert('1.0', texto)
        txt_est.configure(state='disabled')

    def estimar():
        if 'geo' not in st:
            messagebox.showinfo("Falta geometría", "Primero generá la geometría y la malla.")
            return
        try:
            comp, v = leer_material()
        except ValueError:
            messagebox.showerror("Error", "Revisá los datos del material.")
            return
        compc = A.completar_comp(comp)
        Ae1, Ae3 = s.Ae1_Calc(compc) + v['dAc'], s.Ae3_Calc(compc) + v['dAc']
        geo, ets = st['geo'], [dict(e) for e in etapas]
        pts, _ = sondas_por_defecto(geo, ets)
        pts = [pts[0], pts[2]]               # superficie y centro
        escribir_est("Calculando...")

        def trabajo(msg):
            th = P.Termico(geo, v['k'], v['rho'], v['cp'])
            return P.estimar_calentamiento(th, ets, v['T0'], {'h': v['ha'], 'T': v['Ta'], 'eps': v['epsa']},
                                           pts, Ae1, Ae3, v['Tcorte'])

        def listo(r):
            if r is None:
                escribir_est("No hay etapa de calentamiento (horno, inducción o llama).")
                return
            e = ets[r['etapa']]
            L = [f"Etapa {r['etapa'] + 1}: {TIPOS[e['tipo']]} ({desc_etapa(e)[3] or '-'}), "
                 f"cargada {r['dur']:g} s"]
            if r['corte']:
                L += ["", r['corte']]
                escribir_est("\n".join(L))
                return
            fmt = lambda x: "no llega" if x is None else f"{x:.1f} s"
            L.append(f"Ae1 = {Ae1:.0f} °C   Ae3 = {Ae3:.0f} °C" + (f"  (ΔAc {v['dAc']:+g})" if v['dAc'] else ""))
            for (z, rr), nom, c in zip(pts, ['Superficie', 'Centro'], r['puntos']):
                L.append("")
                if c is None:
                    L.append(f"{nom}: fuera de la pieza")
                    continue
                L.append(f"{nom} (z={z:g}, r={rr:g} mm)")
                L.append(f"  llega a Ae1: {fmt(c['Ae1'])}   a Ae3: {fmt(c['Ae3'])}")
                L.append(f"  T al terminar la etapa: {c['T_fin']:.0f} °C")
            sup, cen = r['puntos']
            L.append("")
            superficial = e['tipo'] in ('induccion', 'llama')
            ref, nref = (sup, 'La superficie') if superficial else (cen, 'El centro')
            if ref and ref['Ae3'] is not None:
                ok = "alcanza" if ref['Ae3'] <= r['dur'] else "NO alcanza"
                L.append(f"{nref} supera Ae3 a los {ref['Ae3']:.1f} s:")
                L.append(f"la duración cargada ({r['dur']:g} s) {ok}.")
            elif ref:
                L.append(f"{nref} no llega a Ae3 (T máx {ref['T_max']:.0f} °C).")
            if superficial and cen and cen['Ae3'] is not None and cen['Ae3'] <= r['dur']:
                L.append("Ojo: el centro también austeniza (temple pasante).")
            if not superficial:
                L.append("Permanencia adicional: a criterio (no modelado).")
            if r.get('corte_t') is not None:
                L.append(f"Se alcanzó T corte a los {r['corte_t']:.1f} s; la estimación se cortó ahí.")
            L.append("")
            L.append("Aprox.: Ae1/Ae3 de equilibrio (+ΔAc), sin cinética de austenización.")
            escribir_est("\n".join(L))
        en_hilo(trabajo, listo)
    btn_est.configure(command=estimar)

    # ---------------- hover ----------------
    def al_mover(ev, nombre):
        p = pest[nombre]
        ax, canvas = p['ax'], p['canvas']
        if not var_hover.get() or ev.inaxes is not ax or ev.xdata is None:
            ocultar = False
            for k in ('anot', 'guia'):
                if p.get(k) is not None and p[k].get_visible():
                    p[k].set_visible(False); ocultar = True
            if ocultar:
                canvas.draw_idle()
            return
        texto = None
        x, y = ev.xdata, ev.ydata
        if nombre in ("Temperatura", "Fases", "Geometría") and 'geo' in st:
            g = st['geo']
            zz, rr = g['z'] * 1000, g['r'] * 1000
            j = int(np.argmin(np.hypot(zz - x, rr - abs(y))))
            if np.hypot(zz[j] - x, rr[j] - abs(y)) < 0.05 * max(g['L'], 1):
                lin = [f"z = {zz[j]:.1f} mm, r = {rr[j]:.1f} mm"]
                if nombre == "Geometría":
                    c = int(P_cara_cercana(j))
                    lin.append(f"Cara {c}: {[f['desc'] for f in g['caras'] if f['id'] == c][0]}")
                if 'fr' in st and nombre in ("Fases", "Temperatura"):
                    if nombre == "Temperatura":
                        lin.append(f"T = {p['valores'][j]:.0f} °C")
                    lin.append(f"T máx = {st['fr']['Tmax'][j]:.0f} °C, austenizado {st['fr']['aus'][j]*100:.0f} %")
                    lin += [f"{NOMBRES[q]}: {st['fr'][q][j]*100:.0f} %" for q in FASES + ['a'] if st['fr'][q][j] > 0.005]
                texto = "\n".join(lin)
        elif nombre == "Curvas T(t)" and 'res' in st:
            t = st['res']['t']
            lin = [f"t = {x:.3g} s"]
            for etq, pw in st.get('sondas', []):
                if pw is not None:
                    n, w = pw
                    lin.append(f"{etq}: {np.interp(x, t, st['res']['T'][:, n] @ w):.0f} °C")
            texto = "\n".join(lin)
        elif nombre == "Perfil" and 'perf' in st and len(st['perf']['prof']):
            d = st['perf']['prof']
            i = int(np.argmin(abs(d - x)))
            lin = [f"profundidad = {d[i]:.2f} mm", f"austenizado {st['perf']['aus'][i]*100:.0f} %"]
            lin += [f"{NOMBRES[q]}: {st['perf'][q][i]*100:.0f} %" for q in FASES + ['a'] if st['perf'][q][i] > 0.005]
            texto = "\n".join(lin)
        if not texto:
            return
        if p.get('anot') is None or p['anot'] not in ax.texts:
            p['anot'] = ax.annotate("", xy=(0, 0), xytext=(12, 12), textcoords='offset points', fontsize=8,
                                    zorder=20, bbox=dict(boxstyle='round', fc='white', ec='gray', alpha=0.95))
        if nombre in ("Curvas T(t)", "Perfil") and (p.get('guia') is None or p['guia'] not in ax.lines):
            p['guia'] = ax.axvline(x, color='k', lw=0.8, alpha=0.6, zorder=19)
        a = p['anot']
        bb = ax.bbox
        derecha = ev.x > bb.x0 + 0.6 * bb.width
        arriba = ev.y > bb.y0 + 0.6 * bb.height
        a.set_position((-12 if derecha else 12, -12 if arriba else 12))
        a.set_ha('right' if derecha else 'left'); a.set_va('top' if arriba else 'bottom')
        a.xy = (x, y); a.set_text(texto); a.set_visible(True)
        if p.get('guia') is not None:
            p['guia'].set_xdata([x, x]); p['guia'].set_visible(True)
        canvas.draw_idle()

    def P_cara_cercana(j):
        if 'term' in st:
            return st['term'].cara_mas_cercana[j]
        g = st['geo']
        zz, rr = g['z'] * 1000, g['r'] * 1000
        best, cid = 1e99, 0
        for f in g['caras']:
            sg = f['segs'].ravel()
            dd = np.min(np.hypot(zz[sg] - zz[j], rr[sg] - rr[j]))
            if dd < best:
                best, cid = dd, f['id']
        return cid

    for nombre in pest:
        pest[nombre]['canvas'].mpl_connect('motion_notify_event', lambda ev, n=nombre: al_mover(ev, n))

    # ---------------- acciones ----------------
    def en_hilo(trabajo, al_terminar):
        barra.start(10)
        btn_geo.state(['disabled']); btn_calc.state(['disabled'])
        cola = {}

        def correr():
            try:
                cola['ok'] = trabajo(lambda m: cola.__setitem__('msg', m))
            except Exception as ex:
                cola['err'] = ex

        th = threading.Thread(target=correr, daemon=True)
        th.start()

        def revisar():
            if 'msg' in cola:
                estado.config(text=cola.pop('msg'))
            if th.is_alive():
                root.after(200, revisar)
                return
            barra.stop()
            btn_geo.state(['!disabled']); btn_calc.state(['!disabled'])
            if 'err' in cola:
                estado.config(text=f"Error: {cola['err']}")
                return
            al_terminar(cola.get('ok'))
        revisar()

    def generar_geo():
        try:
            hmax, hsup, band = (float(campos[k].get()) for k in ('hmax', 'hsup', 'band'))
            eje = None if cb_eje.get() == 'Automático' else cb_eje.get()
            if var_origen.get() == 'tramos':
                tramos = []
                for parte in e_tramos.get().replace(';', ',').split(','):
                    if parte.strip():
                        D, L = parte.lower().replace('×', 'x').split('x')
                        tramos.append((float(D), float(L)))
                origen, dato = 'tramos', tramos
            else:
                if not ruta_step.get():
                    messagebox.showerror("Error", "Elegí un archivo STEP.")
                    return
                origen, dato = 'step', ruta_step.get()
        except ValueError:
            messagebox.showerror("Error", "Tramos: formato DxL separados por coma (ej. 30x40, 40x60).")
            return
        estado.config(text="Generando geometría y malla...")

        def trabajo(msg):
            return P.preparar_geometria(origen, dato, hmax, hsup, band, eje)

        def listo(geo):
            for k in ('res', 'fr', 'perf', 'term'):
                st.pop(k, None)
            st['geo'] = geo
            lb_caras.delete(0, 'end')
            for f in geo['caras']:
                lb_caras.insert('end', f"{f['id']}: {f['desc']}")
            poner_sondas_auto(geo, etapas)
            dibujar_geo()
            der.select(0)
            estado.config(text=f"Malla: {len(geo['r'])} nodos, {len(geo['tri'])} triángulos. "
                               f"Eje {geo['eje']}. Revisá las caras y cargá el proceso.")
        en_hilo(trabajo, listo)

    def poner_sondas_auto(geo, ets):
        pts, zm = sondas_por_defecto(geo, ets)
        txt_s = "; ".join(f"{z:g},{r:g}" for z, r in pts)
        st['e_sondas'].delete(0, 'end'); st['e_sondas'].insert(0, txt_s)
        st['e_z'].delete(0, 'end'); st['e_z'].insert(0, f"{zm:g}")
        st['auto'] = (txt_s, f"{zm:g}")

    def calcular():
        if 'geo' not in st:
            messagebox.showinfo("Falta geometría", "Primero generá la geometría y la malla.")
            return
        if not etapas:
            messagebox.showinfo("Falta proceso", "Cargá al menos una etapa.")
            return
        try:
            comp, v = leer_material()
        except ValueError:
            messagebox.showerror("Error", "Revisá los datos del material.")
            return
        ids = [f['id'] for f in st['geo']['caras']]
        for e in etapas:
            if e['caras'] != 'todas' and any(c not in ids for c in e['caras']):
                messagebox.showerror("Error", f"Etapa {TIPOS[e['tipo']]}: hay caras que no existen (caras: {ids}).")
                return
        geo, ets = st['geo'], [dict(e) for e in etapas]

        def trabajo(msg):
            msg("Armando el modelo térmico...")
            th = P.Termico(geo, v['k'], v['rho'], v['cp'])
            msg("Resolviendo temperaturas...")
            t, TT, ei = th.simular(ets, v['T0'], {'h': v['ha'], 'T': v['Ta'], 'eps': v['epsa']}, msg,
                                   T_corte=v['Tcorte'])
            msg("Microestructura inicial...")
            fr0 = P.micro_normalizado(comp, v['G'], v['vnorm'])
            msg(f"Metalurgia en {TT.shape[1]} nodos (puede tardar)...")
            fr = P.metalurgia(comp, v['G'], t, TT, fr0, v['dAc'], msg)
            return th, {'t': t, 'T': TT, 'etapa': ei, 'etapas': ets, 'Tav': v['Tav']}, fr, fr0, comp, v['G']

        def listo(r):
            th, res, fr, fr0, comp, G = r
            st['play']['on'] = False
            st['play']['btn'].configure(text="▶")
            st.update(term=th, res=res, fr=fr, fr0=fr0, comp=comp, G=G, etapas=res['etapas'])
            # si el usuario no tocó las sondas automáticas, ubicarlas sobre la zona calentada
            if st.get('auto') == (st['e_sondas'].get(), st['e_z'].get()):
                poner_sondas_auto(st['geo'], res['etapas'])
            st['cb_etapa'].configure(values=[f"{i}. {TIPOS[e['tipo']]}" for i, e in enumerate(res['etapas'], 1)])
            st['cb_etapa'].current(0)
            dibujar_temp(); dibujar_fases(); dibujar_curvas(); dibujar_perfil(); dibujar_tabla()
            der.select(2)
            aviso = ""
            if fr['Tmax'].max() > res['Tav']:
                jj = int(np.argmax(fr['Tmax']))
                aviso = (f"Aviso: T máx = {fr['Tmax'].max():.0f} °C > {res['Tav']:g} °C en "
                         f"z = {st['geo']['z'][jj]*1000:.1f} mm, r = {st['geo']['r'][jj]*1000:.1f} mm "
                         f"(posible sobrecalentamiento). ")
            fin = res['T'][-1]
            if fin.max() > s.Ms_Calc(A.completar_comp(comp)) and (fr['aus'] > 0).any():
                aviso += "Aviso: al final quedan puntos por encima de Ms; alargar la última etapa."
            estado.config(text=aviso or "Listo.")
        en_hilo(trabajo, listo)

    def guardar():
        if 'fr' not in st:
            return
        ruta = filedialog.asksaveasfilename(defaultextension=".txt", filetypes=[("Texto", "*.txt")])
        if ruta:
            with open(ruta, 'w', encoding='utf-8') as fh:
                fh.write(txt.get('1.0', 'end'))

    btn_geo.configure(command=generar_geo)
    btn_calc.configure(command=calcular)
    btn_guardar.configure(command=guardar)
    root.mainloop()


if __name__ == "__main__":
    main()
