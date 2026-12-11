"""
cct_app.py - CCT + TTT + temple de eje cilíndrico, sobre el modelo de Collins et al.
(Metals 2023, 13(7), 1168; github.com/JoshUoM/Steel-CCT-Predictor).

Poner este archivo en la misma carpeta que steel_cct_predictor.py y correr:
    python cct_app.py

Qué agrega respecto del original:
  - transformar_ruta(): mismo algoritmo de Collins, pero sobre una curva T(t)
    cualquiera (dt variable en lugar de dt = 1/velocidad). Con enfriamiento
    lineal reproduce exactamente al original.
  - enfriar_eje(): conducción radial transitoria 1D en un cilindro infinito,
    convección h en la superficie (Euler implícito, volúmenes finitos).
  - calcular_ttt(): curvas isotérmicas de inicio/fin con las mismas ecuaciones
    de Li que usa el programa.

SUPUESTOS (marcados también en la ventana):
  - Propiedades térmicas k, rho, cp constantes; h constante.
  - Sin calor latente de transformación.
  - Cilindro infinito (sin efecto de extremos).
  - TTT: cada fase como curva C independiente, sin partición de carbono.
"""

import math
import numpy as np
from scipy.integrate import quad
from scipy.linalg import solve_banded

import steel_cct_predictor as s

# --- Correcciones sobre el archivo original (por si no se editó a mano) ---
if not hasattr(s.integrate, "trapz"):
    s.integrate.trapz = s.integrate.trapezoid


def _T0_Calc_corregido(comp):
    """Igual a T0_Calc original, con el return fuera del lazo (suma todos los aleantes)."""
    dTM = {'Si': -3, 'Mn': -37.5, 'Ni': -6, 'Mo': -26, 'Cr': -19, 'V': -44, 'Co': 19.5, 'Al': 8, 'Cu': 4.5}
    dTNM = {'Si': 0, 'Mn': -39.5, 'Ni': -18, 'Mo': -17, 'Cr': -18, 'V': -32, 'Co': 16, 'Al': 15, 'Cu': -11.5}
    To = 970 - (80 * s.mass2mole(comp)['C'] * 100) - 273.15
    for e in s.mass2mole(comp).keys():
        if e in dTM.keys():
            dTsub = s.mass2mole(comp)[e] * 100 * ((7 * dTNM[e]) + (-1 * dTM[e])) / (7 - 1)
            To = To - dTsub
    return To


s.T0_Calc = _T0_Calc_corregido

ELEMENTOS = ['C', 'Si', 'Mn', 'Ni', 'Cr', 'Mo', 'V', 'Cu', 'Al', 'Ti', 'Co', 'W', 'P', 'As']
FASES = ['f', 'p', 'bu', 'bl', 'm']
COLORES = {'f': 'steelblue', 'p': 'mediumorchid', 'b': 'chocolate', 'bu': 'sandybrown',
           'bl': 'chocolate', 'm': 'mediumseagreen', 'a': 'lightgray'}
NOMBRES = {'f': 'Ferrita', 'p': 'Perlita', 'bu': 'Bainita sup.', 'bl': 'Bainita inf.',
           'm': 'Martensita', 'a': 'Austenita ret.'}

_SX = None


def _tabla_SX():
    global _SX
    if _SX is None:
        _SX = {}
        for X in np.linspace(0.01, 0.99, 99):
            _SX[round(X, 2)] = quad(s.SX_eq, 0, round(X, 2))[0]
    return _SX


def completar_comp(comp):
    c = dict(comp)
    for e in ELEMENTOS:
        c.setdefault(e, 0)
    return c


# =====================================================================
# 1) Transformación sobre una curva T(t) cualquiera (algoritmo de Collins)
# =====================================================================
def transformar_ruta(comp_in, G, t_ruta, T_ruta, Tfinish=None):
    """
    Aplica el lazo de Steel_CCT_Calculator a una curva de enfriamiento T(t).
    t_ruta, T_ruta: arrays, T decreciente (se fuerza monótona). Debe arrancar >= Ae3.
    La ruta se remuestrea en pasos de 1 °C como el original; dt de cada paso =
    tiempo que tarda la curva en bajar ese 1 °C.
    Devuelve dict con temperaturas ('Ts') y tiempos desde Ae3 ('ts') de cada 1 %
    formado, y la austenita retenida 'Xa'.
    """
    comp = completar_comp(comp_in)
    SX = _tabla_SX()
    G = float(G)

    t_ruta = np.asarray(t_ruta, float)
    T_ruta = np.minimum.accumulate(np.asarray(T_ruta, float))
    Ae3i, Ae1i, PC = s.Ae3_Calc(comp), s.Ae1_Calc(comp), s.PC_Calc(comp)
    if T_ruta[0] < Ae3i:
        raise ValueError(f"La curva arranca en {T_ruta[0]:.0f} °C, debajo de Ae3 = {Ae3i} °C")

    Tmin = T_ruta.min()
    n = int(Ae3i - math.ceil(Tmin)) + 1
    temp = Ae3i - np.arange(n, dtype=float)          # Ae3i, Ae3i-1, ..., ceil(Tmin)
    Tr, tr = T_ruta[::-1], t_ruta[::-1]              # creciente para interp
    t_T = np.interp(temp, Tr, tr)
    t_T1 = np.interp(np.minimum(temp + 1, Tr[-1]), Tr, tr)
    dts = np.maximum(t_T - t_T1, 0.0)
    t_rel = t_T - t_T[0]                             # tiempo desde que cruza Ae3

    Ts = {ph: [] for ph in ['f', 'p', 'b', 'bu', 'bl', 'm', 'a']}
    ts = {ph: [] for ph in ['f', 'p', 'b', 'bu', 'bl', 'm']}
    latest_trans = Ae3i
    compi = comp.copy()
    Xa, Xf, Xp, Xb, Xbu, Xbl, Xm = 0.99, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01
    XaF, XaU, XaL = 0.99, 0.99, 0.99
    Cbu, Cbl, sf, sbu, sbl = compi['C'], compi['C'], 0.03, 0.03, 0.27
    Xa0, dTm = 1, 0

    def evento(ph, i):
        Ts[ph].append(round(temp[i], 1))
        ts[ph].append(t_rel[i])

    while Xa > 0:
        Xa_current = Xa
        if Xf == 0.01:
            Ae3, FC = s.Ae3_Calc(compi), s.FC_Calc(compi)
        if Xb == 0.01:
            Bs, BC = s.Bs_Calc(compi), s.BC_Calc(compi)
        Ms = s.Ms_Calc(compi)
        To = s.T0_Calc(compi)
        Acm = s.Acm_Calc(compi)
        rf, rp, rb = 0.0, 0.0, 0.0
        hubo_evento = False

        for i in range(n):
            T, dt = temp[i], dts[i]
            if Xa != Xa_current:
                hubo_evento = True
                break
            # FERRITA
            if T <= Ae3 and T > Acm and Xp == 0.01 and Xb == 0.01 and Xm == 0.01 \
                    and Xf <= s.maxf(comp, T, sf) and Xa > 0:
                den = (2 ** (0.41 * G)) * ((Ae3 - T) ** 3) * math.exp(-27500 / (1.987 * (T + 273.15)))
                if den > 0:
                    rf += dt / ((FC / den) * SX[round(Xf, 2)])
                if rf >= 1.00:
                    evento('f', i)
                    latest_trans = T
                    compi['C'] = (comp['C'] + ((Xf) * (comp['C'] - sf)) / ((1 - Xf) * XaF))
                    Cbu, Cbl = compi['C'], compi['C']
                    Xf += 0.01
                    Xa -= 0.01
                    XaU, XaL = Xa, Xa
            # PERLITA
            if T <= Ae1i and Xb == 0.01 and Xm == 0.01 and Xa > 0:
                den = (2 ** (0.32 * G)) * ((Ae1i - T) ** 3) * math.exp(-27500 / (1.987 * (T + 273.15)))
                if den > 0:
                    rp += dt / ((PC / den) * SX[round(Xp, 2)])
                if rp >= 1.00 and T <= latest_trans and T <= min(Acm, s.Ae3_Calc(compi)):
                    evento('p', i)
                    latest_trans = T
                    Xp += 0.01
                    Xa -= 0.01
            # BAINITA
            if T <= Bs and T < To and Xm == 0.01 and Xa > 0:
                den = (2 ** (0.29 * G)) * ((Bs - T) ** 2) * math.exp(-27500 / (1.987 * (T + 273.15)))
                if den > 0:
                    rb += dt / ((BC / den) * SX[round(Xb, 2)])
                if rb >= 1.00 and T <= latest_trans:
                    evento('b', i)
                    latest_trans = T
                    if s.t_theta(compi, T) >= s.t_diff(compi, T):
                        Xa0 = 1
                        C_aust_u = (Cbu + (Xbu * (Cbu - sbu) / ((1 - Xbu) * XaU)))
                        Cbl = C_aust_u
                        XaL = Xa - 0.01
                        compi['C'] = Cbl
                        evento('bu', i)
                        Xbu += 0.01
                    else:
                        C_aust_l = (Cbl + (Xbl * (Cbl - sbl) / ((1 - Xbl) * XaL)))
                        compi['C'] = C_aust_l
                        evento('bl', i)
                        Xbl += 0.01
                    Xb += 0.01
                    Xa -= 0.01
            # MARTENSITA
            if T <= Ms:
                if Xm == 0.01:
                    Xa0 = Xa
                    dTm = 215 * Xa0
                    evento('m', i)
                    Xm += 0.01
                    Xa -= 0.01
                else:
                    k = -np.log(0.01) / (dTm)
                    TM = Ms + (1 / k) * np.log(1 - (Xm / (Xa0 + 0.01)))
                    if round(T, 0) == round(TM, 0):
                        evento('m', i)
                        Xm += 0.01
                        Xa -= 0.01
            if Tfinish is not None and T <= Tfinish and Xa > 0:
                Xa = 0
                Ts['a'].append(round(T, 1))
                hubo_evento = True
                break
        # Si se recorrió toda la curva sin formar nada más, lo que queda es austenita retenida
        if not hubo_evento and Xa == Xa_current:
            break

    return {'Ts': Ts, 'ts': ts, 'Ae3': Ae3i, 'Ae1': Ae1i}


def fracciones(res):
    """Fracciones finales (misma convención que CCT_Fractions: 1 punto = 1 %)."""
    fr = {ph: len(res['Ts'][ph]) / 100 for ph in FASES}
    fr['a'] = abs(round(0.99 - sum(fr.values()), 2))
    return fr


def ruta_lineal(Ae3i, r, T_ini=None, T_fin=0.0):
    T_ini = Ae3i + 1 if T_ini is None else T_ini
    T = np.array([T_ini, T_fin], float)
    t = np.array([0.0, (T_ini - T_fin) / r])
    return t, T


def calcular_cct(comp, G, rates):
    comp = completar_comp(comp)
    Ae3i = s.Ae3_Calc(comp)
    out = {}
    for r in rates:
        t, T = ruta_lineal(Ae3i, r)
        out[r] = transformar_ruta(comp, G, t, T, Tfinish=0)
    return out


# =====================================================================
# 2) Enfriamiento de un eje: conducción radial 1D, convección en superficie
# =====================================================================
def enfriar_eje(D_mm, T_aust, T_inf, h, k, rho, cp, n_nodos=21, t_max=3600.0,
                dt0=1e-3, dt_max=1.0, crec=1.02):
    """
    Cilindro infinito de diámetro D, inicialmente a T_aust, sumergido en medio a T_inf.
    Volúmenes finitos, Euler implícito (incondicionalmente estable), paso de tiempo
    creciente geométrico de dt0 hasta dt_max.
    Devuelve r (m), t (s), T[t, nodo] (°C) y número de Biot (h·R/k).
    """
    R = D_mm / 2000.0
    N = int(n_nodos)
    r = np.linspace(0, R, N)
    dr = r[1] - r[0]
    r_in = np.concatenate(([0.0], r[1:] - dr / 2))
    r_out = np.concatenate((r[:-1] + dr / 2, [R]))
    V = (r_out ** 2 - r_in ** 2) / 2                    # volumen por unidad de largo y radián
    Kf = k * (r[:-1] + dr / 2) / dr                     # conductancia entre nodos i, i+1
    C = rho * cp * V

    T = np.full(N, float(T_aust))
    ts, Ts = [0.0], [T.copy()]
    t, dt = 0.0, dt0
    while t < t_max:
        dt = min(dt, dt_max, t_max - t)
        ab = np.zeros((3, N))
        diag = C / dt
        diag = diag.copy()
        diag[:-1] += Kf
        diag[1:] += Kf
        diag[-1] += h * R
        ab[1] = diag
        ab[0, 1:] = -Kf
        ab[2, :-1] = -Kf
        b = C / dt * T
        b[-1] += h * R * T_inf
        T = solve_banded((1, 1), ab, b)
        t += dt
        ts.append(t)
        Ts.append(T.copy())
        dt *= crec
        if T.max() - T_inf < 1.0:
            break
    return r, np.array(ts), np.array(Ts), h * R / k


def calcular_eje(comp, G, D_mm, T_aust, T_inf, h, k, rho, cp, n_nodos=21, t_max=3600.0):
    r, t, TT, Bi = enfriar_eje(D_mm, T_aust, T_inf, h, k, rho, cp, n_nodos, t_max)
    res = []
    for j in range(len(r)):
        res.append(transformar_ruta(comp, G, t, TT[:, j]))
    return {'r': r, 't': t, 'T': TT, 'Bi': Bi, 'res': res}


# =====================================================================
# 3) TTT isotérmica con las ecuaciones de Li del mismo programa
# =====================================================================
def calcular_ttt(comp, G):
    """
    Tiempo para X = 1 % y 99 % a cada temperatura, cada fase como curva C independiente:
        t(X,T) = Fc(comp) / [2^(aG) (ΔT)^n exp(-Q/RT)] * ∫0^X S(x) dx
    Ferrita: ΔT = Ae3 - T, n = 3, a = 0.41 | Perlita: ΔT = Ae1 - T, n = 3, a = 0.32
    Bainita: ΔT = Bs - T, n = 2, a = 0.29  | Q = 27500 cal/mol, R = 1.987 cal/mol/K
    Martensita (atérmica, como en el código): X = 1 - exp(-k (Ms - T)), k = ln(100)/215
    """
    comp = completar_comp(comp)
    SX = _tabla_SX()
    G = float(G)
    Ae3, Ae1 = s.Ae3_Calc(comp), s.Ae1_Calc(comp)
    Bs, Ms = s.Bs_Calc(comp), s.Ms_Calc(comp)
    FC, PC, BC = s.FC_Calc(comp), s.PC_Calc(comp), s.BC_Calc(comp)
    T = np.arange(Ae3 - 1, Ms, -1.0)
    arr = np.exp(-27500 / (1.987 * (T + 273.15)))
    out = {'T': T, 'Ae3': Ae3, 'Ae1': Ae1, 'Bs': Bs, 'Ms': Ms}

    def curva(Fc, a, dT, nexp, mask):
        base = np.full_like(T, np.nan)
        base[mask] = Fc / ((2 ** (a * G)) * dT[mask] ** nexp * arr[mask])
        return base

    tf = curva(FC, 0.41, Ae3 - T, 3, T < Ae3)
    tp = curva(PC, 0.32, Ae1 - T, 3, T < Ae1)
    tb = curva(BC, 0.29, Bs - T, 2, T < Bs)
    for nom, base in [('f', tf), ('p', tp), ('b', tb)]:
        out[nom + '_ini'] = base * SX[0.01]
        out[nom + '_fin'] = base * SX[0.99]
    kM = math.log(100) / 215
    out['M50'] = Ms - math.log(2) / kM
    out['M90'] = Ms - math.log(10) / kM
    return out


# =====================================================================
# Gráficos (sobre un Axes, para usarlos en la ventana o guardarlos)
# =====================================================================
def plot_cct(ax, comp, cct, rates, eje=None, nodos_eje=None):
    comp = completar_comp(comp)
    Ae3i, Ae1i = s.Ae3_Calc(comp), s.Ae1_Calc(comp)
    maxX = s.roundup(Ae3i / min(rates))
    ax.plot([0.1, maxX], [Ae3i, Ae3i], color='k', ls='--', lw=1.2)
    ax.text(maxX * 0.1, Ae3i - 12, f'$Ae_3$={Ae3i}°C', bbox={'facecolor': 'white'}, fontsize=9)
    ax.plot([0.1, maxX], [Ae1i, Ae1i], color='dimgray', ls='--', lw=1.2)
    ax.text(maxX * 0.2, Ae1i - 12, f'$Ae_1$={Ae1i}°C', bbox={'facecolor': 'white'}, fontsize=9)
    temp = np.arange(Ae3i - 1, 0, -1.0)
    for r in rates:
        ax.plot((Ae3i - temp) / r, temp, color='red', lw=0.6)
        ax.text((Ae3i - 250) / r, 25, f'{r}°C/s', bbox={'facecolor': 'white'}, fontsize=8)
        for ph in FASES:
            ax.scatter(cct[r]['ts'][ph], cct[r]['Ts'][ph], color=COLORES[ph], s=10, zorder=3)
    for ph in ['f', 'p', 'b', 'm']:
        ti = [cct[r]['ts'][ph][0] if cct[r]['ts'][ph] else np.nan for r in rates]
        Ti = [cct[r]['Ts'][ph][0] if cct[r]['Ts'][ph] else np.nan for r in rates]
        ax.plot(ti, Ti, color=COLORES[ph], lw=1.2)
    from matplotlib.patches import Patch
    leg = ax.legend(handles=[Patch(color=COLORES[ph], label=ph) for ph in FASES],
                    loc='lower left', fontsize=8)
    if eje is not None:
        ax.add_artist(leg)
        lineas = []
        for (j, etiqueta), ls in zip(nodos_eje, ['-', '--', ':']):
            Tn, tn = eje['T'][:, j], eje['t']
            t_ae3 = np.interp(Ae3i, Tn[::-1], tn[::-1])     # tiempo en que el nodo cruza Ae3
            m = Tn <= Ae3i
            lineas += ax.plot(np.maximum(tn[m] - t_ae3, 1e-3), Tn[m], color='k', lw=1.6, ls=ls,
                              label=etiqueta)
        ax.legend(handles=lineas, loc='center right', fontsize=8, title='Curvas del eje',
                  title_fontsize=8)
    ax.set_xscale('log')
    ax.set_xlim(1, maxX)
    ax.set_ylim(0, Ae3i + 25)
    ax.set_xlabel('Tiempo desde Ae3 (s)')
    ax.set_ylabel('Temperatura (°C)')
    ax.set_title('CCT (modelo de Collins et al.)', fontsize=10)


def plot_ttt(ax, ttt, eje=None, nodos_eje=None):
    T = ttt['T']
    for ph, lab in [('f', 'Ferrita'), ('p', 'Perlita'), ('b', 'Bainita')]:
        ax.plot(ttt[ph + '_ini'], T, color=COLORES[ph], lw=1.5, label=f'{lab} inicio (1 %)')
        if ph != 'f':
            ax.plot(ttt[ph + '_fin'], T, color=COLORES[ph], lw=1.2, ls='--', label=f'{lab} fin (99 %)')
    xmin, xmax = 1e-1, 1e6
    for nom, val, ls in [('Ae3', ttt['Ae3'], '--'), ('Ae1', ttt['Ae1'], '--'), ('Ms', ttt['Ms'], '-'),
                         ('M50', ttt['M50'], ':'), ('M90', ttt['M90'], ':')]:
        ax.axhline(val, color='k' if nom.startswith('A') else COLORES['m'], ls=ls, lw=1)
        ax.text(xmax * 0.3, val + 4, f'{nom}={val:.0f}°C', fontsize=8)
    ax.set_xscale('log')
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(0, ttt['Ae3'] + 25)
    ax.set_ylabel('Temperatura (°C)')
    ax.set_title('TTT (ecuaciones de Li; fases independientes, sin partición de C)', fontsize=10)
    leg = ax.legend(loc='lower left', fontsize=8)
    if eje is not None:
        # Curvas reales del eje (tiempo desde que cada punto cruza Ae3). Solo referencia visual:
        # la TTT es isotérmica; para enfriamiento continuo la lectura correcta es la CCT.
        ax.add_artist(leg)
        lineas = []
        for (j, etiqueta), ls in zip(nodos_eje, ['-', '--', ':']):
            Tn, tn = eje['T'][:, j], eje['t']
            t_ae3 = np.interp(ttt['Ae3'], Tn[::-1], tn[::-1])
            m = Tn <= ttt['Ae3']
            lineas += ax.plot(np.maximum(tn[m] - t_ae3, xmin), Tn[m], color='k', lw=1.6, ls=ls,
                              label=etiqueta)
        ax.legend(handles=lineas, loc='center right', fontsize=8,
                  title='Curvas del eje (ref.)', title_fontsize=8)
        ax.set_xlabel('Tiempo (s)  —  curvas del eje: desde que cruzan Ae3')
    else:
        ax.set_xlabel('Tiempo isotérmico (s)')


def plot_perfil(ax, eje, D_mm):
    rr = eje['r'] / eje['r'][-1]
    fr = [fracciones(res) for res in eje['res']]
    ys = [np.array([f[ph] for f in fr]) * 100 for ph in FASES + ['a']]
    ax.stackplot(rr, *ys, colors=[COLORES[p] for p in FASES + ['a']],
                 labels=[NOMBRES[p] for p in FASES + ['a']], edgecolor='none')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 100)
    ax.set_xlabel('r / R   (0 = núcleo, 1 = superficie)')
    ax.set_ylabel('Fracción (%)')
    ax.set_title(f'Perfil de fases, eje Ø{D_mm:g} mm', fontsize=10)
    ax.legend(loc='upper left', bbox_to_anchor=(1.01, 1), fontsize=8)


def plot_Tt(ax, eje, comp, nodos):
    comp = completar_comp(comp)
    for (j, etiqueta), ls in zip(nodos, ['-', '--', ':']):
        ax.plot(np.maximum(eje['t'], 1e-3), eje['T'][:, j], color='k', ls=ls, lw=1.4, label=etiqueta)
    for nom, val in [('Ae3', s.Ae3_Calc(comp)), ('Ae1', s.Ae1_Calc(comp)),
                     ('Bs', s.Bs_Calc(comp)), ('Ms', s.Ms_Calc(comp))]:
        ax.axhline(val, color='gray', lw=0.8, ls='--')
        ax.text(1.5e-3, val + 5, f'{nom}={val}°C', fontsize=8, color='dimgray')
    ax.set_xscale('log')
    ax.set_xlim(1e-3, eje['t'][-1])
    ax.set_xlabel('Tiempo desde inmersión (s)')
    ax.set_ylabel('Temperatura (°C)')
    ax.set_title(f'Curvas de enfriamiento del eje (Bi = h·R/k = {eje["Bi"]:.2f})', fontsize=10)
    ax.legend(fontsize=8)


def nodos_representativos(eje):
    N = len(eje['r'])
    return [(N - 1, 'Superficie'), (N // 2, 'r = R/2'), (0, 'Núcleo')]


def tabla_texto(comp, G, rates, cct, eje):
    comp = completar_comp(comp)
    L = []
    L.append(f"Ae3 = {s.Ae3_Calc(comp)} °C   Ae1 = {s.Ae1_Calc(comp)} °C   "
             f"Bs = {s.Bs_Calc(comp)} °C   Ms = {s.Ms_Calc(comp)} °C   G = {G}")
    L.append("")
    L.append("CCT - fracciones finales (%)")
    L.append(f"{'°C/s':>8} " + " ".join(f"{p:>6}" for p in FASES + ['a']))
    for r in rates:
        f = fracciones(cct[r])
        L.append(f"{r:>8g} " + " ".join(f"{f[p]*100:6.0f}" for p in FASES + ['a']))
    if eje is not None:
        L.append("")
        L.append(f"EJE - Bi = {eje['Bi']:.3f}   t simulado = {eje['t'][-1]:.0f} s")
        L.append(f"{'r/R':>6} {'v800-500':>9} " + " ".join(f"{p:>6}" for p in FASES + ['a']))
        R = eje['r'][-1]
        for j, res in enumerate(eje['res']):
            f = fracciones(res)
            Tn, tn = eje['T'][:, j], eje['t']
            t8 = np.interp(800, Tn[::-1], tn[::-1]) if Tn[0] >= 800 else np.nan
            t5 = np.interp(500, Tn[::-1], tn[::-1])
            v = 300 / (t5 - t8) if np.isfinite(t8) and t5 > t8 else np.nan
            L.append(f"{eje['r'][j]/R:6.2f} {v:9.1f} " + " ".join(f"{f[p]*100:6.0f}" for p in FASES + ['a']))
        L.append("")
        L.append("v800-500: velocidad media entre 800 y 500 °C (°C/s), referencia para leer la CCT.")
    L.append("")
    L.append("Supuestos: k, rho, cp y h constantes; sin calor latente; cilindro infinito;")
    L.append("TTT con fases independientes. Modelo válido para aceros de baja aleación.")
    return "\n".join(L)


# =====================================================================
# Valores al pasar el mouse (hover)
# =====================================================================
def datos_hover_cct(cct, rates):
    """Lista de puntos (t, T, texto) de todos los 1 % formados en la CCT."""
    pts = []
    for r in rates:
        for ph in FASES:
            ts, Ts = cct[r]['ts'][ph], cct[r]['Ts'][ph]
            for i, (t, T) in enumerate(zip(ts, Ts)):
                pts.append((t, T, f"{r:g} °C/s  |  {NOMBRES[ph]}\nT = {T:.0f} °C,  t = {t:.1f} s\n"
                                  f"{NOMBRES[ph]} acumulada: {i + 1} %  (final {len(Ts)} %)"))
    return pts


def texto_hover(tipo, x, y, d, ax=None, px=None):
    """Texto a mostrar según la pestaña. x, y en coordenadas de datos; px = (x, y) en píxeles."""
    if tipo == 'perfil':
        rr = d['r'] / d['r'][-1]
        j = int(np.argmin(abs(rr - x)))
        f = fracciones(d['res'][j])
        lin = [f"r/R = {rr[j]:.2f}  (r = {d['r'][j]*1000:.1f} mm)"]
        lin += [f"{NOMBRES[p]}: {f[p]*100:.0f} %" for p in FASES + ['a'] if f[p] > 0]
        return "\n".join(lin)
    if tipo == 'Tt':
        lin = [f"t = {x:.2f} s"]
        for j, etiqueta in d['nodos']:
            lin.append(f"{etiqueta}: {np.interp(x, d['t'], d['T'][:, j]):.0f} °C")
        return "\n".join(lin)
    if tipo == 'ttt':
        T = d['T']
        i = int(np.argmin(abs(T - y)))
        lin = [f"T = {T[i]:.0f} °C"]
        for ph, lab in [('f', 'Ferrita'), ('p', 'Perlita'), ('b', 'Bainita')]:
            a, b = d[ph + '_ini'][i], d[ph + '_fin'][i]
            if np.isfinite(a):
                lin.append(f"{lab}: inicio {a:.3g} s" + (f", fin {b:.3g} s" if ph != 'f' else ""))
        if T[i] <= d['Ms'] + 0.5:
            lin.append("Por debajo de Ms: martensita (atérmica)")
        if d.get('eje') is not None:
            lin.append(f"t = {x:.3g} s (curvas del eje, desde Ae3):")
            for j, etiqueta in d['nodos']:
                Tn, tn = d['eje']['T'][:, j], d['eje']['t']
                t_ae3 = np.interp(d['Ae3'], Tn[::-1], tn[::-1])
                lin.append(f"  {etiqueta}: {np.interp(t_ae3 + x, tn, Tn):.0f} °C")
        return "\n".join(lin)
    if tipo == 'cct':
        if d['pts'] and ax is not None and px is not None:
            xy = ax.transData.transform([(max(p[0], 1e-6), p[1]) for p in d['pts']])
            dist = np.hypot(xy[:, 0] - px[0], xy[:, 1] - px[1])
            k = int(np.argmin(dist))
            if dist[k] < 10:
                return d['pts'][k][2]
        lin = [f"T = {y:.0f} °C,  t = {x:.1f} s"]
        if d.get('eje') is not None:
            for j, etiqueta in d['nodos']:
                Tn, tn = d['eje']['T'][:, j], d['eje']['t']
                t_ae3 = np.interp(d['Ae3'], Tn[::-1], tn[::-1])
                if y <= d['Ae3'] and y >= Tn[-1]:
                    lin.append(f"{etiqueta} pasa por {y:.0f} °C a t = {np.interp(y, Tn[::-1], tn[::-1]) - t_ae3:.1f} s")
        return "\n".join(lin)
    return ""



FUENTES = """FUENTES Y CRITERIOS DE CADA DATO
================================================================================

MODELO DE TRANSFORMACIÓN
- Modelo CCT: Collins, Piemonte, Taylor, Fellowes, Pickering, "A Rapid, Open-Source
  CCT Predictor for Low-Alloy Steels...", Metals 2023, 13(7), 1168.
  Código: github.com/JoshUoM/Steel-CCT-Predictor (MIT) - Zenodo 10.5281/zenodo.7767620
- Base cinética: Li, Niebuhr, Meekisho, Atteridge (modificación de Kirkaldy-Venugopalan).
  t(X,T) = Fc(comp) / [2^(aG)·(ΔT)^n·exp(-Q/RT)] · ∫0^X S(x)dx
  Ferrita a=0,41 n=3 | Perlita a=0,32 n=3 | Bainita a=0,29 n=2 | Q = 27500 cal/mol
- Ae3, Ae1: ecuaciones de Grange (en °F, convertidas a °C). Ms, Bs: ver paper,
  Apéndice D (rangos de validez Grange y Steven-Haynes). Li no publica rango de validez.
- Martensita: Koistinen-Marburger en la forma del código (99 % a Ms - 215·Xa),
  no el k = 0,011 clásico.
- Correcciones aplicadas al código original: integrate.trapz -> trapezoid (SciPy>=1.14);
  T0_Calc con return fuera del lazo (suma todos los aleantes).
- Validez: aceros de baja aleación; grano y composición homogéneos.
  PENDIENTE: validar contra CCT de atlas / Jominy.

COMPOSICIÓN (C, Mn, Si, Ni, Cr, Mo, Co)
- Mejor fuente: certificado de colada del material.
- Rangos de norma: SAE J403 (aceros al carbono), SAE J404 (aleados).
  Ej. SAE 1045: C 0,43-0,50; Mn 0,60-0,90 (J403). Típico: 0,45C-0,25Si-0,75Mn (voestalpine).

G - TAMAÑO DE GRANO AUSTENÍTICO (ASTM)
- Medir: templar probeta desde la T de austenización real, revelar borde de grano
  austenítico previo (ataque con ácido pícrico) y medir según ASTM E112.
- Certificado del proveedor (a veces, McQuaid-Ehn, ASTM E112).
- Sin dato: correr con G = 6, 8 y 10 y tomar la banda.
- Sensibilidad (modelo): por cada +1 de G, tiempos x1/1,33 ferrita, x1/1,25 perlita,
  x1/1,22 bainita. Es el dato que más mueve el resultado después de la composición.

T AUSTENIZACIÓN
- Debe ser >= Ae3 (el modelo arranca con 100 % austenita).
- Hoja técnica del acero / proveedor. Ej. 1045: 829 °C (AMS vía Total Materia);
  agua 820-850 °C, aceite 830-860 °C (hoja EN43B/1045).

T MEDIO y h (W/m²K)
- Mejor fuente: curva de enfriamiento del medio medida con probeta normalizada
  (ISO 9950 / ASTM D6200), hoja técnica del fabricante del aceite -> h(T).
- Valores equivalentes constantes: ASM Handbook Vol. 4 (Heat Treating), tabla
  reproducida en documentación QForm:
     Agua 32 °C   quieta 5000 | 0,25 m/s 9000 | 0,51 m/s 12000
     Agua 55 °C   quieta 1000 | 0,51 m/s 6500
     Aceite rápido 60 °C  quieto 2000 | 0,51 m/s 5000
     Aceite mineral 65 °C  0,51 m/s 3000
     Aire 27 °C   quieto 200
- Limitación: el h real varía mucho con T superficial (capa de vapor, ebullición,
  convección). Constante = orientativo.

k (W/mK), cp (J/kgK), ρ (kg/m³)
- EN 1993-1-2, 3.4.1 (acero al carbono, en función de T):
     λ = 54 - 3,33e-2·θ (20-800 °C); 27,3 (800-1200 °C)  -> promedio 20-850 °C ≈ 40
     ca = 425 + 0,773θ - 1,69e-3θ² + 2,22e-6θ³ (20-600 °C)
          666 + 13002/(738-θ) (600-735 °C); 545 + 17820/(θ-731) (735-900 °C)
          -> promedio 20-850 °C ≈ 720 (con pico magnético); 20-600 °C ≈ 580
     ρ = 7850
- Alternativas: ASM Handbook Vol. 1, Total Materia, MatWeb, proveedor.

MODELO TÉRMICO (propio)
- Conducción radial transitoria 1D, cilindro infinito, convección h en superficie.
  Volúmenes finitos, Euler implícito. Verificado contra solución analítica
  (serie de Bessel) con Bi = 0,67: diferencia < 2 °C.
- Supuestos: k, cp, h constantes; sin calor latente; sin efecto de extremos
  (válido L/D >~ 3); sin tiempo de traslado; baño de temperatura constante.

TTT
- Mismas ecuaciones de Li, cada fase como curva C independiente, sin partición de C.
- Curvas del eje sobre la TTT: solo referencia visual. La TTT vale para transformación
  isotérmica; para leer qué se forma en enfriamiento continuo, usar la CCT.

OTRAS REFERENCIAS ÚTILES
- ASTM A400, nota 5: C >= 0,33 % y sección < 38,1 mm -> riesgo de fisura en agua.
- 1045: templabilidad baja, temple a fondo hasta ~60 mm de sección (hoja EN43B/1045).
- Bandas de templabilidad (Jominy): SAE J1268; ASM Handbook Vol. 1.
"""


# =====================================================================
# Ventana
# =====================================================================
def main():
    import tkinter as tk
    from tkinter import ttk, messagebox, filedialog
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

    root = tk.Tk()
    root.title("CCT / TTT / Temple de eje - modelo Collins et al.")
    root.geometry("1350x820")

    izq = ttk.Frame(root, padding=8)
    izq.pack(side='left', fill='y')
    der = ttk.Notebook(root)
    der.pack(side='right', fill='both', expand=True)

    campos = {}

    def campo(parent, etiqueta, clave, valor, fila, nota=""):
        ttk.Label(parent, text=etiqueta).grid(row=fila, column=0, sticky='w', pady=1)
        e = ttk.Entry(parent, width=10)
        e.insert(0, str(valor))
        e.grid(row=fila, column=1, sticky='w', pady=1)
        if nota:
            ttk.Label(parent, text=nota, foreground='gray').grid(row=fila, column=2, sticky='w')
        campos[clave] = e

    f1 = ttk.LabelFrame(izq, text="Acero (% en peso)", padding=6)
    f1.pack(fill='x', pady=4)
    for i, (el, v) in enumerate([('C', 0.40), ('Mn', 0.87), ('Si', 0.25), ('Ni', 0.0),
                                 ('Cr', 0.95), ('Mo', 0.20), ('Co', 0.0)]):
        campo(f1, el, el, v, i)
    campo(f1, "G (ASTM)", 'G', 8, 7)

    f2 = ttk.LabelFrame(izq, text="CCT", padding=6)
    f2.pack(fill='x', pady=4)
    ttk.Label(f2, text="Velocidades (°C/s)").grid(row=0, column=0, sticky='w')
    e_rates = ttk.Entry(f2, width=24)
    e_rates.insert(0, "0.1, 0.3, 1, 3, 10, 30, 100")
    e_rates.grid(row=1, column=0, columnspan=3, sticky='w')

    f3 = ttk.LabelFrame(izq, text="Eje (temple)", padding=6)
    f3.pack(fill='x', pady=4)
    filas = [("Diámetro (mm)", 'D', 40, ""),
             ("T austenización (°C)", 'Ta', 850, "≥ Ae3"),
             ("T medio (°C)", 'Tinf', 60, ""),
             ("h (W/m²K)", 'h', 1000, "SUPUESTO"),
             ("k (W/mK)", 'k', 30, "SUPUESTO"),
             ("ρ (kg/m³)", 'rho', 7850, ""),
             ("cp (J/kgK)", 'cp', 600, "SUPUESTO"),
             ("Nodos radiales", 'N', 21, ""),
             ("t máx (s)", 'tmax', 3600, "")]
    for i, (lab, cl, v, nota) in enumerate(filas):
        campo(f3, lab, cl, v, i, nota)
    var_eje = tk.BooleanVar(value=True)
    ttk.Checkbutton(f3, text="Superponer curvas del eje en la CCT", variable=var_eje)\
        .grid(row=len(filas), column=0, columnspan=3, sticky='w', pady=(3, 0))
    var_eje_ttt = tk.BooleanVar(value=False)
    ttk.Checkbutton(f3, text="Superponer curvas del eje en la TTT", variable=var_eje_ttt)\
        .grid(row=len(filas) + 1, column=0, columnspan=3, sticky='w', pady=(0, 3))

    ttk.Label(izq, text="SUPUESTO: valor por defecto sin fuente;\ncargar el dato real (h depende del medio,\n"
                        "agitación y temperatura; k y cp de T).",
              foreground='gray', justify='left').pack(anchor='w', pady=2)

    var_hover = tk.BooleanVar(value=True)

    def cambio_hover():
        if not var_hover.get():          # al apagar, borra lo que haya quedado dibujado
            for nom in pestañas:
                a = anot.get(nom)
                if a is not None:
                    a.set_visible(False)
                for l in guias.get(nom, ()):
                    if l is not None:
                        l.set_visible(False)
                pestañas[nom][2].draw_idle()

    ttk.Checkbutton(izq, text="Mostrar valores al pasar el mouse", variable=var_hover,
                    command=cambio_hover).pack(anchor='w', pady=(6, 0))

    estado = ttk.Label(izq, text="", foreground='darkred', wraplength=260, justify='left')

    pestañas = {}
    for nom in ["CCT", "TTT", "Eje: perfil de fases", "Eje: T(t)"]:
        fr = ttk.Frame(der)
        der.add(fr, text=nom)
        fig = Figure(figsize=(9, 6.5), dpi=100)
        ax = fig.add_subplot(111)
        canvas = FigureCanvasTkAgg(fig, master=fr)
        NavigationToolbar2Tk(canvas, fr)
        canvas.get_tk_widget().pack(fill='both', expand=True)
        pestañas[nom] = (fig, ax, canvas)
    fr_fu = ttk.Frame(der)
    der.add(fr_fu, text="Fuentes")
    txt_fu = tk.Text(fr_fu, font=("Courier New", 10), wrap='word')
    sb = ttk.Scrollbar(fr_fu, command=txt_fu.yview)
    txt_fu.configure(yscrollcommand=sb.set)
    sb.pack(side='right', fill='y')
    txt_fu.pack(fill='both', expand=True)
    txt_fu.insert('1.0', FUENTES)
    txt_fu.configure(state='disabled')

    fr_tab = ttk.Frame(der)
    der.add(fr_tab, text="Tabla")
    txt = tk.Text(fr_tab, font=("Courier New", 10))
    txt.pack(fill='both', expand=True)

    ultimo = {}
    hover, anot, guias = {}, {}, {}

    def al_mover(nom):
        def f(ev):
            fig, ax, canvas = pestañas[nom]
            if nom not in hover or not var_hover.get():
                return
            a = anot.get(nom)
            if a is None or a not in ax.texts:
                a = ax.annotate("", xy=(0, 0), xytext=(12, 12), textcoords='offset points',
                                fontsize=8, va='bottom', ha='left', zorder=10,
                                bbox=dict(boxstyle='round', fc='white', ec='gray', alpha=0.95))
                a.set_visible(False)
                anot[nom] = a
            # líneas guía: vertical en todas; también horizontal en CCT y TTT
            ln = guias.get(nom)
            if ln is None or ln[0] not in ax.lines:
                v = ax.axvline(np.nan, color='k', lw=0.8, alpha=0.6, zorder=9)
                hl = ax.axhline(np.nan, color='k', lw=0.8, alpha=0.6, zorder=9) if nom in ("CCT", "TTT") else None
                ln = guias[nom] = (v, hl)
            if ev.inaxes is not ax or ev.xdata is None:
                if a.get_visible() or ln[0].get_visible():
                    a.set_visible(False)
                    for l in ln:
                        if l is not None:
                            l.set_visible(False)
                    canvas.draw_idle()
                return
            x_guia = ev.xdata
            if hover[nom][0] == 'perfil':     # la vertical salta al nodo más cercano
                rr = hover[nom][1]['r'] / hover[nom][1]['r'][-1]
                x_guia = rr[int(np.argmin(abs(rr - ev.xdata)))]
            ln[0].set_xdata([x_guia, x_guia])
            ln[0].set_visible(True)
            if ln[1] is not None:
                ln[1].set_ydata([ev.ydata, ev.ydata])
                ln[1].set_visible(True)
            tipo, d = hover[nom]
            try:
                texto = texto_hover(tipo, ev.xdata, ev.ydata, d, ax, (ev.x, ev.y))
            except Exception:
                texto = ""
            if not texto:
                a.set_visible(False)
                canvas.draw_idle()
                return
            # que el cartel no se salga del gráfico: se da vuelta según el cuadrante
            bb = ax.bbox
            derecha = ev.x > bb.x0 + 0.6 * bb.width
            arriba = ev.y > bb.y0 + 0.6 * bb.height
            a.set_position((-12 if derecha else 12, -12 if arriba else 12))
            a.set_ha('right' if derecha else 'left')
            a.set_va('top' if arriba else 'bottom')
            a.xy = (ev.xdata, ev.ydata)
            a.set_text(texto)
            a.set_visible(True)
            canvas.draw_idle()
        return f

    for nom in pestañas:
        pestañas[nom][2].mpl_connect('motion_notify_event', al_mover(nom))

    def leer():
        comp = {el: float(campos[el].get()) for el in ['C', 'Mn', 'Si', 'Ni', 'Cr', 'Mo', 'Co']}
        G = float(campos['G'].get())
        rates = [float(x) for x in e_rates.get().replace(';', ',').split(',') if x.strip()]
        p = {k: float(campos[k].get()) for k in ['D', 'Ta', 'Tinf', 'h', 'k', 'rho', 'cp', 'tmax']}
        p['N'] = int(float(campos['N'].get()))
        return comp, G, sorted(rates), p

    def calcular():
        try:
            comp, G, rates, p = leer()
        except ValueError:
            messagebox.showerror("Error", "Revisá los datos: hay un valor no numérico.")
            return
        estado.config(text="Calculando...")
        root.update_idletasks()
        try:
            cct = calcular_cct(comp, G, rates)
            ttt = calcular_ttt(comp, G)
            eje = calcular_eje(comp, G, p['D'], p['Ta'], p['Tinf'], p['h'], p['k'], p['rho'],
                               p['cp'], p['N'], p['tmax'])
        except Exception as ex:
            estado.config(text=f"Error: {ex}")
            return
        nodos = nodos_representativos(eje)
        for nom in pestañas:
            pestañas[nom][1].clear()
        plot_cct(pestañas["CCT"][1], comp, cct, rates,
                 eje if var_eje.get() else None, nodos)
        plot_ttt(pestañas["TTT"][1], ttt, eje if var_eje_ttt.get() else None, nodos)
        plot_perfil(pestañas["Eje: perfil de fases"][1], eje, p['D'])
        plot_Tt(pestañas["Eje: T(t)"][1], eje, comp, nodos)
        for nom in pestañas:
            pestañas[nom][0].tight_layout()
            pestañas[nom][2].draw()
        hover.clear()
        hover["CCT"] = ('cct', {'pts': datos_hover_cct(cct, rates), 'nodos': nodos,
                                'eje': eje if var_eje.get() else None,
                                'Ae3': s.Ae3_Calc(completar_comp(comp))})
        hover["TTT"] = ('ttt', dict(ttt, eje=eje if var_eje_ttt.get() else None, nodos=nodos))
        hover["Eje: perfil de fases"] = ('perfil', eje)
        hover["Eje: T(t)"] = ('Tt', {'t': eje['t'], 'T': eje['T'], 'nodos': nodos})
        anot.clear()
        guias.clear()
        txt.delete('1.0', 'end')
        txt.insert('1.0', tabla_texto(comp, G, rates, cct, eje))
        ultimo.update(comp=comp, G=G, rates=rates, cct=cct, eje=eje)
        aviso = ""
        if eje['T'][-1].max() - p['Tinf'] >= 1.0:
            aviso = "Aviso: el núcleo no llegó a la T del medio en t máx; subir t máx."
        estado.config(text=aviso)

    def guardar_tabla():
        if 'eje' not in ultimo:
            return
        ruta = filedialog.asksaveasfilename(defaultextension=".txt", filetypes=[("Texto", "*.txt")])
        if not ruta:
            return
        with open(ruta, 'w', encoding='utf-8') as fh:
            fh.write(tabla_texto(ultimo['comp'], ultimo['G'], ultimo['rates'], ultimo['cct'], ultimo['eje']))

    ttk.Button(izq, text="Calcular", command=calcular).pack(fill='x', pady=(8, 2))
    ttk.Button(izq, text="Guardar tabla", command=guardar_tabla).pack(fill='x', pady=2)
    estado.pack(anchor='w', pady=4)

    calcular()
    root.mainloop()


if __name__ == "__main__":
    main() 