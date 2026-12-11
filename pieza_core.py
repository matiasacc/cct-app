"""
pieza_core.py - Núcleo de cálculo de cct_pieza: geometría (STEP o tramos), solver térmico
axisimétrico por elementos finitos y metalurgia por nodo (modelo de Collins vía cct_app).

Unidades internas: m, s, °C, W. La interfaz trabaja en mm.

Supuestos (también en la pestaña Fuentes):
  - Pieza de revolución; problema térmico 2D axisimétrico (r, z).
  - k, rho, cp constantes; sin calor latente de transformación.
  - Radiación linealizada con la temperatura del paso anterior.
  - Inducción: generación volumétrica q''' = (2·Ps/δ)·exp(-2d/δ) bajo las caras elegidas,
    Ps = potencia total / área de las caras elegidas
    (efecto pelicular, aproximación plana δ << radio), sin acople electromagnético ni cambio
    de δ al pasar Curie.
  - Austenización: fracción austenizada lineal con Tmax entre Ae1 y Ae3 (+ΔAc opcional),
    sin cinética de austenización.
  - Zona intercrítica: la austenita formada transforma como si tuviera la composición
    nominal; el resto conserva la microestructura inicial (normalizado).
"""

import math
import numpy as np

import cct_app as A          # núcleo del programa original (no se modifica)
s = A.s                      # steel_cct_predictor ya corregido por cct_app

SIGMA = 5.670e-8             # W/m²K⁴


# =====================================================================
# 1) GEOMETRÍA
# =====================================================================
def _gmsh():
    import gmsh
    if not gmsh.isInitialized():
        gmsh.initialize(interruptible=False)   # permite usarlo desde un hilo (ventana)
    gmsh.option.setNumber("General.Terminal", 0)
    return gmsh


def crear_por_tramos(tramos, ruta_step=None):
    """tramos: lista de (D_mm, L_mm) de izquierda a derecha. Opcional: exportar STEP."""
    gmsh = _gmsh()
    gmsh.clear()
    gmsh.model.add("tramos")
    occ = gmsh.model.occ
    x, vols = 0.0, []
    for D, L in tramos:
        vols.append((3, occ.addCylinder(x, 0, 0, L, 0, 0, D / 2)))
        x += L
    if len(vols) > 1:
        vols, _ = occ.fuse([vols[0]], vols[1:])
    occ.synchronize()
    if ruta_step:
        gmsh.write(ruta_step)
    return vols


def _cargar_step(ruta):
    gmsh = _gmsh()
    gmsh.clear()
    gmsh.model.add("step")
    gmsh.option.setString("Geometry.OCCTargetUnit", "MM")
    ents = gmsh.model.occ.importShapes(ruta)
    gmsh.model.occ.synchronize()
    vols = [e for e in ents if e[0] == 3]
    if not vols:
        raise ValueError("El STEP no tiene sólidos (¿es solo superficie?). Exportá el sólido.")
    if len(vols) > 1:
        vols, _ = gmsh.model.occ.fuse([vols[0]], vols[1:])
        gmsh.model.occ.synchronize()
    return vols


def _detectar_eje(vol, eje_forzado=None):
    """Eje de revolución = eje principal de inercia con momento distinto de los otros dos."""
    gmsh = _gmsh()
    occ = gmsh.model.occ
    c = np.array(occ.getCenterOfMass(3, vol))
    if eje_forzado in ('X', 'Y', 'Z'):
        a = np.eye(3)[{'X': 0, 'Y': 1, 'Z': 2}[eje_forzado]]
        return c, a, "forzado " + eje_forzado
    I = np.array(occ.getMatrixOfInertia(3, vol)).reshape(3, 3)
    w, V = np.linalg.eigh(I)
    rel = lambda a, b: abs(a - b) / max(abs(a), abs(b), 1e-30)
    pares = [(rel(w[1], w[2]), 0), (rel(w[0], w[2]), 1), (rel(w[0], w[1]), 2)]
    pares.sort()
    if pares[0][0] > 1e-3 or (pares[1][0] < 1e-3):
        raise ValueError("No se pudo detectar un eje de revolución único. Elegí el eje (X, Y o Z).")
    a = V[:, pares[0][1]]
    # alinear con el eje global más cercano para que el signo sea estable
    a = a * np.sign(a[np.argmax(abs(a))])
    return c, a, "automático"


def preparar_geometria(origen, dato, tam_max=2.0, tam_sup=0.5, dist_sup=5.0, eje=None):
    """
    origen: 'tramos' (dato = [(D, L), ...] en mm) o 'step' (dato = ruta).
    Devuelve dict con malla (nodos en m), triángulos, caras (curvas del perfil) y datos.
    """
    gmsh = _gmsh()
    vols = crear_por_tramos(dato) if origen == 'tramos' else _cargar_step(dato)
    occ = gmsh.model.occ
    vol = vols[0][1]
    c, a, modo_eje = _detectar_eje(vol, eje)

    # Trasladar centro de masa al origen y rotar el eje de revolución hasta X global
    # (rotación exacta; affineTransform de OCC aproxima la geometría)
    gmsh.option.setNumber("Geometry.OCCBoundsUseStl", 1)
    occ.translate([(3, vol)], -c[0], -c[1], -c[2])
    X = np.array([1.0, 0, 0])
    ang = math.acos(max(-1.0, min(1.0, float(a @ X))))
    if ang > 1e-9:
        ejr = np.cross(a, X)
        if np.linalg.norm(ejr) < 1e-9:
            ejr = np.array([0, 0, 1.0])
        ejr /= np.linalg.norm(ejr)
        occ.rotate([(3, vol)], 0, 0, 0, ejr[0], ejr[1], ejr[2], ang)
    occ.synchronize()

    # Verificar que es de revolución: el radio máximo en Y y en Z debe coincidir
    xmin, ymin, zmin, xmax, ymax, zmax = gmsh.model.getBoundingBox(3, vol)
    if abs((ymax - ymin) - (zmax - zmin)) > 0.01 * max(ymax - ymin, 1e-9):
        raise ValueError("La pieza no parece de revolución alrededor del eje detectado.")
    Rmax = max(ymax, -ymin)

    # Media sección: rectángulo en el plano z = 0, y >= 0
    rect = occ.addRectangle(xmin - 1, 0, 0, (xmax - xmin) + 2, Rmax + 1)
    out, _ = occ.intersect([(3, vol)], [(2, rect)], removeObject=True, removeTool=True)
    occ.synchronize()
    sups = [e[1] for e in out if e[0] == 2]
    if not sups:
        raise ValueError("No se pudo cortar la sección.")

    # Clasificar curvas del borde
    curvas = gmsh.model.getBoundary([(2, sp) for sp in sups], oriented=False, combined=True)
    tol = 1e-3 * max(xmax - xmin, Rmax)
    caras, eje_curvas = [], []
    for dim, cv in curvas:
        bx = gmsh.model.getBoundingBox(1, abs(cv))
        x0, y0, x1, y1 = bx[0] - xmin, bx[1], bx[3] - xmin, bx[4]
        if y1 < tol:
            eje_curvas.append(abs(cv))
            continue
        tipo = gmsh.model.getType(1, abs(cv))
        if abs(y1 - y0) < tol and tipo == 'Line':
            desc = f"cilindro Ø{2 * y1:.2f}, z {x0:.1f}–{x1:.1f}"
            clase = 'cil'
        elif abs(x1 - x0) < tol and tipo == 'Line':
            desc = f"cara plana z={x0:.1f}, Ø{2 * y0:.2f}–Ø{2 * y1:.2f}"
            clase = 'plana'
        elif tipo == 'Line':
            desc = f"cónica/chaflán z {x0:.1f}–{x1:.1f}, Ø{2 * y0:.2f}–Ø{2 * y1:.2f}"
            clase = 'conica'
        else:
            desc = f"curva ({tipo}) z {x0:.1f}–{x1:.1f}, Ø{2 * y0:.2f}–Ø{2 * y1:.2f}"
            clase = 'curva'
        caras.append({'tag': abs(cv), 'desc': desc, 'clase': clase,
                      'zmin': x0, 'zmax': x1, 'rmin': y0, 'rmax': y1})
    caras.sort(key=lambda f: (f['zmin'], -f['rmax']))
    for i, f in enumerate(caras, 1):
        f['id'] = i

    # Malla: tamaño fino cerca de las caras exteriores (para δ de inducción)
    gmsh.option.setNumber("Mesh.MeshSizeMax", tam_max)
    gmsh.option.setNumber("Mesh.MeshSizeMin", min(tam_sup, tam_max))
    gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
    fld = gmsh.model.mesh.field
    fd = fld.add("Distance")
    fld.setNumbers(fd, "CurvesList", [f['tag'] for f in caras])
    fld.setNumber(fd, "Sampling", 200)
    ft = fld.add("Threshold")
    fld.setNumber(ft, "InField", fd)
    fld.setNumber(ft, "SizeMin", tam_sup)
    fld.setNumber(ft, "SizeMax", tam_max)
    fld.setNumber(ft, "DistMin", 0.5 * dist_sup)
    fld.setNumber(ft, "DistMax", dist_sup)
    fld.setAsBackgroundMesh(ft)
    gmsh.model.mesh.generate(2)

    tags, coords, _ = gmsh.model.mesh.getNodes()
    xyz = coords.reshape(-1, 3)
    idx = {int(tg): i for i, tg in enumerate(tags)}
    tri = []
    for sp in sups:
        et, _, en = gmsh.model.mesh.getElements(2, sp)
        for t_, nn in zip(et, en):
            if t_ == 2:
                tri.append(np.array([idx[int(n)] for n in nn]).reshape(-1, 3))
    tri = np.vstack(tri)
    usados = np.unique(tri)
    remap = -np.ones(len(xyz), int)
    remap[usados] = np.arange(len(usados))
    tri = remap[tri]
    z = (xyz[usados, 0] - xmin) / 1000.0           # m
    r = np.abs(xyz[usados, 1]) / 1000.0            # m
    r[r < 1e-12] = 0.0
    for f in caras:
        et, _, en = gmsh.model.mesh.getElements(1, f['tag'])
        segs = []
        for t_, nn in zip(et, en):
            if t_ == 1:
                segs.append(np.array([idx[int(n)] for n in nn]).reshape(-1, 2))
        f['segs'] = remap[np.vstack(segs)]
    return {'r': r, 'z': z, 'tri': tri, 'caras': caras, 'eje': modo_eje,
            'L': (xmax - xmin), 'Rmax': Rmax}


# =====================================================================
# 2) SOLVER TÉRMICO AXISIMÉTRICO (scikit-fem, P1, Euler implícito)
# =====================================================================
class Termico:
    def __init__(self, geo, k, rho, cp):
        from skfem import MeshTri, Basis, FacetBasis, ElementTriP1, BilinearForm, LinearForm
        from skfem.helpers import dot, grad
        self.geo = geo
        p = np.vstack([geo['r'], geo['z']])
        tri = geo['tri'].copy()
        # orientación positiva
        x, y = p[0][tri], p[1][tri]
        area2 = (x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0])
        tri[area2 < 0] = tri[area2 < 0][:, [0, 2, 1]]
        self.mesh = MeshTri(p, tri.T)
        self.e = ElementTriP1()
        self.basis = Basis(self.mesh, self.e)
        self.N = p.shape[1]

        @BilinearForm
        def masa(u, v, w):
            return u * v * w.x[0]

        @BilinearForm
        def rig(u, v, w):
            return dot(grad(u), grad(v)) * w.x[0]

        @BilinearForm
        def robin(u, v, w):
            return w['h'] * u * v * w.x[0]

        @LinearForm
        def carga_borde(v, w):
            return w['q'] * v * w.x[0]

        @LinearForm
        def carga_vol(v, w):
            return w['q'] * v * w.x[0]

        self._robin, self._cb, self._cv = robin, carga_borde, carga_vol
        self.M = rho * cp * masa.assemble(self.basis)
        self.K = k * rig.assemble(self.basis)

        # FacetBasis por cara
        fac = self.mesh.facets.T
        lookup = {tuple(sorted(f)): i for i, f in enumerate(fac)}
        self.fb = {}
        for f in geo['caras']:
            ids = np.array([lookup[tuple(sorted(sg))] for sg in f['segs']])
            self.fb[f['id']] = FacetBasis(self.mesh, self.e, facets=ids)

        # Distancia de cada nodo a cada cara (para inducción): muestreo denso de la cara
        from scipy.spatial import cKDTree
        P = np.vstack([geo['r'], geo['z']]).T
        self.dist = {}
        pts_all, own = [], []
        for f in geo['caras']:
            sg = f['segs']
            a, b = P[sg[:, 0]], P[sg[:, 1]]
            n = 20
            tt = np.linspace(0, 1, n)[:, None, None]
            pts = (a[None] * (1 - tt) + b[None] * tt).reshape(-1, 2)
            pts_all.append(pts)
            own.append(np.full(len(pts), f['id']))
            self.dist[f['id']] = cKDTree(pts).query(P)[0]
        tree = cKDTree(np.vstack(pts_all))
        own = np.concatenate(own)
        self.cara_mas_cercana = own[tree.query(P)[1]]

    def pesos_borde(self):
        """w_i = ∫ φ_i r ds por cara (Robin concentrado en nodos: rápido y estable)."""
        if not hasattr(self, '_w'):
            self._w = {cid: self._cb.assemble(fb, q=fb.interpolate(np.ones(self.N)))
                       for cid, fb in self.fb.items()}
        return self._w

    def area_caras(self, ids):
        """Área real (m²) de las caras: 2π ∫ r ds."""
        W = self.pesos_borde()
        return float(sum(2 * np.pi * W[c].sum() for c in ids))

    def simular(self, etapas, T0, aire, progreso=None, T_corte=None, parar=None, T_ini=None):
        """
        etapas: lista de dict {'tipo','dur','caras',...}
          horno:     T, h, eps sobre las caras elegidas
          induccion: Pt (kW que entran a la pieza), delta (mm) bajo las caras elegidas
          llama:     Pt (kW que entran a la pieza) como flujo sobre las caras elegidas
          (Pt se reparte entre las caras elegidas en proporción a su área)
          temple:    T, h sobre las caras elegidas
          aire:      todo al aire
        Las caras no elegidas (y todas en inducción/llama, además de su aporte) pierden calor
        al aire: aire = dict(h, T, eps).
        Devuelve t (s), T (n_t x N) y el índice de etapa de cada paso.
        """
        from scipy.sparse import diags
        from scipy.sparse.linalg import splu
        W = self.pesos_borde()
        ids = [f['id'] for f in self.geo['caras']]
        T = np.full(self.N, float(T0)) if T_ini is None else np.array(T_ini, float)
        ts, Ts, et_idx = [0.0], [T.copy()], [0]
        t = 0.0
        for ie, e in enumerate(etapas):
            tipo = e['tipo']
            elegidas = ids if e.get('caras', 'todas') == 'todas' else [c for c in e['caras'] if c in ids]
            if tipo in ('temple', 'induccion', 'llama'):
                dt, dt_max = 1e-3, max(min(e['dur'] / 100, 0.5), 1e-3)
            else:
                dt, dt_max = min(0.1, e['dur'] / 100), max(e['dur'] / 200, 0.1)
            # Generación volumétrica (inducción), constante en la etapa
            Fv = np.zeros(self.N)
            if tipo == 'induccion':
                Ps = e['Pt'] * 1e3 / self.area_caras(elegidas)   # kW totales -> W/m²
                dlt = e['delta'] / 1000.0                          # mm -> m
                qv = np.zeros(self.N)
                for c in elegidas:
                    m = self.cara_mas_cercana == c
                    qv[m] += (2 * Ps / dlt) * np.exp(-2 * self.dist[c][m] / dlt)
                Fv = self._cv.assemble(self.basis, q=self.basis.interpolate(qv))
            # Flujo superficial (llama), constante en la etapa
            Fq = np.zeros(self.N)
            if tipo == 'llama':
                Ps = e['Pt'] * 1e3 / self.area_caras(elegidas)   # kW totales -> W/m²
                for c in elegidas:
                    Fq += Ps * W[c]
            # Para cada cara: (h_conv, T_inf, eps)
            cond = {}
            for c in ids:
                if c in elegidas and tipo == 'horno':
                    cond[c] = (e['h'], e['T'], e['eps'])
                elif c in elegidas and tipo == 'temple':
                    cond[c] = (e['h'], e['T'], 0.0)
                else:
                    cond[c] = (aire['h'], aire['T'], aire['eps'])
            t_fin = t + e['dur']
            t_ini_et = t
            while t < t_fin - 1e-12:
                dt = min(dt, dt_max, t_fin - t)
                hw = np.zeros(self.N)
                F = self.M @ T / dt + Fv + Fq
                TK = T + 273.15
                for c, (hc, Tinf, eps) in cond.items():
                    TiK = Tinf + 273.15
                    h_tot = hc + eps * SIGMA * (TK ** 2 + TiK ** 2) * (TK + TiK)
                    hw += h_tot * W[c]
                    F += h_tot * W[c] * Tinf
                Amat = (self.M / dt + self.K + diags(hw)).tocsc()
                T = splu(Amat).solve(F)
                t += dt
                ts.append(t); Ts.append(T.copy()); et_idx.append(ie)
                dt *= 1.05
                if T_corte is not None and T.max() > T_corte:
                    j = int(np.argmax(T))
                    raise ValueError(
                        f"Cálculo detenido: T = {T[j]:.0f} °C supera el corte de {T_corte:g} °C "
                        f"en z = {self.geo['z'][j]*1000:.1f} mm, r = {self.geo['r'][j]*1000:.1f} mm, "
                        f"t = {t:.2f} s (etapa {ie + 1}). Bajá la potencia o el tiempo.")
                if parar is not None and parar(t - t_ini_et, T):
                    break
            if progreso:
                progreso(f"Térmico: etapa {ie + 1}/{len(etapas)} lista")
        return np.array(ts), np.array(Ts), np.array(et_idx)


def estimar_calentamiento(term, etapas, T0, aire, pts_mm, Ae1, Ae3, T_corte=None):
    """
    Simula las etapas hasta la primera de calentamiento (horno/inducción/llama) y la prolonga
    lo necesario para ver cuándo los puntos pts_mm [(z, r) superficie, (z, r) centro] cruzan
    Ae1 y Ae3. Devuelve dict con tiempos (desde el inicio de esa etapa) y T al fin de la etapa
    cargada; None si no hay etapa de calentamiento.
    """
    kc = next((k for k, e in enumerate(etapas) if e['tipo'] in ('horno', 'induccion', 'llama')), None)
    if kc is None:
        return None
    previas, e = etapas[:kc], dict(etapas[kc])
    T_ini = None
    if previas:
        _, TTp, _ = term.simular(previas, T0, aire, T_corte=T_corte)
        T_ini = TTp[-1]
    dur = e['dur']
    tope = 4 * 3600.0 if e['tipo'] == 'horno' else max(10 * dur, 120.0)
    e['dur'] = max(dur, tope)
    pw = sonda_pesos(term.geo, pts_mm)
    val = lambda T, w: float(T[w[0]] @ w[1]) if w is not None else float('nan')

    estado = {'corte_t': None}
    superficial = e['tipo'] in ('induccion', 'llama')

    def parar(tt, T):
        if T_corte is not None and T.max() > T_corte:
            estado['corte_t'] = tt
            return True
        if tt < dur:
            return False
        pts_ok = pw[:1] if superficial else pw      # temple superficial: basta la superficie
        return all(val(T, w) >= Ae3 for w in pts_ok if w is not None)
    t, TT, _ = term.simular([e], T0, aire, parar=parar, T_ini=T_ini)
    out = {'etapa': kc, 'tipo': e['tipo'], 'dur': dur, 'corte': None, 'tope': tope, 'puntos': [],
           'corte_t': estado['corte_t']}
    for w in pw:
        if w is None:
            out['puntos'].append(None)
            continue
        Tp = TT[:, w[0]] @ w[1]
        cruces = {}
        for nom, Tc in (('Ae1', Ae1), ('Ae3', Ae3)):
            i = np.argmax(Tp >= Tc)
            cruces[nom] = (float(np.interp(Tc, [Tp[i - 1], Tp[i]], [t[i - 1], t[i]]))
                           if Tp[i] >= Tc and i > 0 else (0.0 if Tp[0] >= Tc else None))
        cruces['T_fin'] = float(np.interp(dur, t, Tp))
        cruces['T_max'] = float(Tp.max())
        out['puntos'].append(cruces)
    out['t_sim'] = float(t[-1])
    return out


# =====================================================================
# 3) METALURGIA POR NODO
# =====================================================================
def micro_normalizado(comp, G, v_norm):
    """Microestructura inicial: enfriamiento lineal a v_norm °C/s con el mismo modelo."""
    res = A.calcular_cct(comp, G, [v_norm])[v_norm]
    return A.fracciones(res)


def _transformar_nodo(args):
    comp, G, t, T, Ae3 = args
    if T[0] < Ae3 + 1:
        t = np.concatenate(([t[0] - 1e-6], t))
        T = np.concatenate(([Ae3 + 1.0], T))
    return A.fracciones(A.transformar_ruta(comp, G, t, T))


def metalurgia(comp, G, t, TT, fr0, dAc=0.0, progreso=None, paralelo=True):
    comp = A.completar_comp(comp)
    Ae1, Ae3 = s.Ae1_Calc(comp) + dAc, s.Ae3_Calc(comp) + dAc
    Ae3_mod = s.Ae3_Calc(comp)
    N = TT.shape[1]
    Tmax = TT.max(axis=0)
    kmax = TT.argmax(axis=0)
    faus = np.clip((Tmax - Ae1) / (Ae3 - Ae1), 0, 1)
    claves = A.FASES + ['a']
    fr = {p: np.full(N, fr0[p]) for p in claves}
    trabajos = [j for j in range(N) if faus[j] > 0]
    args = [(comp, G, t[kmax[j]:], TT[kmax[j]:, j], Ae3_mod) for j in trabajos]
    if paralelo and len(args) > 60:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor() as ex:
            resultados = list(ex.map(_transformar_nodo, args, chunksize=max(1, len(args) // 64)))
    else:
        resultados = []
        for i, a_ in enumerate(args):
            resultados.append(_transformar_nodo(a_))
            if progreso and i % 50 == 0:
                progreso(f"Metalurgia: {i}/{len(args)} nodos")
    for j, frc in zip(trabajos, resultados):
        for p in claves:
            fr[p][j] = faus[j] * frc[p] + (1 - faus[j]) * fr0[p]
    fr['aus'] = faus
    fr['Tmax'] = Tmax
    return fr


# =====================================================================
# 4) UTILIDADES DE POST-PROCESO
# =====================================================================
def perfil_radial(geo, fr, z_mm, n=200):
    """Valores a lo largo del radio a la altura z (mm), desde la superficie hacia el eje."""
    import matplotlib.tri as mtri
    tr = mtri.Triangulation(geo['z'] * 1000, geo['r'] * 1000, geo['tri'])
    finder = tr.get_trifinder()
    rr = np.linspace(geo['Rmax'], 0, n)
    zz = np.full(n, z_mm)
    dentro = finder(zz, rr) >= 0
    out = {'r': rr[dentro]}
    rs = rr[dentro].max() if dentro.any() else 0
    out['prof'] = rs - rr[dentro]
    for kk, v in fr.items():
        it = mtri.LinearTriInterpolator(tr, v)
        out[kk] = np.asarray(it(zz[dentro], rr[dentro]))
    return out


def profundidad_umbral(perf, clave='m', umbral=0.5):
    """Profundidad (mm) desde la superficie hasta donde la fracción cae por debajo del umbral."""
    v, d = perf[clave], perf['prof']
    if len(v) == 0 or v[0] < umbral:
        return 0.0
    abajo = np.where(v < umbral)[0]
    if len(abajo) == 0:
        return float(d[-1])
    i = abajo[0]
    return float(np.interp(umbral, [v[i], v[i - 1]], [d[i], d[i - 1]]))


def sonda_pesos(geo, puntos_mm):
    """Para cada punto (z, r) en mm: (nodos del triángulo, pesos baricéntricos) o None si cae afuera."""
    import matplotlib.tri as mtri
    zz, rr = geo['z'] * 1000, geo['r'] * 1000
    tr = mtri.Triangulation(zz, rr, geo['tri'])
    finder = tr.get_trifinder()
    out = []
    for z, r in puntos_mm:
        it = int(finder(z, r))
        if it < 0:
            out.append(None)
            continue
        n = geo['tri'][it]
        x1, x2, x3 = zz[n]; y1, y2, y3 = rr[n]
        det = (y2 - y3) * (x1 - x3) + (x3 - x2) * (y1 - y3)
        l1 = ((y2 - y3) * (z - x3) + (x3 - x2) * (r - y3)) / det
        l2 = ((y3 - y1) * (z - x3) + (x1 - x3) * (r - y3)) / det
        out.append((n, np.array([l1, l2, 1 - l1 - l2])))
    return out


def sonda_indices(geo, puntos_mm):
    P = np.vstack([geo['z'] * 1000, geo['r'] * 1000]).T
    return [int(np.argmin(np.hypot(P[:, 0] - z, P[:, 1] - r))) for z, r in puntos_mm]
