# cct_app — CCT, TTT y temple de eje para aceros de baja aleación

Ventana en Python (Tkinter + matplotlib) que calcula:

- **CCT** con el modelo de Collins et al. (fracciones finales por velocidad de enfriamiento).
- **TTT** isotérmica con las ecuaciones de Li.
- **Temple de un eje cilíndrico**: conducción radial 1D con convección h en la superficie, curvas T(t) de superficie / R/2 / núcleo y perfil de fases de núcleo a superficie.

## Uso

```
pip install -r requirements.txt
python cct_app.py
```

## Origen del modelo

`steel_cct_predictor.py` es de **Joshua Collins** (University of Manchester), licencia MIT:
https://github.com/JoshUoM/Steel-CCT-Predictor — Zenodo 10.5281/zenodo.7767620

Paper: Collins, Piemonte, Taylor, Fellowes, Pickering, *A Rapid, Open-Source CCT Predictor for
Low-Alloy Steels, and Its Application to Compositionally Heterogeneous Material*,
Metals 2023, 13(7), 1168.

Cambios sobre el original (aplicados también en tiempo de ejecución por `cct_app.py`):
1. `integrate.trapz` → `integrate.trapezoid` (eliminado en SciPy ≥ 1.14).
2. `T0_Calc`: `return` fuera del lazo (antes solo sumaba el primer aleante).

## Supuestos y limitaciones

- Aceros de baja aleación; grano y composición homogéneos (no modela gradiente de C de cementación).
- Modelo térmico: k, cp, h constantes; sin calor latente; cilindro infinito.
- TTT: cada fase como curva C independiente, sin partición de carbono.
- Sin validar contra CCT de atlas / Jominy. Fuentes de cada dato en la pestaña **Fuentes**.
