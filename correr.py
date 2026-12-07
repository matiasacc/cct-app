import matplotlib.pyplot as plt
import steel_cct_predictor as s

comp  = {'C':0.80, 'Mn':0.0, 'Si':0.0, 'Cr':0.0, 'Mo':0.0}  # % en peso (4140)
G     = 8                                                     # grano austenítico ASTM
rates = [0.1, 0.3, 1, 3, 10, 30, 100, 200, 500]                         # °C/s

Ts = s.Steel_CCT_Calculator(comp, G, rates)
print(s.CCT_Fractions(Ts, rates))
print("Ae3", s.Ae3_Calc(comp), "Ae1", s.Ae1_Calc(comp),
      "Bs", s.Bs_Calc(comp), "Ms", s.Ms_Calc(comp))

s.CCT_Plotter(Ts, comp, rates)
plt.show()