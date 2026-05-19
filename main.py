import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
import statsmodels.api as sm

def horas_a_numero(rango):
    if rango == "1 a 2 horas":
        return 1.5
    elif rango == "3 a 4 horas":
        return 3.5
    elif rango == "5 a 6 horas":
        return 5.5
    elif rango == "Más de 6 horas":
        return 7.0
    else:
        return rango


data = pd.read_csv("src/data2.csv")
# data2= pd.read_csv("src/data2.csv") 


x = [int(edad) for edad in data.iloc[:, 0]]
y = [horas_a_numero(rango) for rango in data.iloc[:, 1]]



# regresion
pendiente, intercepto, r_value, p_value, std_err = stats.linregress(x, y)


n = len(x)
y_pred = [intercepto + pendiente * x for x in x]

# Suma de cuadrados
ss_res = sum((y[i] - y_pred[i])**2 for i in range(n))  
ss_tot = sum((y[i] - np.mean(y))**2 for i in range(n)) 
r_cuadrado = 1 - (ss_res / ss_tot)

# Error es
mse = ss_res / (n - 2)  
rmse = np.sqrt(mse)  

# Error pendiente
x_mean = np.mean(x)
se_slope = np.sqrt(mse / sum((x - x_mean)**2 for x in x))

# Estadístico t 
t_statistic = pendiente / se_slope


t_critical = 2.0369  
ci_slope_lower = pendiente - t_critical * se_slope
ci_slope_upper = pendiente + t_critical * se_slope
ci_intercept_lower = intercepto - t_critical * std_err
ci_intercept_upper = intercepto + t_critical * std_err


print(f"   ecuacion = {intercepto:.4f} + {pendiente:.4f} × Edad")
print(f"   ŷ = {intercepto:.4f} {pendiente:+.4f}x")

print("\ncoeficinetes:")
print(f"   Intercepto (β₀): {intercepto:.4f}")
print(f"   Pendiente (β₁):  {pendiente:.4f}")


print(f"   Coeficiente de correlación (r): {r_value:.4f}")
print(f"   Coeficiente de determinación (r²): {r_cuadrado:.4f}")
print(f"   Porcentaje explicado: {r_cuadrado*100:.2f}%")
print(f"   Error estándar de la regresión: {rmse:.4f}")
print(f"   varianza residual: {mse:.4f}")

print("\n Prueba de Hipotesis:")
print(f"   H₀: β₁ = 0 (no hay relación)")
print(f"   H₁: β₁ ≠ 0 (sí hay relación)")
print(f"   Estadístico t: {t_statistic:.4f}")
print(f"   Valor p: {p_value:.6f}")
if p_value < 0.05:
    print(f"   p-value = {p_value:.4f} < 0.05 → Rechazamos H₀")
    print(f"   Existe una relación estadísticamente SIGNIFICATIVA")
else:
    print(f"  p-value = {p_value:.4f} > 0.05 → No rechazamos H₀")
    print(f"  NO hay evidencia suficiente de relación")

print("\n INTERVALOS DE CONFIANZA 95%")
print(f"   Para la pendiente (β₁): [{ci_slope_lower:.4f}, {ci_slope_upper:.4f}]")
print(f"   Para el intercepto (β₀): [{ci_intercept_lower:.4f}, {ci_intercept_upper:.4f}]")

print("\nDatos")
print(f"   Tamaño (n): {n}")
print(f"   Grados de libertad: {n-2}")
print(f"   Media de edades: {np.mean(x):.2f} años")
print(f"   Media de horas: {np.mean(y):.2f} horas")
print(f"   Desv. típica de edades: {np.std(x):.2f}")
print(f"   Desv. típica de horas: {np.std(y):.2f}")


print("\nPredicciones")
edades_ejemplo = [31, 30, 29, 28, 27]
for edad in edades_ejemplo:
    pred = intercepto + pendiente * edad
    print(f"   Edad {edad} años - {pred:.2f} horas de redes")


if pendiente > 0:
    print(f" Relación positiva: Por cada año que aumenta la edad, las horas")
    print(f" en redes sociales aumentan en {pendiente:.4f} horas o {pendiente*60:.2f} minutos")
else:
    print(f" Relación negativa: Por cada año que aumenta la edad, las horas")
    print(f" en redes sociales disminuyen en {abs(pendiente):.4f} horas o {abs(pendiente)*60:.2f} minutos")


plt.figure(figsize=(10, 8))


plt.scatter(x, y, alpha=0.7, s=60, color='blue', label='Datos observados')
x_linea = np.linspace(min(x), max(x), 100)
y_linea = intercepto + pendiente * x_linea
plt.plot(x_linea, y_linea, 'r-', linewidth=2, label='Línea de regresión')
plt.xlabel('Edad', fontsize=12)
plt.ylabel('Horas en redes sociales', fontsize=12)
plt.title('Regresión Lineal: Horas en redes sociales vs Edad', fontsize=14)
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)


plt.text(0.05, 0.95, f'y = {intercepto:.2f} {pendiente:+.2f}x\nr² = {r_cuadrado:.3f}',
         transform=plt.gca().transAxes, fontsize=11, verticalalignment='top',
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

plt.tight_layout()
plt.show()