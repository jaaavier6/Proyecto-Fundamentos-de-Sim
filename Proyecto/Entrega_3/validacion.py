import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy.stats as st
from scipy.stats import mannwhitneyu

alpha = 0.05

#cargar datos
datos_reales = pd.read_csv("validar_gimnasio.csv", sep=";", decimal=",")
datos_reales.columns = datos_reales.columns.str.strip()

datos_reales_costo = pd.read_csv("referencia_50.csv", sep=";", decimal=",")
datos_reales_costo.columns = datos_reales_costo.columns.str.strip()

datos_simulados = pd.read_csv("metricas_300_replicas.csv", sep=";", decimal=",")
datos_simulados.columns = datos_simulados.columns.str.strip()


insatisfaccion_promedio_real = datos_reales["mean_dissatisfaction"].to_numpy()
insatisfaccion_promedio_simulada = datos_simulados["insatisfaccion_promedio_admitidos"].to_numpy()

utilizacion_entrenadores_real = datos_reales["trainer_utilization"].to_numpy()
utilizacion_entrenadores_simulada = datos_simulados["utilizacion_entrenadores"].to_numpy()

costo_operacional_total_real = datos_reales_costo["total_cost"].to_numpy()
costo_operacional_total_simulado = datos_simulados["costo_operacional_total"].to_numpy()

"""
#histogramas 
bins_insatisfaccion_promedio = np.histogram_bin_edges(np.concatenate((insatisfaccion_promedio_real, insatisfaccion_promedio_simulada)),bins=15)
bins_utilizacion_entrenadores = np.histogram_bin_edges(np.concatenate((utilizacion_entrenadores_real, utilizacion_entrenadores_simulada)),bins=15)

def graficar_histograma(datos_reales, datos_simulados, bins, titulo, eje_x):
    plt.figure(figsize=(8,5))
    plt.hist(datos_reales, bins=bins, density=True, alpha=0.5, label="Datos reales")
    plt.hist(datos_simulados, bins=bins, density=True, alpha=0.5, label="Datos simulados")
    plt.xlabel(f"{eje_x}")
    plt.ylabel("Densidad")
    plt.title(f"{titulo}")
    plt.legend()
    plt.show()

graficar_histograma(insatisfaccion_promedio_real,insatisfaccion_promedio_simulada,bins_insatisfaccion_promedio,"Distribución de la insatisfacción promedio","Índice de insatisfacción")
graficar_histograma(utilizacion_entrenadores_real, utilizacion_entrenadores_simulada, bins_utilizacion_entrenadores, "Distribución de la utilización de entrenadores", "Utilización")
"""

print("------ TEST MANN WHITNEY -------")
def test_mann_whitney(datos_reales, datos_simulados, medida_desempeno):
    U, p_value = mannwhitneyu(datos_reales, datos_simulados, method = "asymptotic")
    print(f"\nMedida de desempeño: {medida_desempeno}")
    print("U=", U)
    print("p_value", p_value)
    if p_value < alpha:
        print("Hay evidencia para RECHAZAR H0")
    else:
        print("NO hay evidencia para rechazar H0")
    return U, p_value


test_mann_whitney(insatisfaccion_promedio_real,insatisfaccion_promedio_simulada,"Insatisfacción promedio")
test_mann_whitney(utilizacion_entrenadores_real,utilizacion_entrenadores_simulada,"Utilización de entrenadores")
test_mann_whitney(costo_operacional_total_real,costo_operacional_total_simulado,"Costo operacional total diario")

print("\n ------ INTERVALO WELCH -------")
def intervalo_welch(datos_reales, datos_simulados, medida_desempeno):
    print(f"\nMedida de desempeño: {medida_desempeno}")
    n = len(datos_reales)
    m = len(datos_simulados)
    mediaX = np.average(datos_reales)
    mediaY = np.average(datos_simulados)
    varianzaX = np.var(datos_reales,ddof=1)
    varianzaY = np.var(datos_simulados, ddof=1)
    f = np.power(varianzaX/n + varianzaY/m, 2)/( np.power(varianzaX/n,2)/(n-1) +  np.power(varianzaY/m,2)/(m-1) )
    largo = st.t.ppf(1 - alpha / 2,df=f)*np.sqrt(varianzaX/n + varianzaY/m)
    #largo = st.norm.ppf(1 - alpha / 2)*np.sqrt(varianzaX/n + varianzaY/m) # con Normal(0,1)
    ic = [float(mediaX - mediaY - largo), float(mediaX - mediaY + largo)]
    print("Intervalo de confianza: ", ic)
    if ic[0] <= 0 <= ic[1]:
        print("El intervalo CONTIENE al 0, por lo que, NO hay evidencia para rechazar H0")
    else:
        print("El intervalo NO CONTIENE al 0, por lo que, HAY EVIDENCIA PARA RECHAZAR H0")


intervalo_welch(insatisfaccion_promedio_real,insatisfaccion_promedio_simulada,"Insatisfacción promedio")
intervalo_welch(utilizacion_entrenadores_real,utilizacion_entrenadores_simulada,"Utilización de entrenadores")
intervalo_welch(costo_operacional_total_real,costo_operacional_total_simulado,"Costo operacional total diario")