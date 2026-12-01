import numpy as np
import pandas as pd
import scipy.stats as st
from config import TASAS_LLEGADA

alpha = 0.05
n = 600
nc = 100

datos = pd.read_csv("datos_reduccion_varianza.csv", sep=";", decimal=",")
datos_piloto = datos.iloc[:nc]
datos_estimacion = datos.iloc[nc:]
metricas = ["costo_operacional_total", "insatisfaccion_promedio", "utilizacion_entrenadores"]

esperanzas_llegadas = {}
for perfil, bloques in TASAS_LLEGADA.items():
    esperanza = 0
    for inicio, fin, tasa in bloques:
        esperanza += (fin-inicio)/60 * tasa
    esperanzas_llegadas[perfil] = esperanza
esperanza_total = sum(esperanzas_llegadas.values())


def calcular_estadisticos(observaciones):
    cantidad = len(observaciones)
    estimador = np.average(observaciones)
    varianza_muestral = np.var(observaciones, ddof=1)
    varianza_estimador = varianza_muestral / cantidad
    largo = st.t.ppf(1-alpha/2, df=cantidad-1) * np.sqrt(varianza_estimador)
    ic = [float(estimador-largo), float(estimador+largo)]
    return {"observaciones": cantidad, "estimador": estimador, "varianza_muestral": varianza_muestral,
        "varianza_estimador": varianza_estimador, "IC_inferior": ic[0], "IC_superior": ic[1]}

def calcular_coeficiente_simple(X, Y, varianza_Y):
    covarianza = np.cov(X,Y)[0][1]
    c_optimo = -covarianza /varianza_Y
    return c_optimo

def aplicar_control_simple(X, Y, esperanza_Y, c_optimo):
    X_control = X + c_optimo * (Y-esperanza_Y)
    return X_control

def calcular_reduccion_varianza(varianza_base, varianza_control):
    reduccion = 100 * (1-varianza_control/varianza_base)
    return reduccion

def calcular_coeficientes_multiples(X, Y):
    matriz_cov = np.cov(np.column_stack((Y, X)), rowvar=False) #cada columna representa una variable y cada fila una jornada
    #np.column_stack agrega la matriz X a la Y (aumentar la matriz)
    matriz_controles = matriz_cov[:-1, :-1] #seleccionamos todas las filas y columnas excetpo las ultimas
    covarianzas = matriz_cov[:-1, -1] #selecciona la última columna eliminando su último elemento
    coeficientes = np.linalg.solve( matriz_controles, -covarianzas) #np.linalg.solve resuelve sist de ecuaciones 
    return coeficientes

def aplicar_control_multiple(X, Y, esperanzas, coeficientes):
    X_control = X.copy()
    for j in range(len(coeficientes)):
        X_control += coeficientes[j] * (Y[:, j] - esperanzas[j])
    return X_control


#SIN REDUCCION DE VARIANZA
resultados = []
varianzas_base = {}
for metrica in metricas:
    observaciones = datos[metrica].to_numpy()
    resultado = calcular_estadisticos(observaciones)
    resultado["metrica"] = metrica
    resultado["estrategia"] = "Réplicas independientes"
    resultado["jornadas_totales"] = n
    resultado["jornadas_piloto"] = 0
    resultado["reduccion_varianza"] = 0
    varianzas_base[metrica] = resultado["varianza_estimador"]
    resultados.append(resultado)

#Variable deControl simple
for metrica in metricas:
    X_piloto = datos_piloto[metrica].to_numpy()
    Y_piloto = datos_piloto["llegadas_totales"].to_numpy()
    c_optimo = calcular_coeficiente_simple(X_piloto, Y_piloto, esperanza_total)
    X = datos_estimacion[metrica].to_numpy()
    Y = datos_estimacion["llegadas_totales"].to_numpy()
    observaciones_control = aplicar_control_simple(X, Y, esperanza_total, c_optimo)
    resultado = calcular_estadisticos(observaciones_control)
    resultado["metrica"] = metrica
    resultado["estrategia"] = "Variable de control simple"
    resultado["jornadas_totales"] = n
    resultado["jornadas_piloto"] = nc
    resultado["coeficientes"] = {"Llegadas totales": float(c_optimo)}
    resultado["reduccion_varianza"] = calcular_reduccion_varianza(varianzas_base[metrica], resultado["varianza_estimador"])
    resultados.append(resultado)


#varias variales dde control
for metrica in metricas:
    X_piloto = datos_piloto[metrica].to_numpy()
    X = datos_estimacion[metrica].to_numpy()
    observaciones_control = X.copy()
    coeficientes = {}
    for perfil in ["E", "X", "F", "I"]:
        esperanza = esperanzas_llegadas[perfil]
        Y_piloto = datos_piloto["llegadas_" + perfil].to_numpy()
        c_optimo = calcular_coeficiente_simple(X_piloto, Y_piloto, esperanza)
        Y = datos_estimacion["llegadas_" + perfil].to_numpy()
        observaciones_control += c_optimo * (Y-esperanza)
        coeficientes[perfil] = float(c_optimo)
    resultado = calcular_estadisticos(observaciones_control)
    resultado["metrica"] = metrica
    resultado["estrategia"] = "Variables de control multiples"
    resultado["jornadas_totales"] = n
    resultado["jornadas_piloto"] = nc
    resultado["coeficientes"] = coeficientes
    resultado["reduccion_varianza"] = calcular_reduccion_varianza(varianzas_base[metrica], resultado["varianza_estimador"])
    resultados.append(resultado)

#variables control multiples amploadas
controles = ["llegadas_E", "llegadas_X", "llegadas_F", "llegadas_I", "control_fallas", "control_asistencia", "control_duracion_con_pt", "control_duracion_sin_pt"]
esperanzas = np.array([esperanzas_llegadas["E"], esperanzas_llegadas["X"], esperanzas_llegadas["F"], esperanzas_llegadas["I"], 0, 0, 0, 0])

for metrica in metricas:
    X_piloto = datos_piloto[metrica].to_numpy()
    Y_piloto = datos_piloto[controles].to_numpy()
    coeficientes = calcular_coeficientes_multiples(X_piloto, Y_piloto)
    X = datos_estimacion[metrica].to_numpy()
    Y = datos_estimacion[controles].to_numpy()
    observaciones_control = aplicar_control_multiple(X, Y, esperanzas, coeficientes)
    resultado = calcular_estadisticos(observaciones_control)
    resultado["metrica"] = metrica
    resultado["estrategia"] = "Variables de control multiples ampliadas"
    resultado["jornadas_totales"] = n
    resultado["jornadas_piloto"] = nc
    resultado["coeficientes"] = dict(zip(controles, coeficientes.tolist()))
    resultado["reduccion_varianza"] = calcular_reduccion_varianza(varianzas_base[metrica], resultado["varianza_estimador"])
    resultados.append(resultado)

print("\n------ RESULTADOS REDUCCION DE VARIANZA ------")
estrategia_anterior = None
for resultado in resultados:
    if resultado["estrategia"] != estrategia_anterior:
        print("\n========================================")
        print("Estrategia:", resultado["estrategia"])
        print("========================================")
        estrategia_anterior = resultado["estrategia"]
    print("\nMedida de desempeño:", resultado["metrica"])
    print("Jornadas totales:", resultado["jornadas_totales"])
    print("Jornadas piloto:", resultado["jornadas_piloto"])
    print("Observaciones:", resultado["observaciones"])
    if "coeficientes" in resultado:
        print("Coeficientes óptimos estimados:")
        for control, coeficiente in resultado["coeficientes"].items():
            print("  ", control, ":", coeficiente)
    print("Estimador:", resultado["estimador"])
    print("Varianza muestral:", resultado["varianza_muestral"])
    print("Varianza del estimador:", resultado["varianza_estimador"])
    print("Intervalo de confianza:", [resultado["IC_inferior"], resultado["IC_superior"]])
    print(f'Reducción de varianza: {resultado["reduccion_varianza"]:.2f}%')