import simpy
import numpy as np
import pandas as pd
import scipy.stats as st
from simulacion_optimizacion import Gimnasio
from config import TASAS_LLEGADA, CONFIGURACION_BASE
import gc
alpha = 0.05

n = 600 #cant replicas
nc = 100 #obs para estimar coef de control
seed = 676767

esperanzas_llegadas = {}
for perfil, bloques in TASAS_LLEGADA.items():
    esperanza = 0
    for inicio, fin, tasa in bloques:
        esperanza += (fin-inicio)/60 * tasa
    esperanzas_llegadas[perfil] = esperanza
esperanza_total_llegadas = sum(esperanzas_llegadas.values())

print("Esperanzas por perfil:", esperanzas_llegadas)
print("Esperanza total:", esperanza_total_llegadas)

def simular_jornada(semilla,x=CONFIGURACION_BASE,generar_log=False):
    env = simpy.Environment()
    gimnasio = Gimnasio(env,seed=semilla,x=x,generar_log=generar_log)
    gimnasio.iniciar()
    env.run(until=gimnasio.fin_replica)
    gimnasio.registrar_cambio_ocupacion()
    indicadores_usuarios = gimnasio.indicadores_usuarios()
    indicadores_recursos = gimnasio.indicadores_recursos()
    costos = gimnasio.calcular_costos()
    resultados = {
        "semilla": semilla,
        "costo_operacional_total": costos["total"],
        "insatisfaccion_promedio": indicadores_usuarios["insatisfaccion_promedio_admitidos"],
        "utilizacion_entrenadores": indicadores_recursos["utilizacion_entrenadores"],
        "llegadas_totales": gimnasio.total_llegadas,
        "llegadas_E": gimnasio.llegadas_por_perfil["E"],
        "llegadas_X": gimnasio.llegadas_por_perfil["X"],
        "llegadas_F": gimnasio.llegadas_por_perfil["F"],
        "llegadas_I": gimnasio.llegadas_por_perfil["I"],
        "control_fallas": gimnasio.control_fallas,
        "control_asistencia": gimnasio.control_asistencia,
        "control_duracion_con_pt":gimnasio.control_duracion_con_pt,
        "control_duracion_sin_pt": gimnasio.control_duracion_sin_pt}

    return resultados

def simular_replicas(n,seed,x=CONFIGURACION_BASE):
    resultados = []
    for i in range(n):
        semilla = seed + i
        jornada = simular_jornada(semilla,x)
        resultados.append(jornada)
        if (i+1) % 10 == 0:
            gc.collect()
        if (i+1) % 10 == 0 or i+1 == n:
            print("Réplicas completadas:", i+1, "/", n)
    return pd.DataFrame(resultados)

