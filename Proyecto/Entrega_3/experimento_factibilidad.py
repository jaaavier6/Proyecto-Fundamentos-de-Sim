import numpy as np
import pandas as pd
import scipy.stats as st
import matplotlib.pyplot as plt
from ast import literal_eval
from time import perf_counter
from SA_Modelo import ModeloGimnasio
from config import CONFIGURACION_BASE

N_REP = 50
SEED_SIM = 710000
alpha = 0.05

def intervalo_welch(X,Y,alpha):
    n,m = len(X),len(Y)
    mediaX,mediaY = np.average(X),np.average(Y)
    varianzaX,varianzaY = np.var(X,ddof=1),np.var(Y,ddof=1)
    largo = st.norm.ppf(1-alpha/2)*np.sqrt(varianzaX/n+varianzaY/m)
    return [mediaX-mediaY-largo,mediaX-mediaY+largo]

if __name__ == "__main__":
    inicio = perf_counter()
    modelo = ModeloGimnasio()

    #reutilizar coeficientes de control
    coeficientes = pd.read_csv("coeficientes_SA.csv",sep=";",decimal=",",index_col="control")
    for metrica in modelo.metricas:
        modelo.coeficientes[metrica] = coeficientes.loc[modelo.controles,metrica].to_numpy()

    #obtener candidatos de SA y Optuna
    sa = pd.read_csv("mejores_SA.csv",sep=";",decimal=",")
    optuna = pd.read_csv("resultados_Optuna.csv",sep=";",decimal=",")
    candidatos_SA = sa.loc[sa["experimento"]==1,"configuracion"].tolist()
    candidatos_Optuna = optuna.loc[optuna["ranking_final"]>0,"configuracion"].tolist()
    sistemas = {CONFIGURACION_BASE:"Base"}
    for metodo,candidatos in [("SA",candidatos_SA),("Optuna",candidatos_Optuna)]:
        for candidato in candidatos:
            x = literal_eval(candidato)
            if x!=CONFIGURACION_BASE:
                sistemas[x] = sistemas[x]+"/"+metodo if x in sistemas else metodo

    #correccion de Bonferroni
    k = len(sistemas)
    alpha_prima = alpha/(k-1)
    print("Configuraciones:",k)
    print("Alpha individual:",alpha_prima)

    #simular todos los sistemas con jornadas nuevas
    datos = {}
    costos = {}
    semillas = {}
    for i,x in enumerate(sistemas):
        semilla = SEED_SIM+i*N_REP
        print("\nConfiguracion:",x,"Origen:",sistemas[x])
        modelo.set_configuracion(x)
        modelo.simular(n=N_REP,seed=semilla)
        datos[x] = modelo.resultados["insatisfaccion_promedio"].copy()
        costos[x] = modelo.get_f_hat()
        semillas[x] = semilla

    #intervalos simultaneos respecto a la base
    datos_base = datos[CONFIGURACION_BASE]
    resultados = []
    for x in sistemas:
        if x==CONFIGURACION_BASE:
            inferior,superior = None,None
            estado = "Base"
        else:
            inferior,superior = intervalo_welch(datos[x],datos_base,alpha_prima)
            if superior<=0:
                estado = "Factible"
            elif inferior>0:
                estado = "Infactible"
            else:
                estado = "No concluyente"

        resultados.append({"origen":sistemas[x],"configuracion":x,"costo":costos[x],"insatisfaccion":np.mean(datos[x]),"diferencia":np.mean(datos[x])-np.mean(datos_base),"IC_inferior":inferior,"IC_superior":superior,"estado":estado,"observaciones":N_REP,"semilla":semillas[x]})

    tabla = pd.DataFrame(resultados)
    tabla.to_csv("resultados_factibilidad.csv",sep=";",decimal=",",index=False)
    print("\nRESULTADOS DE FACTIBILIDAD")
    print(tabla.to_string(index=False))

    #comparacion de la evolucion de SA y Optuna
    evolucion_SA = pd.read_csv("evolucion_SA.csv",sep=";",decimal=",")
    evolucion_SA = evolucion_SA[evolucion_SA["experimento"]==1]
    plt.plot(evolucion_SA["jornadas"],evolucion_SA["mejor_costo"],label="Simulated Annealing")
    plt.plot(optuna["jornadas"],optuna["mejor_costo"],label="Optuna")
    plt.xlabel("Jornadas simuladas durante la busqueda")
    plt.ylabel("Mejor costo estimado (CLP)")
    plt.title("Comparacion SA y Optuna")
    plt.legend()
    plt.grid()
    plt.savefig("comparacion_SA_Optuna.png",dpi=300,bbox_inches="tight")
    plt.close()

    print("\nJornadas nuevas simuladas:",k*N_REP)
    print("Tiempo total (segundos):",round(perf_counter()-inicio,2))