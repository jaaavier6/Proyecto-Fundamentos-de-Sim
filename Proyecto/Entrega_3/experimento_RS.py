import numpy as np
import pandas as pd
import scipy.stats as st
from ast import literal_eval
from time import perf_counter
from SA_Modelo import ModeloGimnasio
from config import CONFIGURACION_BASE

def varianzas_diferencias(datos):
    k = len(datos)
    n = len(datos[0])
    x_bar = np.mean(datos,axis=1)
    varianzas = np.zeros(int(k*(k-1)/2))
    index = 0
    for i in range(k):
        for l in range(i+1,k):
            varianzas[index] = np.sum(np.power(datos[i]-datos[l]-x_bar[i]+x_bar[l],2))/(n-1)
            index += 1
    return varianzas

def intervalos_MCB(x_bar,delta):
    k = len(x_bar)
    IC = []
    for i in range(k):
        x_bar_sin_i = x_bar.copy()
        x_bar_sin_i[i] = np.inf
        minimo = np.min(x_bar_sin_i)
        IC.append([np.min([0,x_bar[i]-minimo-delta]),np.max([0,x_bar[i]-minimo+delta])])
    return IC

if __name__ == "__main__":
    inicio = perf_counter()
    alpha = 0.05
    n0 = 30
    delta = 5000
    SEED_SIM = 810000

    modelo = ModeloGimnasio()

    #reutilizar coeficientes de control
    coeficientes = pd.read_csv("coeficientes_SA.csv",sep=";",decimal=",",index_col="control")
    for metrica in modelo.metricas:
        modelo.coeficientes[metrica] = coeficientes.loc[modelo.controles,metrica].to_numpy()

    #seleccionar los tres mejores candidatos factibles de 2c
    factibilidad = pd.read_csv("resultados_factibilidad.csv",sep=";",decimal=",")
    candidatos = factibilidad[factibilidad["estado"]=="Factible"].sort_values("costo").head(3)
    sistemas = [CONFIGURACION_BASE]+[literal_eval(x) for x in candidatos["configuracion"]]
    origenes = ["Base"]+candidatos["origen"].tolist()
    k = len(sistemas)
    semillas = [SEED_SIM+i*100000 for i in range(k)]

    print("\n=== Ranking & Selection a la Bonferroni ===")

    #primera etapa
    inicio_piloto = perf_counter()
    datos_modelos = np.zeros(shape=(k,n0))
    for i in range(k):
        print("\nConfiguracion:",sistemas[i])
        modelo.set_configuracion(sistemas[i])
        modelo.simular(n=n0,seed=semillas[i])
        datos_modelos[i] = modelo.resultados["costo_operacional_total"]

    tiempo_piloto = perf_counter()-inicio_piloto
    print("\nEstimaciones preliminares con n0 =",n0)
    print(np.mean(datos_modelos,axis=1))

    #estimar varianzas de las diferencias
    S_cuadrado = varianzas_diferencias(datos_modelos)

    #calcular numero de replicas totales
    t = st.t.ppf(1-alpha/(k-1),df=n0-1)
    aux = S_cuadrado*t*t/(delta*delta)
    n = int(np.max([n0,np.ceil(np.max(aux))]))

    print("\nVarianzas de las diferencias:",S_cuadrado)
    print("Valor t:",t)
    print("Replicas necesarias por sistema:",n)
    print("Replicas adicionales por sistema:",n-n0)
    print("Jornadas totales necesarias:",k*n)
    print("Tiempo adicional estimado (segundos):",round(tiempo_piloto*(n-n0)/n0,2))

    #evitar ejecutar presupuestos excesivos sin revision
    if n>100000:
        raise ValueError("El presupuesto supera el rango de semillas definido")
    if k*n>1000:
        respuesta = input("Se requieren mas de 1000 jornadas. Continuar? (s/n): ")
        if respuesta.lower()!="s":
            raise SystemExit("Procedimiento detenido antes de la segunda etapa")

    #segunda etapa: simular solamente las replicas adicionales
    metricas = np.zeros(k)
    for i in range(k):
        datos = datos_modelos[i].copy()
        if n>n0:
            print("\nReplicas adicionales para:",sistemas[i])
            modelo.set_configuracion(sistemas[i])
            modelo.simular(n=n-n0,seed=semillas[i]+n0)
            datos = np.concatenate((datos,modelo.resultados["costo_operacional_total"]))
        metricas[i] = np.mean(datos)

    #seleccionar el mejor sistema
    mejor_sistema = 0
    mejor_valor = metricas[0]
    for i in range(1,k):
        if metricas[i]<mejor_valor:
            mejor_sistema = i
            mejor_valor = metricas[i]

    #intervalos comparando con el mejor
    ic = intervalos_MCB(metricas,delta)
    alternativas_similares = []
    resultados = []

    print("\nIC comparando con el mejor (MCB)")
    for i in range(k):
        print(f"{sistemas[i]}: Costo = {metricas[i]:.2f}, IC = [{ic[i][0]:.2f}; {ic[i][1]:.2f}]")
        if ic[i][0]<0:
            alternativas_similares.append(sistemas[i])
        resultados.append({"origen":origenes[i],"configuracion":sistemas[i],"costo":metricas[i],"IC_inferior":ic[i][0],"IC_superior":ic[i][1],"posible_mejor":ic[i][0]<0,"seleccionado":i==mejor_sistema,"n0":n0,"observaciones":n,"delta":delta,"alpha":alpha,"semilla":semillas[i]})

    print("\nMejor sistema:",sistemas[mejor_sistema])
    print("Costo estimado:",mejor_valor)
    print("Alternativas similares:",alternativas_similares)
    print("Jornadas iniciales:",k*n0)
    print("Jornadas adicionales:",k*(n-n0))
    print("Jornadas nuevas totales:",k*n)

    pd.DataFrame(resultados).to_csv("resultados_RS.csv",sep=";",decimal=",",index=False)
    print("Tiempo total (segundos):",round(perf_counter()-inicio,2))