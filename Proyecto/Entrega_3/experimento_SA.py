import pandas as pd
import matplotlib.pyplot as plt
from SA_Modelo import ModeloGimnasio
from SA_Algoritmo import SimulatedAnneling
from config import CONFIGURACION_BASE
from time import perf_counter

inicio = perf_counter()
modelo = ModeloGimnasio(nc=100)
dominio = [list(range(2)) for i in range(3)]+[list(range(6)) for i in range(3)]

#piloto compartido y estimacion de referencia
semilla_piloto = 310000
semilla_base = 310100
n_base = 100
modelo.calibrar(seed=semilla_piloto)
pd.DataFrame(modelo.coeficientes,index=modelo.controles).to_csv("coeficientes_SA.csv",sep=";",decimal=",",index_label="control")
modelo.set_configuracion(CONFIGURACION_BASE)
modelo.simular(n=n_base,seed=semilla_base)
d_base = modelo.get_d_hat()
costo_base = modelo.get_f_hat()
print("Insatisfaccion base:",d_base)
print("Costo base:",costo_base)
pd.DataFrame([{"insatisfaccion_base":d_base,"costo_base":costo_base,"jornadas":modelo.nc+n_base,"jornadas_piloto":modelo.nc,"jornadas_estimacion":n_base,"semilla_piloto":semilla_piloto,"semilla":semilla_base}]).to_csv("referencia_optimizacion.csv",sep=";",decimal=",",index=False)

#parametros de los experimentos
experimentos = [(20,10,410000),(10,20,510000)]
resultados = []
mejores = []
resumen = []
evolucion = []

for i,(iteraciones,L,seed_sim) in enumerate(experimentos):
    print("\nEXPERIMENTO",i+1)
    sa = SimulatedAnneling(temp=20000,max_iter=iteraciones,L=L,debug=True)
    sa.set_problema(modelo,dominio,d_base)
    sa.optimizar(x0=CONFIGURACION_BASE,seed=2133,seed_sim=seed_sim)
    sa.print_resultado()

    #resultados por configuracion
    for x in sa.A:
        costo = sa.A[x]/sa.C[x]
        insatisfaccion = sa.D[x]/sa.C[x]
        resultados.append({"experimento":i+1,"configuracion":x,"costo":costo,"insatisfaccion":insatisfaccion,"factible":insatisfaccion<=d_base or x==CONFIGURACION_BASE,"observaciones":sa.C[x]})

    #tres mejores candidatos factibles
    for x in sa.get_mejores(3):
        mejores.append({"experimento":i+1,"configuracion":x,"costo":sa.A[x]/sa.C[x],"insatisfaccion":sa.D[x]/sa.C[x],"observaciones":sa.C[x]})

    #resumen del experimento
    resumen.append({"experimento":i+1,"temperatura":sa.temp,"iteraciones":iteraciones,"L":L,"evaluaciones":2*iteraciones,"configuraciones_distintas":len(sa.A),"jornadas_piloto":modelo.nc,"jornadas_busqueda":sa.jornadas_totales,"jornadas_referencia":n_base,"jornadas_totales":sa.jornadas_totales+modelo.nc+n_base})

    #evolucion del mejor costo
    jornadas = [2*(k+1)*L for k in range(iteraciones)]
    for k in range(iteraciones):
        evolucion.append({"experimento":i+1,"iteracion":k+1,"jornadas":jornadas[k],"mejor_configuracion":sa.x_estrella[k],"mejor_costo":sa.f_hat_x_estrella[k]})

    plt.plot(jornadas,sa.f_hat_x_estrella,marker="o",label="Experimento "+str(i+1))

    #guardar resultados
    pd.DataFrame(resultados).to_csv("resultados_SA.csv",sep=";",decimal=",",index=False)
    pd.DataFrame(mejores).to_csv("mejores_SA.csv",sep=";",decimal=",",index=False)
    pd.DataFrame(resumen).to_csv("resumen_SA.csv",sep=";",decimal=",",index=False)
    pd.DataFrame(evolucion).to_csv("evolucion_SA.csv",sep=";",decimal=",",index=False)

plt.xlabel("Jornadas simuladas durante la busqueda")
plt.ylabel("Mejor costo estimado")
plt.title("Evolucion Simulated Annealing")
plt.legend()
plt.grid()
plt.savefig("evolucion_SA.png",dpi=300,bbox_inches="tight")
plt.close()

print("\nRESUMEN")
print(pd.DataFrame(resumen))
print("\nMEJORES CONFIGURACIONES")
print(pd.DataFrame(mejores))

print("Jornadas totales reales:",modelo.nc+n_base+sum(r["jornadas_busqueda"] for r in resumen))
print("Tiempo total (segundos):",round(perf_counter()-inicio,2))