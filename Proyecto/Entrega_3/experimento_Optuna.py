import optuna
import pandas as pd
from time import perf_counter
from SA_Modelo import ModeloGimnasio
from config import CONFIGURACION_BASE

optuna.logging.set_verbosity(optuna.logging.WARNING)
N_REP = 10
N_TRIALS = 40
K_CANDIDATOS = 3
SEED_SIM = 610000
nombres = ["hR","hPT","hM","zap","zre","zpr"]
A,C,D = {},{},{}
resultados = []

def costos_factibles():
    return {x:A[x]/C[x] for x in A if x==CONFIGURACION_BASE or D[x]/C[x]<=d_base}

def restriccion(trial):
    return (trial.user_attrs["restriccion"],)

def f(trial):
    x = tuple(trial.suggest_int(nombre,0,1) for nombre in nombres[:3])+tuple(trial.suggest_categorical(nombre,list(range(6))) for nombre in nombres[3:])
    semilla = SEED_SIM+trial.number*N_REP
    modelo.set_configuracion(x)
    modelo.simular(n=N_REP,seed=semilla)
    costo = float(modelo.get_f_hat())
    insatisfaccion = float(modelo.get_d_hat())
    g = 0.0 if x==CONFIGURACION_BASE else insatisfaccion-d_base
    trial.set_user_attr("restriccion",g)

    #acumular observaciones
    A[x] = A.get(x,0)+N_REP*costo
    C[x] = C.get(x,0)+N_REP
    D[x] = D.get(x,0)+N_REP*insatisfaccion
    factibles = costos_factibles()
    mejor = min(factibles,key=factibles.get)

    resultados.append({"evaluacion":trial.number+1,"semilla":semilla,"configuracion":str(x),"costo":costo,"insatisfaccion":insatisfaccion,"factible":g<=0,"observaciones":C[x],"costo_acumulado":A[x]/C[x],"insatisfaccion_acumulada":D[x]/C[x],"factible_acumulada":x in factibles,"jornadas":(trial.number+1)*N_REP,"mejor_configuracion":str(mejor),"mejor_costo":factibles[mejor]})
    print(f"Evaluacion {trial.number+1}: x = {x}, costo = {costo:.2f}, factible = {g<=0}, mejor costo = {factibles[mejor]:.2f}")
    return costo

def candidatos(k=K_CANDIDATOS):
    factibles = costos_factibles()
    return sorted([x for x in factibles if x!=CONFIGURACION_BASE],key=factibles.get)[:k]

if __name__ == "__main__":
    inicio = perf_counter()
    modelo = ModeloGimnasio()

    #reutilizar coeficientes de control y referencia de SA
    coeficientes = pd.read_csv("coeficientes_SA.csv",sep=";",decimal=",",index_col="control")
    for metrica in modelo.metricas:
        modelo.coeficientes[metrica] = coeficientes.loc[modelo.controles,metrica].to_numpy()
    referencia = pd.read_csv("referencia_optimizacion.csv",sep=";",decimal=",").iloc[0]
    d_base = float(referencia["insatisfaccion_base"])
    print("Insatisfaccion base:",d_base)

    #resolver el problema con TPE
    problema_TPE = optuna.create_study(study_name="Gimnasio-TPE",direction="minimize",sampler=optuna.samplers.TPESampler(seed=2133,n_startup_trials=3,constraints_func=restriccion))
    problema_TPE.enqueue_trial(dict(zip(nombres,CONFIGURACION_BASE)))
    problema_TPE.optimize(f,n_trials=N_TRIALS)

    #seleccionar mejores candidatos distintos
    mejores = candidatos()
    tabla = pd.DataFrame(resultados)
    tabla["ranking_final"] = 0
    print("\nMEJORES CONFIGURACIONES ALTERNATIVAS")
    for i,x in enumerate(mejores,1):
        print(f"{i}. {x}: Costo = {A[x]/C[x]:.2f}, Insatisfaccion = {D[x]/C[x]:.6f}, Observaciones = {C[x]}")
        tabla.loc[tabla.index[tabla["configuracion"]==str(x)][-1],"ranking_final"] = i

    tabla.to_csv("resultados_Optuna.csv",sep=";",decimal=",",index=False)
    print("Configuraciones distintas:",len(A))
    print("Evaluaciones:",len(resultados))
    print("Jornadas nuevas de busqueda:",sum(C.values()))
    print("Jornadas incluyendo piloto y referencia compartidos:",sum(C.values())+int(referencia["jornadas"]))
    print("Tiempo total (segundos):",round(perf_counter()-inicio,2))