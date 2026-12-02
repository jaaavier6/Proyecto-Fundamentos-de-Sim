import simpy
from simulacion_optimizacion import Gimnasio

x = (0,0,0,1,0,1)
for semilla in [101679]:
    print("Probando semilla:",semilla,flush=True)
    env = simpy.Environment()
    gimnasio = Gimnasio(env,seed=semilla,x=x)
    gimnasio.iniciar()
    tiempo_anterior = -1
    eventos_mismo_tiempo = 0
    while not gimnasio.fin_replica.processed:
        env.step()
        if env.now == tiempo_anterior:
            eventos_mismo_tiempo += 1
        else:
            eventos_mismo_tiempo = 0
        tiempo_anterior = env.now
        if eventos_mismo_tiempo > 10000:
            print("POSIBLE CICLO INFINITO")
            print("Semilla:",semilla)
            print("Tiempo simulacion:",env.now)
            print("Ultimos eventos:")
            for evento in gimnasio.eventos_log[-15:]:
                print(evento)
            raise SystemExit
    print("Jornada completada correctamente",flush=True)