from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from modelo import GymSimulation
from soporte import load_config, validate_config


METRICAS_ENTREGA3 = ('total_cost', 'mean_dissatisfaction', 'trainer_utilization')
METRICAS_VALIDACION = (
    'arrivals', 'rejection_rate', 'mean_occupancy', 'proportion_at_capacity',
    'mean_total_wait', 'p90_total_wait', 'mean_total_wait_block_5',
    'routine_completion_rate', 'routine_completion_rate_express',
    'mean_dissatisfaction', 'operational_utilization_treadmill',
    'operational_utilization_chest_fly', 'mean_queue_length_chest_fly',
    'mean_queue_length_seated_row', 'trainer_utilization',
    'water_stockout_duration', 'towel_stockout_duration', 'machine_failures',
    'mean_repair_wait', 'post_close_operation_minutes',
)

"""Punto de entrada. Corre N réplicas (jornadas) y guarda una fila de métricas 
    por réplica. Uso: python simular.py --replicas 50 --semilla 123 --metricas todas 
    --salida resultados/base.csv"""

def cargar_configuracion(ruta=None):
    return load_config(Path(ruta) if ruta is not None else Path(__file__).with_name('base.yaml'))


def generar_semillas(semilla, replicas):
    if not isinstance(replicas, (int, np.integer)) or isinstance(replicas, bool) or replicas <= 0:
        raise ValueError('El número de réplicas debe ser un entero positivo')
    return [int(s.generate_state(1, dtype=np.uint32)[0])
            for s in np.random.SeedSequence(int(semilla)).spawn(int(replicas))]


def simular(config=None, replicas=None, semilla=None, semillas=None, metricas='entrega3'):
    config = cargar_configuracion() if config is None else config
    validate_config(config)
    if semillas is None:
        replicas = config['simulation']['replications'] if replicas is None else replicas
        raiz = config['simulation']['seed'] if semilla is None else semilla
        semillas = generar_semillas(raiz, replicas)
    else:
        if semilla is not None:
            raise ValueError('Use semilla o semillas, una opción a la vez')
        semillas = [int(s) for s in semillas]
        if not semillas or (replicas is not None and replicas != len(semillas)):
            raise ValueError('Las semillas deben coincidir con el número de réplicas')
        if len(set(semillas)) != len(semillas):
            raise ValueError('Use semillas distintas entre réplicas')
    filas = []
    for i, seed in enumerate(semillas, start=1):
        try:
            resultado = GymSimulation(config, seed, replication=i).run()
        except Exception as exc:
            raise RuntimeError(f'Falló la réplica {i}, semilla {seed}') from exc
        filas.append({**resultado, 'replication': i, 'seed': seed})
    tabla = pd.DataFrame(filas)
    if metricas is None or (isinstance(metricas, str) and metricas == 'todas'):
        return tabla
    if isinstance(metricas, str):
        opciones = {'entrega3': METRICAS_ENTREGA3, 'validacion': METRICAS_VALIDACION}
        if metricas not in opciones:
            raise ValueError('Métricas disponibles: entrega3, validacion, todas o una lista de nombres')
        nombres = opciones[metricas]
    else:
        nombres = tuple(metricas)
    return tabla.loc[:, ['replication', 'seed', *nombres]].copy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config')
    parser.add_argument('--replicas', type=int)
    parser.add_argument('--semilla', type=int)
    parser.add_argument('--metricas', choices=['entrega3', 'validacion', 'todas'], default='entrega3')
    parser.add_argument('--salida', default='metricas.csv')
    args = parser.parse_args()
    tabla = simular(cargar_configuracion(args.config), args.replicas, args.semilla, metricas=args.metricas)
    salida = Path(args.salida)
    salida.parent.mkdir(parents=True, exist_ok=True)
    tabla.to_csv(salida, index=False, sep=';', decimal=',', encoding='utf-8-sig')
    print(f'{len(tabla)} réplicas guardadas en {salida}')


if __name__ == '__main__':
    main()
