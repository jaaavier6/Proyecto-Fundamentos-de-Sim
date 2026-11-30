from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any
import simpy
import numpy as np
from scipy import stats
from collections.abc import Iterable
from dataclasses import dataclass
import zlib
from copy import deepcopy
from pathlib import Path
import yaml

"""Estructuras de datos, muestreo de distribuciones, llegadas, flujos aleatorios 
   y validación del YAML"""

@dataclass
class Worker:
    worker_id: str
    group: str
    speed: float
    location: Any
    busy_time: float = 0.0
    busy_time_to_close: float = 0.0
    latest_end: float = 0.0
    exit_time: float | None = None
    travel_time: float = 0.0

@dataclass
class Exercise:
    machine_type: str
    category: str
    assistance: bool
    original_position: int
    status: str = 'pending'
    attempts: int = 0
    wait_accumulated: float = 0.0

@dataclass
class UserVisit:
    # Todo lo que le pasa a un usuario en su visita. deadline = llegada + estadía máxima 
    # de su perfil. Los campos wait_* guardan la espera de cada tipo
    user_id: str
    profile: str
    arrival: float
    deadline: float
    speed: float
    routine_type: str
    exercises: list[Exercise]
    cardio_planned: bool
    bottle_capacity: float
    location: Any
    admitted: bool = False
    exit_time: float | None = None
    towels: int = 0
    extra_towels_taken: int = 0
    bottle_level: float = 0.0
    completed: int = 0
    omitted: int = 0
    postponed: int = 0
    cardio_completed: bool = False
    cardio_forbidden: bool = False
    standard_retry_failed: bool = False
    wait_reception: float = 0.0
    wait_machine: float = 0.0
    wait_assistance: float = 0.0
    wait_cardio: float = 0.0
    wait_water: float = 0.0
    wait_towels: float = 0.0
    travel_time: float = 0.0
    dissatisfaction: float = 1.0

    @property
    def planned(self) -> int:
        return len(self.exercises)

    @property
    def operational_wait(self) -> float:
        return self.wait_reception + self.wait_machine + self.wait_assistance + self.wait_cardio

    @property
    def supply_wait(self) -> float:
        return self.wait_water + self.wait_towels

    @property
    def total_wait(self) -> float:
        return self.operational_wait + self.supply_wait

class MachineUnit:

    def __init__(self, env: simpy.Environment, machine_type: str, label: str, cell: int, index: int):
        self.machine_type = machine_type
        self.label = label
        self.cell = int(cell)
        self.unit_id = f'{machine_type}-{index:02d}'
        self.resource = simpy.Resource(env, capacity=1)
        self.operational = True
        self.failure_event = env.event()
        self.busy_time = 0.0
        self.busy_time_to_close = 0.0
        self.occupied_time = 0.0
        self.occupied_time_to_close = 0.0
        self.occupied_since: float | None = None
        self.usage_count = 0
        self.failure_count = 0
        self.downtime = 0.0
        self.queue_waits: list[float] = []
        self.max_queue = 0
        self.queue_entries = 0
        self.queue_area_to_close = 0.0
        self.queue_last_time = 0.0
        self.queue_last_length = 0

    def queue_change(self, time: float, new_length: int, close_time: float) -> None:
        effective_end = min(float(time), float(close_time))
        effective_start = min(float(self.queue_last_time), float(close_time))
        if effective_end > effective_start:
            self.queue_area_to_close += self.queue_last_length * (effective_end - effective_start)
        self.queue_last_time = float(time)
        self.queue_last_length = int(new_length)
        self.max_queue = max(self.max_queue, int(new_length))

    def mean_queue_until(self, close_time: float) -> float:
        if close_time <= 0:
            return 0.0
        area = self.queue_area_to_close
        effective_end = min(float(close_time), float(close_time))
        effective_start = min(float(self.queue_last_time), float(close_time))
        if effective_end > effective_start:
            area += self.queue_last_length * (effective_end - effective_start)
        return area / float(close_time)

    def mark_acquired(self, time: float) -> None:
        if self.occupied_since is None:
            self.occupied_since = float(time)

    def mark_released(self, time: float, close_time: float) -> None:
        if self.occupied_since is None:
            return
        start = float(self.occupied_since)
        end = float(time)
        self.occupied_time += max(0.0, end - start)
        self.occupied_time_to_close += max(0.0, min(end, close_time) - max(start, 0.0))
        self.occupied_since = None

class OccupancyTracker:

    def __init__(self) -> None:
        self.current = 0
        self.maximum = 0
        self.last_time = 0.0
        self.area = 0.0
        self.trace: list[tuple[float, int]] = [(0.0, 0)]

    def change(self, time: float, delta: int) -> None:
        self.area += self.current * (time - self.last_time)
        self.last_time = time
        self.current += delta
        if self.current < 0:
            raise RuntimeError('La ocupacion no puede ser negativa')
        self.maximum = max(self.maximum, self.current)
        self.trace.append((float(time), self.current))

    def mean_until(self, time: float) -> float:
        if time <= 0:
            return 0.0
        area = 0.0
        for index, (start, value) in enumerate(self.trace):
            if start >= time:
                break
            end = self.trace[index + 1][0] if index + 1 < len(self.trace) else time
            area += value * max(0.0, min(end, time) - start)
            if end >= time:
                break
        return area / time

    def proportion_at(self, time: float, value: int) -> float:
        if time <= 0:
            return 0.0
        area = 0.0
        for index, (start, current) in enumerate(self.trace):
            if start >= time:
                break
            end = self.trace[index + 1][0] if index + 1 < len(self.trace) else time
            if current == value:
                area += max(0.0, min(end, time) - start)
            if end >= time:
                break
        return area / time

def sample(spec: dict[str, Any], rng: np.random.Generator) -> float:
    name = spec['dist']
    if name == 'deterministic':
        value = spec['value']
    elif name == 'triangular':
        value = rng.triangular(spec['low'], spec['mode'], spec['high'])
    elif name == 'uniform':
        value = rng.uniform(spec['low'], spec['high'])
    elif name == 'gamma':
        value = rng.gamma(spec['shape'], spec['scale'])
    elif name == 'scaled_beta':
        z = rng.beta(spec['alpha'], spec['beta'])
        value = spec['low'] + (spec['high'] - spec['low']) * z
    elif name == 'lognormal':
        value = rng.lognormal(spec['mean_log'], spec['sigma'])
    elif name == 'weibull':
        value = spec['scale'] * rng.weibull(spec['shape'])
    elif name == 'loglogistic':
        value = stats.fisk.rvs(c=spec['shape'], scale=spec['scale'], random_state=rng)
    elif name == 'inverse_gaussian':
        value = rng.wald(spec['mean'], spec['shape'])
    elif name == 'truncated_normal':
        a = (spec['low'] - spec['mean']) / spec['sd']
        b = (spec['high'] - spec['mean']) / spec['sd']
        value = stats.truncnorm.rvs(a, b, loc=spec['mean'], scale=spec['sd'], random_state=rng)
    elif name == 'capped':
        value = min(float(spec['cap']), sample(spec['base'], rng))
    elif name == 'mixture':
        weights = np.asarray(spec['weights'], dtype=float)
        components = spec['components']
        if len(weights) != len(components) or len(weights) == 0 or np.any(weights < 0) or (weights.sum() <= 0):
            raise ValueError('Mezcla inválida: pesos y componentes deben ser compatibles')
        index = int(rng.choice(len(components), p=weights / weights.sum()))
        value = sample(components[index], rng)
    else:
        raise ValueError(f'Distribucion no soportada: {name}')
    return max(0.0, float(value))

def cdf(x: float | np.ndarray, spec: dict[str, Any]) -> float | np.ndarray:
    name = spec['dist']
    if name == 'deterministic':
        return np.asarray(x) >= spec['value']
    if name == 'triangular':
        c = (spec['mode'] - spec['low']) / (spec['high'] - spec['low'])
        return stats.triang.cdf(x, c=c, loc=spec['low'], scale=spec['high'] - spec['low'])
    if name == 'uniform':
        return stats.uniform.cdf(x, loc=spec['low'], scale=spec['high'] - spec['low'])
    if name == 'gamma':
        return stats.gamma.cdf(x, a=spec['shape'], scale=spec['scale'])
    if name == 'scaled_beta':
        return stats.beta.cdf(x, a=spec['alpha'], b=spec['beta'], loc=spec['low'], scale=spec['high'] - spec['low'])
    if name == 'lognormal':
        return stats.lognorm.cdf(x, s=spec['sigma'], scale=np.exp(spec['mean_log']))
    if name == 'weibull':
        return stats.weibull_min.cdf(x, c=spec['shape'], scale=spec['scale'])
    if name == 'loglogistic':
        return stats.fisk.cdf(x, c=spec['shape'], scale=spec['scale'])
    if name == 'inverse_gaussian':
        return stats.invgauss.cdf(x, mu=spec['mean'] / spec['shape'], scale=spec['shape'])
    if name == 'truncated_normal':
        a = (spec['low'] - spec['mean']) / spec['sd']
        b = (spec['high'] - spec['mean']) / spec['sd']
        return stats.truncnorm.cdf(x, a, b, loc=spec['mean'], scale=spec['sd'])
    if name == 'capped':
        values = np.asarray(x)
        result = np.asarray(cdf(values, spec['base']), dtype=float)
        return np.where(values >= float(spec['cap']), 1.0, result)
    if name == 'mixture':
        weights = np.asarray(spec['weights'], dtype=float)
        weights = weights / weights.sum()
        return sum((float(weight) * np.asarray(cdf(x, component)) for weight, component in zip(weights, spec['components'])))
    raise ValueError(f'Distribucion no soportada: {name}')

def integrated_intensity(t: float, intervals: list[dict], profile: str) -> float:
    total = 0.0
    for block in intervals:
        start, end = (float(block['start']), float(block['end']))
        if t <= start:
            break
        overlap = min(float(t), end) - start
        if overlap > 0:
            total += float(block[profile]) * overlap / 60.0
        if t <= end:
            break
    return total

def rate_at(t: float, intervals: list[dict], profile: str) -> float:
    for block in intervals:
        if float(block['start']) <= t < float(block['end']):
            return float(block[profile]) / 60.0
    return 0.0

def inverse_integrated_intensity(value: float, intervals: list[dict], profile: str) -> float | None:
    cumulative = 0.0
    for block in intervals:
        start, end = (float(block['start']), float(block['end']))
        rate_per_minute = float(block[profile]) / 60.0
        mass = rate_per_minute * (end - start)
        if rate_per_minute > 0 and value <= cumulative + mass:
            return start + (value - cumulative) / rate_per_minute
        cumulative += mass
    return None

def generate_piecewise_nhpp(intervals: list[dict], profile: str, rng: np.random.Generator) -> list[float]:
    if not intervals:
        return []
    arrivals: list[float] = []
    j = 0
    t = float(intervals[0]['start'])
    while j < len(intervals) and float(intervals[j][profile]) <= 0:
        t = float(intervals[j]['end'])
        j += 1
    if j >= len(intervals):
        return arrivals
    lam = float(intervals[j][profile]) / 60.0
    residual = float(rng.exponential(1.0 / lam))
    while j < len(intervals):
        end = float(intervals[j]['end'])
        lam = float(intervals[j][profile]) / 60.0
        if lam <= 0:
            t = end
            j += 1
            while j < len(intervals) and float(intervals[j][profile]) <= 0:
                t = float(intervals[j]['end'])
                j += 1
            if j >= len(intervals):
                break
            lam = float(intervals[j][profile]) / 60.0
            residual = float(rng.exponential(1.0 / lam))
            continue
        remaining = end - t
        if residual > remaining + 1e-12:
            leftover = residual - remaining
            t = end
            j += 1
            if j >= len(intervals):
                break
            next_lam = float(intervals[j][profile]) / 60.0
            if next_lam <= 0:
                while j < len(intervals) and float(intervals[j][profile]) <= 0:
                    t = float(intervals[j]['end'])
                    j += 1
                if j >= len(intervals):
                    break
                next_lam = float(intervals[j][profile]) / 60.0
                residual = float(rng.exponential(1.0 / next_lam))
            else:
                residual = lam / next_lam * leftover
            continue
        t += residual
        target = rate_at(t, intervals, profile)
        upper = lam
        if upper > 0 and rng.random() <= min(1.0, target / upper):
            arrivals.append(float(t))
        residual = float(rng.exponential(1.0 / lam))
    return arrivals

def merge_profile_arrivals(intervals: list[dict], profiles: Iterable[str], rng: np.random.Generator) -> list[tuple[float, str]]:
    arrivals = [(instant, profile) for profile in profiles for instant in generate_piecewise_nhpp(intervals, profile, rng)]
    arrivals.sort(key=lambda pair: (pair[0], pair[1]))
    return arrivals
STREAM_NAMES = ('general', 'arrivals', 'staff_receptionists', 'staff_trainers', 'staff_technicians', 'user_profile', 'walking', 'routine', 'assistance', 'registration', 'strength', 'cardio', 'failures', 'repairs', 'water_consumption', 'replenishment_water', 'replenishment_towels')

def _stream_key(name: str) -> int:
    return int(zlib.crc32(name.encode('utf-8')) & 4294967295)

@dataclass
class RNGStreams:
    seed: int

    def __post_init__(self) -> None:
        self._streams: dict[str, np.random.Generator] = {name: np.random.default_rng(np.random.SeedSequence([int(self.seed), _stream_key(name)])) for name in STREAM_NAMES}

    def __getitem__(self, name: str) -> np.random.Generator:
        if name not in self._streams:
            self._streams[name] = np.random.default_rng(np.random.SeedSequence([int(self.seed), _stream_key(name)]))
        return self._streams[name]

    def generator(self, name: str) -> np.random.Generator:
        return self[name]

def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open('r', encoding='utf-8') as stream:
        data = yaml.safe_load(stream)
    if not isinstance(data, dict):
        raise ValueError(f'La raiz de {path} debe ser un diccionario YAML')
    return data

def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result

def load_config(base_path: str | Path, override_path: str | Path | None=None) -> dict[str, Any]:
    config = load_yaml(base_path)
    if override_path:
        config = deep_merge(config, load_yaml(override_path))
    validate_config(config)
    return config

def _same(a: Any, b: Any) -> bool:
    return a == b

def _mean_of(spec: dict[str, Any]) -> float:
    d = spec['dist']
    if d == 'deterministic':
        return float(spec['value'])
    if d == 'triangular':
        return (float(spec['low']) + float(spec['mode']) + float(spec['high'])) / 3.0
    if d == 'uniform':
        return (float(spec['low']) + float(spec['high'])) / 2.0
    if d == 'gamma':
        return float(spec['shape']) * float(spec['scale'])
    if d == 'scaled_beta':
        a, b = (float(spec['alpha']), float(spec['beta']))
        return float(spec['low']) + (float(spec['high']) - float(spec['low'])) * a / (a + b)
    if d == 'lognormal':
        import math
        return math.exp(float(spec['mean_log']) + 0.5 * float(spec['sigma']) ** 2)
    if d == 'weibull':
        import math
        return float(spec['scale']) * math.gamma(1.0 + 1.0 / float(spec['shape']))
    if d == 'inverse_gaussian':
        return float(spec['mean'])
    if d == 'truncated_normal':
        return float(spec['mean'])
    if d == 'loglogistic':
        import math
        c = float(spec['shape'])
        return float(spec['scale']) * (math.pi / c) / math.sin(math.pi / c) if c > 1 else float('inf')
    if d == 'mixture':
        weights = [float(value) for value in spec['weights']]
        if len(weights) != len(spec['components']) or not weights or any((value < 0 for value in weights)) or (sum(weights) <= 0):
            raise ValueError('Mezcla inválida')
        total = sum(weights)
        return sum((weight * _mean_of(component) for weight, component in zip(weights, spec['components']))) / total
    if d == 'capped':
        from scipy.integrate import quad
        cap = float(spec['cap'])
        return float(quad(lambda value: 1.0 - float(cdf(value, spec['base'])), 0.0, cap, limit=200)[0])
    raise ValueError(f'Distribucion no soportada en validacion: {d}')

def validate_config(config: dict[str, Any]) -> None:
    rows = int(config['layout']['rows'])
    cols = int(config['layout']['columns'])
    if rows <= 0 or cols <= 0:
        raise ValueError('La grilla debe tener filas y columnas positivas')
    max_cell = rows * cols
    cells: list[int] = list(config['layout']['locations'].values())
    for machine in config['machines'].values():
        cells.extend(machine['cells'])
    if any((int(cell) < 1 or int(cell) > max_cell for cell in cells)):
        raise ValueError(f'Todas las celdas deben estar entre 1 y {max_cell}')
    if len(cells) != len(set(cells)):
        raise ValueError('Cada punto operacional o maquina debe ocupar una celda distinta')
    if int(config['capacity']['people']) <= 0:
        raise ValueError('La capacidad debe ser positiva')
    for group in ('receptionists', 'trainers', 'technicians'):
        if int(config['staff'][group]['count']) <= 0:
            raise ValueError(f'La dotacion {group} debe ser positiva')
    intervals = config['arrival_rates_per_hour']['intervals']
    last_end = 0.0
    profiles = set(config['profiles'])
    for block in intervals:
        start, end = (float(block['start']), float(block['end']))
        if abs(start - last_end) > 1e-09 or end <= start:
            raise ValueError('Los intervalos de llegada deben ser contiguos y crecientes')
        if any((float(block[p]) < 0 for p in profiles)):
            raise ValueError('Las tasas de llegada no pueden ser negativas')
        if abs(float(block['standard']) - float(block['flexible'])) > 1e-12:
            raise ValueError('Debe cumplirse lambda_standard = lambda_flexible en todos los bloques')
        if abs(float(block['intense']) - 2.0 * float(block['express'])) > 1e-12:
            raise ValueError('Debe cumplirse lambda_intense = 2 lambda_express en todos los bloques')
        last_end = end
    horizon = float(config['schedule'].get('arrival_horizon_minute', config['schedule']['closing_minute']))
    if abs(last_end - horizon) > 1e-09:
        raise ValueError('Los intervalos deben cubrir exactamente el horizonte de llegadas')
    if float(config['schedule']['last_admission_minute']) > horizon:
        raise ValueError('El cierre de admision no puede ser posterior al horizonte de llegadas')
    for profile, probabilities in config['routines']['probabilities'].items():
        if abs(sum((float(x) for x in probabilities.values())) - 1.0) > 1e-08:
            raise ValueError(f'Las probabilidades de rutina de {profile} no suman uno')
    rp = config['routines']['probabilities']
    if not _same(rp['standard'], rp['express']):
        raise ValueError('Standard y express deben compartir probabilidades de tipo de rutina')
    if _same(rp['flexible'], rp['standard']) or _same(rp['intense'], rp['standard']):
        raise ValueError('Flexible e intense deben diferir de standard/express en tipo de rutina')
    cp = config['routines']['cable_probability']
    if not _same(cp['standard'], cp['express']):
        raise ValueError('Standard y express deben compartir probabilidades de polea')
    if not _same(cp['flexible'], cp['intense']):
        raise ValueError('Flexible e intense deben compartir probabilidades de polea')
    failure_probability = config['failure_probability']
    reference_failures = failure_probability['standard']
    if any((not _same(reference_failures, failure_probability[profile]) for profile in profiles)):
        raise ValueError('Las probabilidades de falla deben depender solo del tipo de máquina')
    if not _same(config['profiles']['standard']['walking_speed'], config['profiles']['flexible']['walking_speed']):
        raise ValueError('Standard y flexible deben tener la misma distribucion de velocidad')
    if not _same(config['profiles']['standard']['registration_time'], config['profiles']['flexible']['registration_time']):
        raise ValueError('Standard y flexible deben tener la misma distribucion de registro')
    mreg = {p: _mean_of(config['profiles'][p]['registration_time']) for p in profiles}
    if not mreg['express'] < mreg['standard'] < mreg['intense']:
        raise ValueError('Registro debe cumplir Express < Standard=Flexible < Intense en media distribucional')
    st = config['strength_times']
    if not _same(st['standard'], st['flexible']):
        raise ValueError('Standard y flexible deben compartir todas las distribuciones de fuerza')
    factor = float(config.get('strength_time_intense_scale', 1.0))
    for key, spec in st['standard'].items():
        intense = st['intense'][key]
        if spec['dist'] != intense['dist']:
            raise ValueError('Intense debe conservar la familia de distribucion de Standard/Flexible')
        if spec['dist'] == 'gamma':
            if float(spec['shape']) != float(intense['shape']) or abs(float(intense['scale']) - factor * float(spec['scale'])) > 1e-12:
                raise ValueError('Escalamiento de fuerza Intense inconsistente')
    groups = [['chest_press', 'shoulder_press', 'chest_fly'], ['lat_pulldown', 'seated_row', 'biceps_curl'], ['leg_press', 'leg_curl', 'leg_extension']]
    for group in groups:
        first = config['machines'][group[0]]['repair_time']
        if any((not _same(first, config['machines'][m]['repair_time']) for m in group[1:])):
            raise ValueError(f'Las reparaciones del grupo {group} deben compartir distribucion')
    water = config['supplies']['water_consumption_liters']
    for p in ('standard', 'express', 'flexible'):
        if not _same(water[p], water['standard']):
            raise ValueError('Standard, Express y Flexible deben compartir consumo de agua')
    for p in profiles:
        if not _same(water[p]['push'], water[p]['pull']):
            raise ValueError('Empuje y jalon deben compartir consumo de agua')
    if not (_mean_of(water['intense']['push']) > _mean_of(water['standard']['push']) and _mean_of(water['intense']['legs']) > _mean_of(water['standard']['legs'])):
        raise ValueError('Intense debe consumir mas agua que los otros perfiles')
    for kind in ('water', 'towels'):
        supply = config['supplies'][kind]
        if not 0 <= float(supply['initial']) <= float(supply['capacity']):
            raise ValueError(f'Stock inicial invalido para {kind}')
