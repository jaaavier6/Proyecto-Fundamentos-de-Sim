"""Modelo de eventos discretos del Markov Fitness Club en SimPy.

Una GymSimulation = una jornada

Busquen "=====" para saltar entre las 11 secciones del archivo.
"""
from __future__ import annotations
from soporte import sample, Exercise, MachineUnit, OccupancyTracker, UserVisit, Worker, merge_profile_arrivals, RNGStreams
import math
from collections import Counter, defaultdict
from copy import deepcopy
from typing import Any, Generator
import numpy as np
import simpy
# Máquinas de cada grupo muscular, en el orden por defecto de la rutina.
PUSH = ['chest_press', 'shoulder_press', 'chest_fly']
PULL = ['lat_pulldown', 'seated_row', 'biceps_curl']
LEGS = ['leg_press', 'leg_extension', 'leg_curl']

# Una instancia = una jornada simulada.
# Uso: GymSimulation(config, semilla, replication=i).run() -> dict {métrica: valor}
class GymSimulation:
    # ===== 1. ESTADO INICIAL: recursos, trabajadores, máquinas, stock =====
    def __init__(self, config: dict[str, Any], seed: int, replication: int=1) -> None:
        self.config = deepcopy(config)
        self.seed = int(seed)
        self.replication = int(replication)

        # Un generador independiente por fuente de aleatoriedad (ver soporte.STREAM_NAMES).
        self.rng_streams = RNGStreams(self.seed)
        self.rng = self.rng_streams['general']

        # Reloj de la simulación (minutos desde las 07:00).
        self.env = simpy.Environment()
        # Cierre (900 = 22:00), último ingreso (840 = 21:00) y fin del horizonte de llegadas.
        self.close_time = float(config['schedule']['closing_minute'])
        self.last_admission = float(config['schedule']['last_admission_minute'])
        self.arrival_horizon = float(config['schedule'].get('arrival_horizon_minute', self.last_admission))

        #   close_event: llegó la hora de cierre
        #   machine_state_changed: una máquina falló o volvió a operar
        #   staff_state_changed: cambio relevante para la salida del personal
        self.close_event = self.env.event()
        self.machine_state_changed = self.env.event()
        self.staff_state_changed = self.env.event()

        # Capacidad y registro de la ocupación a lo largo del día.
        self.capacity = int(config['capacity']['people'])
        self.occupancy = OccupancyTracker()
        self.occupancy_at_close = 0
        self.last_exit = 0.0
        self.arrival_counter = 0

        # Usuarios admitidos y rechazados, y contadores para las métricas.
        self.users: list[UserVisit] = []
        self.rejected: list[UserVisit] = []
        self.rejection_reasons: Counter[str] = Counter()
        self.arrivals_by_profile: Counter[str] = Counter()
        self.arrivals_by_block: Counter[tuple[str, int]] = Counter()

        # Reposiciones, quiebres de stock y cantidades entregadas de agua y toallas.
        self.replenishments: Counter[str] = Counter()
        self.stockouts: Counter[str] = Counter()
        self.stockout_active = {'water': False, 'towels': False}
        self.stockout_started_at: dict[str, float | None] = {'water': None, 'towels': None}
        self.stockout_duration_to_close = {'water': 0.0, 'towels': 0.0}
        self.total_water_delivered = 0.0
        self.total_towels_delivered = 0

        # Registro de reparaciones y estructuras para manejar fallas:
        #   request_context: pedido de máquina -> usuario que lo hizo
        #   forced_transfers: usuarios que deben cambiarse de unidad tras una falla (mantienen su orden)
        #   failure_no_alternative: usuarios cuya máquina falló sin otra unidad disponible
        self.repair_records: list[dict[str, Any]] = []
        self.request_context: dict[Any, UserVisit] = {}
        self.forced_transfers: dict[tuple[str, str], dict[str, Any]] = {}
        self.failure_no_alternative: set[tuple[str, str]] = set()

        # Pedidos de entrenador y reparaciones pendientes (se usan en el cierre del personal).
        self.pending_trainer_requests: set[Any] = set()
        self.maintenance_pending = 0
        self.trainer_request_count = 0
        self.trainer_waits: list[float] = []

        # Qué grupos de trabajadores ya se retiraron al final del día.
        self.staff_departed = {'trainers': False, 'technicians': False, 'receptionists': False}

        # Máquinas: self.machines['leg_press'] = [unidad 1, unidad 2], una MachineUnit por celda del YAML.
        # (lista 'cells' de cada máquina); aquí se crean automáticamente.
        self.machines: dict[str, list[MachineUnit]] = {}
        for machine_type, spec in config['machines'].items():
            self.machines[machine_type] = [MachineUnit(self.env, machine_type, spec['label'], cell, index + 1) for index, cell in enumerate(spec['cells'])]

        # Turno de recepción con prioridad (número menor = más prioridad)
        self.reception_resource = simpy.PriorityResource(self.env, capacity=int(config['staff']['receptionists']['count']))
        self.reception_workers = simpy.Store(self.env)
        self.trainer_workers = simpy.Store(self.env)
        self.technician_workers = simpy.Store(self.env)
        self.workers: dict[str, list[Worker]] = {}
        
        # Un trabajador adicional de jornada completa solo requiere subir ese count.
        self._create_workers('receptionists', 'R', self.reception_workers)
        self._create_workers('trainers', 'PT', self.trainer_workers)
        self._create_workers('technicians', 'M', self.technician_workers)

        # Stock de agua (L) y toallas
        supplies = config['supplies']
        self.stock = {'water': simpy.Container(self.env, capacity=float(supplies['water']['capacity']), init=float(supplies['water']['initial'])), 'towels': simpy.Container(self.env, capacity=float(supplies['towels']['capacity']), init=float(supplies['towels']['initial']))}
        
        # supply_points: el punto físico (una persona a la vez; lo comparten usuarios y quien repone).
        # supply_user_fifo: fila FIFO de usuarios esperando el punto.
        self.supply_points = {'water': simpy.Resource(self.env, capacity=1), 'towels': simpy.Resource(self.env, capacity=1)}
        self.supply_user_fifo = {'water': simpy.Resource(self.env, capacity=1), 'towels': simpy.Resource(self.env, capacity=1)}
        
        # Control de reposición por insumo: señal de stock repuesto, si hay una reposición activa,
        # su prioridad, su motivo y una señal para despertarla si llega un pedido urgente.
        self.stock_changed = {'water': self.env.event(), 'towels': self.env.event()}
        self.replenishment_active = {'water': False, 'towels': False}
        self.replenishment_priority: dict[str, int | None] = {'water': None, 'towels': None}
        self.replenishment_reason: dict[str, str | None] = {'water': None, 'towels': None}
        self.replenishment_wake = {'water': self.env.event(), 'towels': self.env.event()}

    # Crea count trabajadores con velocidad aleatoria (stream staff_<grupo>) en su celda base
    # y los deja libres en su Store.
    def _create_workers(self, key: str, prefix: str, store: simpy.Store) -> None:
        spec = self.config['staff'][key]
        group: list[Worker] = []
        for index in range(int(spec['count'])):
            worker = Worker(worker_id=f'{prefix}-{index + 1:02d}', group=key, speed=sample(spec['speed'], self.rng_streams[f'staff_{key}']), location=int(spec['base_cell']))
            group.append(worker)
            store.put(worker)
        self.workers[key] = group

    # ===== 2. EJECUCIÓN DE LA JORNADA =====
    # Lanza los procesos del sistema y corre hasta que no quedan eventos
    # (es decir, hasta que sale el último trabajador, aunque sea después del cierre).
    def run(self) -> dict[str, float]:
        self.env.process(self._closing_process())
        self.env.process(self._periodic_supply_check('water'))
        self.env.process(self._periodic_supply_check('towels'))
        self.env.process(self._arrival_process())
        self.env.process(self._staff_shutdown_process())
        self.env.run()
        metrics = self._build_metrics()
        return metrics

    # A los 900 min dispara el cierre y cancela los pedidos de entrenador que seguían esperando.
    def _closing_process(self) -> Generator:
        yield self.env.timeout(self.close_time)
        self.occupancy_at_close = self.occupancy.current
        if not self.close_event.triggered:
            self.close_event.succeed()
        for request in list(self.pending_trainer_requests):
            if not request.triggered:
                request.cancel()
        self._signal_staff_change()

    # ===== 3. LLEGADAS Y CREACIÓN DE USUARIOS =====
    # Genera TODAS las llegadas del día al inicio 
    def _arrival_process(self) -> Generator:
        intervals = self.config['arrival_rates_per_hour']['intervals']
        arrivals = merge_profile_arrivals(intervals, self.config['profiles'].keys(), self.rng_streams['arrivals'])
        previous = 0.0
        for instant, profile in arrivals:
            # Las llegadas después del horizonte se ignoran.
            if instant > self.arrival_horizon + 1e-09:
                continue
            yield self.env.timeout(max(0.0, instant - previous))
            previous = instant
            self.arrival_counter += 1
            user = self._create_user(self.arrival_counter, profile, instant)
            self.env.process(self._user_process(user))

    # Atributos sorteados al llegar: rutina, velocidad y si hará cardio.
    def _create_user(self, sequence: int, profile: str, arrival: float) -> UserVisit:
        profile_cfg = self.config['profiles'][profile]
        routine_type, exercises = self._generate_routine(profile)
        return UserVisit(user_id=f'U-{sequence:04d}', profile=profile, arrival=arrival, deadline=arrival + float(profile_cfg['max_stay']), speed=sample(profile_cfg['walking_speed'], self.rng_streams['walking']), routine_type=routine_type, exercises=exercises, cardio_planned=self.rng_streams['user_profile'].random() < float(profile_cfg['cardio_probability']), bottle_capacity=float(profile_cfg['bottle_liters']), bottle_level=float(profile_cfg['bottle_liters']), location=int(self.config['layout']['locations']['entrance']))

    # Construye la rutina: 1) tipo, 2) orden de máquinas, 3) polea opcional, 4) asistencia por ejercicio.
    def _generate_routine(self, profile: str) -> tuple[str, list[Exercise]]:
        routine_prob = self.config['routines']['probabilities'][profile]
        # 1) Tipo de rutina: push, pull, legs, upper o full_body (probabilidades según perfil).
        routine_type = str(self.rng_streams['routine'].choice(list(routine_prob), p=list(routine_prob.values())))
        # 2) Orden de máquinas. Push/pull/legs usan las 3 máquinas del grupo; el orden depende del perfil.
        if routine_type == 'push':
            ordered = PUSH.copy()
            if profile == 'express':
                ordered = ['chest_press', 'chest_fly', 'shoulder_press']
        elif routine_type == 'pull':
            ordered = PULL.copy()
            if profile == 'express':
                ordered = ['lat_pulldown', 'biceps_curl', 'seated_row']
            elif profile == 'intense':
                ordered = ['seated_row', 'lat_pulldown', 'biceps_curl']
        elif routine_type == 'legs':
            ordered = LEGS.copy()
            if profile == 'intense':
                ordered = ['leg_press', 'leg_curl', 'leg_extension']
        # Upper: 2 de empuje + 2 de jalón. Se sortea la principal de cada grupo; la secundaria queda determinada.
        elif routine_type == 'upper':
            comp = self.config['routine_composition']['upper']
            push_p = comp['push_main']
            pull_p = comp['pull_main']
            push_items = list(push_p)
            pull_items = list(pull_p)
            push_main = push_items[0] if self.rng_streams['routine'].random() < float(push_p[push_items[0]]) else push_items[1]
            pull_main = pull_items[0] if self.rng_streams['routine'].random() < float(pull_p[pull_items[0]]) else pull_items[1]
            push_second = 'shoulder_press' if push_main == 'chest_press' else 'chest_fly'
            pull_second = 'seated_row' if pull_main == 'lat_pulldown' else 'biceps_curl'
            if profile == 'express':
                ordered = [push_main, pull_main, pull_second, push_second]
            elif profile == 'intense':
                ordered = [push_main, push_second, pull_main, pull_second]
            else:
                ordered = [push_main, pull_main, push_second, pull_second]
        else:
            # Full body: piernas + empuje + jalón + 1 complemento de una categoría sorteada (sin repetir máquina).
            comp = self.config['routine_composition']['full_body']
            leg_p = comp['legs']
            push_p = comp['push']
            pull_p = comp['pull']
            group_p = comp['complement_category']
            leg = str(self.rng_streams['routine'].choice(list(leg_p), p=list(leg_p.values())))
            push = str(self.rng_streams['routine'].choice(list(push_p), p=list(push_p.values())))
            pull = str(self.rng_streams['routine'].choice(list(pull_p), p=list(pull_p.values())))
            group = str(self.rng_streams['routine'].choice(list(group_p), p=list(group_p.values())))
            candidates = {'legs': LEGS, 'push': PUSH, 'pull': PULL}[group]
            used = {leg, push, pull}
            complement = str(self.rng_streams['routine'].choice([x for x in candidates if x not in used]))
            ordered = [push, pull, leg, complement] if profile == 'express' else [leg, push, pull, complement]
        # 3) Polea multifuncional opcional al final de la rutina.
        cable_p = float(self.config['routines']['cable_probability'][profile][routine_type])
        cable_included = self.rng_streams['routine'].random() < cable_p
        if cable_included:
            ordered.append('cable')
        # 4) Para cada ejercicio se sortea si requerirá asistencia de un entrenador.
        result: list[Exercise] = []
        for position, machine_type in enumerate(ordered):
            category = self.config['machines'][machine_type]['category']
            assist_p = float(self.config['assistance_probability'][profile][machine_type])
            result.append(Exercise(machine_type=machine_type, category=category, assistance=self.rng_streams['assistance'].random() < assist_p, original_position=position))
        return (routine_type, result)

    # ===== 4. RECORRIDO DEL USUARIO =====
    # Flujo: admisión
    def _user_process(self, user: UserVisit) -> Generator:
        # Contadores de llegadas por perfil y por bloque de 3 horas.
        self.arrivals_by_profile[user.profile] += 1
        block = int(min(user.arrival, self.arrival_horizon - 1e-09) // 180)
        self.arrivals_by_block[user.profile, block] += 1
        # Rechazo por horario (desde las 21:00).
        if self.env.now >= self.last_admission:
            self.rejected.append(user)
            self.rejection_reasons['admission_closed'] += 1
            return
        # Rechazo por aforo.
        if self.occupancy.current >= self.capacity:
            self.rejected.append(user)
            self.rejection_reasons['capacity'] += 1
            return
        # Admitido: entra al gimnasio (ocupación +1).
        user.admitted = True
        self.users.append(user)
        self.occupancy.change(self.env.now, 1)
        self._signal_staff_change()
        # Camina entrada (1) -> pasillo (6) -> recepción (7).
        # Patrón que se repite: cada paso devuelve False si se le acabó el tiempo; en ese caso sale.
        for location in (self.config['layout']['locations']['passage'], self.config['layout']['locations']['reception']):
            if not (yield from self._travel_user(user, int(location), guarded=True)):
                yield from self._exit_user(user)
                return
        # Registro en recepción.
        if not (yield from self._register_user(user)):
            yield from self._exit_user(user)
            return
        # Camina recepción (7) -> pasillo (6) -> inicio del entrenamiento (13).
        for location in (self.config['layout']['locations']['passage'], self.config['layout']['locations']['workout_start']):
            if not (yield from self._travel_user(user, int(location), guarded=True)):
                yield from self._exit_user(user)
                return
        # Ejercicios de fuerza según las reglas de su perfil.
        yield from self._strength_block(user)
        # Cardio solo si lo planificó, no le quedan pendientes y no lo perdió (Standard que falla el reintento).
        if self._can_start(user) and user.cardio_planned and (not user.cardio_forbidden) and all((ex.status != 'pending' for ex in user.exercises)):
            yield from self._cardio(user)
        yield from self._exit_user(user)

    # Espera turno en recepción, toma un recepcionista, se registra y recibe sus toallas iniciales.
    def _register_user(self, user: UserVisit) -> Generator[Any, Any, bool]:
        request = self.reception_resource.request(priority=1)
        start_wait = self.env.now
        guard = self._remaining_guard(user)
        if guard <= 0:
            request.cancel()
            return False
        result = (yield (request | self.env.timeout(guard)))
        if request not in result:
            request.cancel()
            user.wait_reception += self.env.now - start_wait
            return False
        user.wait_reception += self.env.now - start_wait
        if not self._can_start(user):
            self.reception_resource.release(request)
            return False
        worker: Worker = (yield self.reception_workers.get())
        start_busy = self.env.now
        # Tiempo de registro según perfil.
        duration = sample(self.config['profiles'][user.profile]['registration_time'], self.rng_streams['registration'])
        yield self.env.timeout(duration)
        user.towels = int(self.config['supplies']['initial_towels_per_user'])
        self.total_towels_delivered += user.towels
        self._add_worker_busy(worker, start_busy, self.env.now)
        worker.latest_end = max(worker.latest_end, self.env.now)
        worker.location = int(self.config['layout']['locations']['reception'])
        yield self.reception_workers.put(worker)
        self.reception_resource.release(request)
        self._signal_staff_change()
        return self._can_start(user)

    # ===== 5. BLOQUE DE FUERZA (reglas por perfil) =====
    def _strength_block(self, user: UserVisit) -> Generator:
        if user.profile == 'flexible':
            yield from self._flexible_strength(user)
            return
        if user.profile == 'standard':
            for exercise in [x for x in user.exercises if x.status == 'pending']:
                outcome = (yield from self._attempt_exercise(user, exercise))
                if outcome == 'completed':
                    continue
                if outcome == 'stop':
                    return
                exercise.attempts += 1
                user.postponed += 1
            for exercise in [x for x in user.exercises if x.status == 'pending']:
                outcome = (yield from self._attempt_exercise(user, exercise))
                if outcome == 'completed':
                    continue
                if outcome == 'stop':
                    return
                exercise.status = 'omitted'
                user.omitted += 1
                user.standard_retry_failed = True
                user.cardio_forbidden = True
                self._omit_pending(user, reason='standard_retry_failed')
                return
            return
        # Express e Intense: un intento por ejercicio, en orden; lo que no logra se omite.
        for exercise in user.exercises:
            if exercise.status != 'pending':
                continue
            outcome = (yield from self._attempt_exercise(user, exercise))
            if outcome == 'completed':
                continue
            if outcome == 'stop':
                return
            exercise.status = 'omitted'
            user.omitted += 1

    # Flexible: en cada momento elige qué ejercicio pendiente hacer según la disponibilidad.
    def _flexible_strength(self, user: UserVisit) -> Generator:
        while self._can_start(user):
            pending = [exercise for exercise in user.exercises if exercise.status == 'pending']
            if not pending:
                return
            exercise = self._choose_flexible_exercise(user, pending)
            if exercise is None:
                tolerance = float(self.config['profiles']['flexible']['wait_tolerance'])
                if all((item.wait_accumulated >= tolerance - 1e-09 for item in pending)):
                    break
                changed = self.machine_state_changed
                wait = self._remaining_guard(user)
                if wait <= 0:
                    break
                start = self.env.now
                result = (yield (changed | self.env.timeout(wait)))
                elapsed = self.env.now - start
                user.wait_machine += elapsed
                continue
            outcome = (yield from self._attempt_exercise(user, exercise))
            if outcome == 'completed':
                continue
            if outcome == 'stop':
                break
            exercise.attempts += 1
        return

    def _choose_flexible_exercise(self, user: UserVisit, pending: list[Exercise]) -> Exercise | None:
        free_candidates: list[tuple[float, int, int, Exercise]] = []
        queue_candidates: list[tuple[int, float, int, int, Exercise]] = []
        for idx, exercise in enumerate(pending):
            units = [u for u in self.machines[exercise.machine_type] if u.operational]
            for unit in units:
                if unit.resource.count == 0 and (not unit.resource.queue):
                    free_candidates.append((self.distance(user.location, unit.cell), unit.cell, idx, exercise))
                elif exercise.wait_accumulated < float(self.config['profiles']['flexible']['wait_tolerance']) - 1e-09:
                    queue_candidates.append((len(unit.resource.queue), self.distance(user.location, unit.cell), unit.cell, idx, exercise))
        if free_candidates:
            return min(free_candidates, key=lambda x: x[:3])[-1]
        if queue_candidates:
            return min(queue_candidates, key=lambda x: x[:4])[-1]
        return None

    # ===== 6. EJERCICIOS, CARDIO Y USO DE MÁQUINAS =====
    def _attempt_exercise(self, user: UserVisit, exercise: Exercise) -> Generator[Any, Any, str]:
        if not self._can_start(user):
            return 'stop'
        # Sin toallas suficientes debe ir a buscar antes de empezar.
        if user.towels < int(self.config['supplies'].get('minimum_towels_to_start', 1)):
            obtained = (yield from self._obtain_towels(user))
            if not obtained:
                return 'stop'
        # Conseguir la máquina
        tolerance = self.config['profiles'][user.profile]['wait_tolerance']
        unit, request, outcome = (yield from self._acquire_machine(user, exercise.machine_type, None if tolerance is None else float(tolerance), queue_field='wait_machine', is_cardio=False, exercise=exercise if user.profile == 'flexible' else None))
        if outcome != 'acquired':
            return outcome
        assert unit is not None and request is not None
        trainer: Worker | None = None
        trainer_busy_start = 0.0
        # Requiere asistencia: pide un entrenador libre y espera a que llegue caminando a la máquina.
        # Mientras tanto el usuario ya retiene la máquina (no está en su cola).
        if exercise.assistance:
            self.trainer_request_count += 1
            trainer_request = self.trainer_workers.get()
            self.pending_trainer_requests.add(trainer_request)
            self._signal_staff_change()
            wait_start = self.env.now
            guard = self._remaining_guard(user)
            if guard <= 0:
                if trainer_request in self.trainer_workers.get_queue:
                    trainer_request.cancel()
                self.pending_trainer_requests.discard(trainer_request)
                self._release_machine(unit, request)
                return 'stop'
            result = (yield (trainer_request | self.env.timeout(guard)))
            if trainer_request not in result:
                if trainer_request in self.trainer_workers.get_queue:
                    trainer_request.cancel()
                self.pending_trainer_requests.discard(trainer_request)
                user.wait_assistance += self.env.now - wait_start
                self._release_machine(unit, request)
                self._signal_staff_change()
                return 'stop'
            trainer = result[trainer_request]
            self.pending_trainer_requests.discard(trainer_request)
            remaining = self._remaining_guard(user)
            travel_speed = self._worker_speed(trainer)
            travel = self.travel_time(trainer.location, unit.cell, travel_speed)
            # El entrenador no alcanza a llegar antes del deadline: camina lo que alcanza y se libera todo.
            if remaining <= 0 or travel > remaining:
                elapsed = max(0.0, remaining)
                if elapsed > 0:
                    origin = trainer.location
                    yield self.env.timeout(elapsed)
                    self._add_worker_busy(trainer, self.env.now - elapsed, self.env.now)
                    trainer.travel_time += elapsed
                    trainer.location = self._interpolate_location(origin, unit.cell, elapsed / travel)
                user.wait_assistance += self.env.now - wait_start
                trainer.latest_end = max(trainer.latest_end, self.env.now)
                yield self.trainer_workers.put(trainer)
                self._release_machine(unit, request)
                self._signal_staff_change()
                return 'stop'
            yield from self._travel_worker(trainer, unit.cell, domain='operation', speed=travel_speed)
            trainer_busy_start = self.env.now
            user.wait_assistance += self.env.now - wait_start
            self.trainer_waits.append(self.env.now - wait_start)
        if not self._can_start(user):
            if trainer is not None:
                self._add_worker_busy(trainer, trainer_busy_start, self.env.now)
                trainer.latest_end = max(trainer.latest_end, self.env.now)
                yield self.trainer_workers.put(trainer)
                self._signal_staff_change()
            self._release_machine(unit, request)
            return 'stop'
        # Tiempo de fuerza según perfil y máquina ('default' si la máquina no tiene uno propio).
        duration_spec = self.config['strength_times'][user.profile]
        duration = sample(duration_spec.get(exercise.machine_type, duration_spec['default']), self.rng_streams['strength'])
        activity_start = self.env.now
        yield self.env.timeout(duration)
        unit.busy_time += duration
        unit.busy_time_to_close += max(0.0, min(self.env.now, self.close_time) - activity_start)
        unit.usage_count += 1
        # Ejercicio completado: gasta una toalla y consume agua de su botella.
        exercise.status = 'completed'
        user.completed += 1
        user.towels -= int(self.config['supplies'].get('towels_per_exercise', 1))
        water_spec = self.config['supplies']['water_consumption_liters'][user.profile][exercise.category]
        water_need = sample(water_spec, self.rng_streams['water_consumption'])
        consumed = min(water_need, user.bottle_level)
        user.bottle_level = max(0.0, user.bottle_level - consumed)
        # Libera al entrenador, que queda ubicado en la celda de la máquina.
        if trainer is not None:
            self._add_worker_busy(trainer, trainer_busy_start, self.env.now)
            trainer.latest_end = max(trainer.latest_end, self.env.now)
            trainer.location = unit.cell
            yield self.trainer_workers.put(trainer)
            self._signal_staff_change()
        failed = self.rng_streams['failures'].random() < self._failure_probability(unit.machine_type)
        if failed:
            self._fail_machine(unit, user.profile)
        self._release_machine(unit, request)
        # Si la botella quedó vacía, va a recargar antes del siguiente ejercicio.
        if user.bottle_level <= 1e-09 and self._can_start(user):
            if not (yield from self._obtain_water(user)):
                return 'stop'
        return 'completed'

    # Cardio en trotadora: misma lógica para conseguir máquina, sin entrenador ni toallas.
    def _cardio(self, user: UserVisit) -> Generator:
        tolerance = self.config['profiles'][user.profile]['wait_tolerance']
        unit, request, outcome = (yield from self._acquire_machine(user, 'treadmill', None if tolerance is None else float(tolerance), queue_field='wait_cardio', is_cardio=True))
        if outcome != 'acquired':
            return
        assert unit is not None and request is not None
        if not self._can_start(user):
            self._release_machine(unit, request)
            return
        duration = sample(self.config['profiles'][user.profile]['cardio_time'], self.rng_streams['cardio'])
        activity_start = self.env.now
        yield self.env.timeout(duration)
        unit.busy_time += duration
        unit.busy_time_to_close += max(0.0, min(self.env.now, self.close_time) - activity_start)
        unit.usage_count += 1
        user.cardio_completed = True
        failed = self.rng_streams['failures'].random() < self._failure_probability('treadmill')
        if failed:
            self._fail_machine(unit, user.profile)
        self._release_machine(unit, request)

    # conseguir una máquina (fuerza o trotadora)
    def _acquire_machine(self, user: UserVisit, machine_type: str, tolerance: float | None, queue_field: str, *, is_cardio: bool, exercise: Exercise | None=None) -> Generator[Any, Any, tuple[MachineUnit | None, Any | None, str]]:
        waited = float(exercise.wait_accumulated) if exercise is not None else 0.0
        key = (user.user_id, machine_type)
        while self._can_start(user):
            # Su máquina falló y no había otra unidad: Express y Flexible pasan al siguiente ejercicio.
            if key in self.failure_no_alternative:
                self.failure_no_alternative.discard(key)
                if is_cardio:
                    pass
                elif user.profile in {'express', 'flexible'}:
                    return (None, None, 'unavailable')
            operational = [unit for unit in self.machines[machine_type] if unit.operational]
            # Todas las unidades de este tipo están en falla: Express se rinde (en fuerza); los demás esperan.
            if not operational:
                if user.profile == 'express' and (not is_cardio):
                    return (None, None, 'unavailable')
                allowed = self._allowed_wait(user, tolerance, waited)
                if allowed <= 0:
                    return (None, None, 'timed_out' if self._can_start(user) else 'stop')
                changed = self.machine_state_changed
                start = self.env.now
                result = (yield (changed | self.env.timeout(allowed)))
                elapsed = self.env.now - start
                waited += elapsed
                if exercise is not None:
                    exercise.wait_accumulated = waited
                setattr(user, queue_field, getattr(user, queue_field) + elapsed)
                if changed not in result:
                    return (None, None, 'timed_out' if self._can_start(user) else 'stop')
                continue
            # Traspaso forzado tras una falla: va a la unidad asignada respetando su orden en la cola.
            transfer = self.forced_transfers.pop(key, None)
            if transfer is not None:
                unit = self._unit_by_id(transfer['unit_id'])
                if unit is None or not unit.operational:
                    if transfer.get('own_gate') is not None and (not transfer['own_gate'].triggered):
                        transfer['own_gate'].succeed()
                    continue
            else:
                # Elección normal de unidad.
                free = [u for u in operational if u.resource.count == 0 and (not u.resource.queue)]
                if free:
                    unit = min(free, key=lambda u: (self.distance(user.location, u.cell), u.cell))
                elif user.profile == 'flexible' and (not is_cardio):
                    unit = min(operational, key=lambda u: (len(u.resource.queue), self.distance(user.location, u.cell), u.cell))
                else:
                    unit = min(operational, key=lambda u: (self.distance(user.location, u.cell), u.cell))
            # Camina hasta la unidad elegida.
            if not (yield from self._travel_user(user, unit.cell, guarded=True)):
                if transfer is not None and transfer.get('own_gate') is not None and (not transfer['own_gate'].triggered):
                    transfer['own_gate'].succeed()
                return (None, None, 'stop')
            if not unit.operational:
                if transfer is not None and transfer.get('own_gate') is not None and (not transfer['own_gate'].triggered):
                    transfer['own_gate'].succeed()
                continue
            if transfer is not None and transfer.get('predecessor_gate') is not None:
                pred = transfer['predecessor_gate']
                if not pred.triggered:
                    yield pred
            # Se pone en la cola de la unidad. Si estaba libre, la obtiene de inmediato.
            request = unit.resource.request()
            self.request_context[request] = user
            unit.queue_change(self.env.now, len(unit.resource.queue), self.close_time)
            if transfer is not None and transfer.get('own_gate') is not None and (not transfer['own_gate'].triggered):
                transfer['own_gate'].succeed()
            was_queued = not request.triggered
            if was_queued:
                unit.queue_entries += 1
                unit.max_queue = max(unit.max_queue, len(unit.resource.queue))
            if request.triggered and unit.operational:
                self.request_context.pop(request, None)
                unit.mark_acquired(self.env.now)
                return (unit, request, 'acquired')
            allowed = self._allowed_wait(user, tolerance, waited)
            if allowed <= 0:
                self._cancel_machine_request(unit, request)
                self.request_context.pop(request, None)
                return (None, None, 'timed_out' if self._can_start(user) else 'stop')
            start = self.env.now
            # Espera lo primero entre: obtener la máquina, que la máquina falle o agotar su espera permitida.
            failure_signal = unit.failure_event
            result = (yield (request | failure_signal | self.env.timeout(allowed)))
            elapsed = self.env.now - start
            waited += elapsed
            if exercise is not None:
                exercise.wait_accumulated = waited
            setattr(user, queue_field, getattr(user, queue_field) + elapsed)
            if was_queued and elapsed > 0:
                unit.queue_waits.append(elapsed)
            if request in result:
                self.request_context.pop(request, None)
                if unit.operational:
                    unit.queue_change(self.env.now, len(unit.resource.queue), self.close_time)
                    unit.mark_acquired(self.env.now)
                    return (unit, request, 'acquired')
                self._release_machine(unit, request)
                continue
            if request in unit.resource.queue:
                self._cancel_machine_request(unit, request)
            self.request_context.pop(request, None)
            # La máquina falló mientras esperaba: vuelve a intentar con otra unidad.
            if failure_signal in result:
                continue
            return (None, None, 'timed_out' if self._can_start(user) else 'stop')
        return (None, None, 'stop')

    # Espera permitida 
    def _allowed_wait(self, user: UserVisit, tolerance: float | None, already_waited: float) -> float:
        guard = self._remaining_guard(user)
        if tolerance is None:
            return guard
        return max(0.0, min(guard, tolerance - already_waited))

    # ===== 7. FALLAS Y REPARACIONES =====
    def _failure_probability(self, machine_type: str) -> float:
        probabilities = self.config['failure_probability']
        reference_profile = next(iter(self.config['profiles']))
        return float(probabilities[reference_profile][machine_type])

    def _fail_machine(self, unit: MachineUnit, profile: str) -> None:
        if not unit.operational:
            return
        queued_requests = list(unit.resource.queue)
        queued_users: list[UserVisit] = []
        for req in queued_requests:
            user = self.request_context.get(req)
            if user is not None:
                queued_users.append(user)
            req.cancel()
        unit.queue_change(self.env.now, len(unit.resource.queue), self.close_time)
        unit.operational = False
        unit.failure_count += 1
        failure_time = self.env.now
        self.maintenance_pending += 1
        signal = unit.failure_event
        alternatives = [u for u in self.machines[unit.machine_type] if u.operational and u.unit_id != unit.unit_id]
        destination: MachineUnit | None = None
        if alternatives:
            destination = min(alternatives, key=lambda u: (len(u.resource.queue), self.distance(unit.cell, u.cell), u.cell))
            predecessor_gate = None
            for rank, queued_user in enumerate(queued_users, start=1):
                own_gate = self.env.event()
                self.forced_transfers[queued_user.user_id, unit.machine_type] = {'unit_id': destination.unit_id, 'predecessor_gate': predecessor_gate, 'own_gate': own_gate, 'rank': rank, 'from_unit': unit.unit_id}
                predecessor_gate = own_gate
        else:
            for queued_user in queued_users:
                self.failure_no_alternative.add((queued_user.user_id, unit.machine_type))
        if not signal.triggered:
            signal.succeed()
        unit.failure_event = self.env.event()
        self._signal_machine_change()
        self._signal_staff_change()
        self.env.process(self._repair_machine(unit, failure_time))

    # Espera un técnico libre (FIFO)
    def _repair_machine(self, unit: MachineUnit, failure_time: float) -> Generator:
        queue_start = self.env.now
        technician: Worker = (yield self.technician_workers.get())
        dispatch_time = self.env.now
        travel = (yield from self._travel_worker(technician, unit.cell, domain='maintenance'))
        repair_start = self.env.now
        repair_wait = repair_start - queue_start
        duration = sample(self.config['machines'][unit.machine_type]['repair_time'], self.rng_streams['repairs'])
        work_start = self.env.now
        yield self.env.timeout(duration)
        repair_end = self.env.now
        self._add_worker_busy(technician, work_start, repair_end)
        technician.latest_end = max(technician.latest_end, repair_end)
        unit.downtime += max(0.0, min(repair_end, self.close_time) - failure_time)
        returned_today = repair_end < self.close_time
        if returned_today:
            unit.operational = True
            self._signal_machine_change()
        self.maintenance_pending -= 1
        self.repair_records.append({'replication': self.replication, 'unit_id': unit.unit_id, 'machine_type': unit.machine_type, 'failure_minute': round(failure_time, 4), 'repair_start_minute': round(repair_start, 4), 'repair_end_minute': round(repair_end, 4), 'repair_duration': round(duration, 4), 'queue_wait': round(repair_wait, 4), 'returned_same_day': returned_today})
        # Si hay otra reparación esperando, el técnico queda disponible de inmediato; si no, vuelve a recepción.
        if getattr(self.technician_workers, 'get_queue', []):
            yield self.technician_workers.put(technician)
        else:
            reception = int(self.config['layout']['locations']['reception'])
            if technician.location != reception:
                yield from self._travel_worker(technician, reception, domain='maintenance')
            yield self.technician_workers.put(technician)
        self._signal_staff_change()

    # Busca una unidad por su id (ej. 'leg_press-02').
    def _unit_by_id(self, unit_id: str) -> MachineUnit | None:
        for units in self.machines.values():
            for unit in units:
                if unit.unit_id == unit_id:
                    return unit
        return None

    # Avisa a quienes esperan un cambio en las máquinas y crea una señal nueva.
    def _signal_machine_change(self) -> None:
        if not self.machine_state_changed.triggered:
            self.machine_state_changed.succeed()
        self.machine_state_changed = self.env.event()

    # Libera la unidad y actualiza su estadística de cola.
    def _release_machine(self, unit: MachineUnit, request: Any) -> None:
        unit.mark_released(self.env.now, self.close_time)
        unit.resource.release(request)
        unit.queue_change(self.env.now, len(unit.resource.queue), self.close_time)

    def _cancel_machine_request(self, unit: MachineUnit, request: Any) -> None:
        if request in unit.resource.queue:
            request.cancel()
        unit.queue_change(self.env.now, len(unit.resource.queue), self.close_time)

    # ===== 8. INSUMOS: AGUA Y TOALLAS =====
    # Va a buscar toallas (hasta max_towels_per_pickup).
    def _obtain_towels(self, user: UserVisit) -> Generator[Any, Any, bool]:
        maximum = int(self.config['supplies'].get('max_towels_per_pickup', 2))
        amount = (yield from self._visit_supply(user, 'towels', float(maximum)))
        if amount <= 0:
            return False
        taken = int(round(amount))
        user.towels += taken
        user.extra_towels_taken += taken
        self.total_towels_delivered += taken
        return True

    # Recarga la botella hasta su capacidad.
    def _obtain_water(self, user: UserVisit) -> Generator[Any, Any, bool]:
        requested = max(0.0, user.bottle_capacity - user.bottle_level)
        if requested <= 0:
            return True
        amount = (yield from self._visit_supply(user, 'water', requested))
        if amount <= 0:
            return False
        user.bottle_level = min(user.bottle_capacity, user.bottle_level + amount)
        self.total_water_delivered += amount
        return True

    # Visita a un punto de insumo: fila FIFO de usuarios -> punto físico -> toma min(pedido, stock).
    # Si no hay stock: registra el quiebre, pide reposición urgente y espera a que repongan.
    def _visit_supply(self, user: UserVisit, kind: str, requested: float) -> Generator[Any, Any, float]:
        location_key = 'water_station' if kind == 'water' else 'towel_station'
        location = int(self.config['layout']['locations'][location_key])
        if not (yield from self._travel_user(user, location, guarded=True)):
            return 0.0
        wait_field = 'wait_water' if kind == 'water' else 'wait_towels'
        wait_start = self.env.now
        fifo_request = self.supply_user_fifo[kind].request()
        guard = self._remaining_guard(user)
        if guard <= 0:
            fifo_request.cancel()
            return 0.0
        result = (yield (fifo_request | self.env.timeout(guard)))
        if fifo_request not in result:
            fifo_request.cancel()
            setattr(user, wait_field, getattr(user, wait_field) + self.env.now - wait_start)
            return 0.0
        try:
            while self._can_start(user):
                point_request = self.supply_points[kind].request()
                guard = self._remaining_guard(user)
                if guard <= 0:
                    point_request.cancel()
                    return 0.0
                result = (yield (point_request | self.env.timeout(guard)))
                if point_request not in result:
                    point_request.cancel()
                    setattr(user, wait_field, getattr(user, wait_field) + self.env.now - wait_start)
                    return 0.0
                if not self._can_start(user):
                    self.supply_points[kind].release(point_request)
                    setattr(user, wait_field, getattr(user, wait_field) + self.env.now - wait_start)
                    return 0.0
                available = float(self.stock[kind].level)
                if available > 1e-12:
                    amount = min(requested, available)
                    before = available
                    yield self.stock[kind].get(amount)
                    self._record_stock_depletion_if_needed(kind, before, float(self.stock[kind].level), entity_id=user.user_id, profile=user.profile, location=location)
                    pickup = float(self.config['supplies']['pickup_time'])
                    yield self.env.timeout(pickup)
                    self.supply_points[kind].release(point_request)
                    setattr(user, wait_field, getattr(user, wait_field) + max(0.0, self.env.now - wait_start - pickup))
                    return amount
                self.supply_points[kind].release(point_request)
                self._ensure_stockout_active(kind, entity_id=user.user_id, profile=user.profile, location=location, cause='empty_on_arrival')
                self._trigger_replenishment(kind, priority=0, reason='urgent')
                changed = self.stock_changed[kind]
                result = (yield (changed | self.env.timeout(self._remaining_guard(user))))
                if changed not in result:
                    setattr(user, wait_field, getattr(user, wait_field) + self.env.now - wait_start)
                    return 0.0
            setattr(user, wait_field, getattr(user, wait_field) + self.env.now - wait_start)
            return 0.0
        finally:
            self.supply_user_fifo[kind].release(fifo_request)

    # Contabilidad de quiebres de stock: inicio, término y duración (contada solo hasta el cierre).
    def _record_stock_depletion_if_needed(self, kind: str, before: float, after: float, *, entity_id: str, profile: str | None, location: Any) -> None:
        if before > 1e-12 and after <= 1e-12:
            self._ensure_stockout_active(kind, entity_id=entity_id, profile=profile, location=location, cause='depletion')
            self._trigger_replenishment(kind, priority=0, reason='urgent')

    def _ensure_stockout_active(self, kind: str, *, entity_id: str='system', profile: str | None=None, location: Any=None, cause: str='depletion') -> None:
        if self.stockout_active[kind]:
            return
        self.stockout_active[kind] = True
        self.stockout_started_at[kind] = float(self.env.now)
        self.stockouts[kind] += 1

    def _end_stockout_if_active(self, kind: str) -> None:
        if not self.stockout_active[kind]:
            return
        started = self.stockout_started_at[kind]
        start = float(self.env.now if started is None else started)
        counted_end = min(float(self.env.now), self.close_time)
        counted_start = min(start, self.close_time)
        self.stockout_duration_to_close[kind] += max(0.0, counted_end - counted_start)
        self.stockout_active[kind] = False
        self.stockout_started_at[kind] = None

    def _stockout_duration(self, kind: str) -> float:
        total = float(self.stockout_duration_to_close[kind])
        if self.stockout_active[kind] and self.stockout_started_at[kind] is not None:
            start = min(float(self.stockout_started_at[kind]), self.close_time)
            total += max(0.0, self.close_time - start)
        return total

    # Cada check_interval revisa el stock; si está bajo threshold y hay recepcionista libre,
    # pide una reposición periódica.
    def _periodic_supply_check(self, kind: str) -> Generator:
        interval = float(self.config['supplies'][kind]['check_interval'])
        while self.env.now + interval < self.close_time - 1e-09:
            yield self.env.timeout(interval)
            if self.stock[kind].level < float(self.config['supplies'][kind]['threshold']) and self.reception_resource.count < self.reception_resource.capacity:
                self._trigger_replenishment(kind, priority=2, reason='periodic')

    # Solo hay una reposición activa por insumo. Si llega una urgente mientras se espera una
    # periódica, se le sube la prioridad y se la despierta.
    def _trigger_replenishment(self, kind: str, priority: int, reason: str) -> None:
        if self.env.now >= self.close_time:
            return
        if self.replenishment_active[kind]:
            current = self.replenishment_priority[kind]
            if current is None or priority < current:
                self.replenishment_priority[kind] = priority
                self.replenishment_reason[kind] = reason
                wake = self.replenishment_wake[kind]
                if not wake.triggered:
                    wake.succeed()
            return
        self.replenishment_active[kind] = True
        self.replenishment_priority[kind] = priority
        self.replenishment_reason[kind] = reason
        self.env.process(self._replenish(kind, priority, reason))

    # Reposición
    def _replenish(self, kind: str, priority: int, reason: str) -> Generator:
        request = None
        while self.env.now < self.close_time:
            effective_priority = int(self.replenishment_priority[kind] or 0)
            request = self.reception_resource.request(priority=effective_priority)
            wake = self.replenishment_wake[kind]
            result = (yield (request | wake | self.env.timeout(max(0.0, self.close_time - self.env.now))))
            if request in result:
                break
            if request in self.reception_resource.queue:
                request.cancel()
            if wake in result:
                self.replenishment_wake[kind] = self.env.event()
                continue
            request = None
            break
        if request is None or not request.triggered:
            self.replenishment_active[kind] = False
            self.replenishment_priority[kind] = None
            self.replenishment_reason[kind] = None
            self.replenishment_wake[kind] = self.env.event()
            self._signal_staff_change()
            return
        if self.env.now >= self.close_time:
            self.reception_resource.release(request)
            self.replenishment_active[kind] = False
            self.replenishment_priority[kind] = None
            self.replenishment_reason[kind] = None
            self.replenishment_wake[kind] = self.env.event()
            self._signal_staff_change()
            return
        # Ya tiene el turno: toma un recepcionista y va al punto del insumo.
        worker: Worker = (yield self.reception_workers.get())
        effective_reason = str(self.replenishment_reason[kind] or reason)
        reception = int(self.config['layout']['locations']['reception'])
        location_key = 'water_station' if kind == 'water' else 'towel_station'
        destination = int(self.config['layout']['locations'][location_key])
        yield from self._travel_worker(worker, destination, domain='operation')
        point_request = self.supply_points[kind].request()
        yield point_request
        duration = sample(self.config['supplies'][kind]['refill_time'], self.rng_streams[f'replenishment_{kind}'])
        work_start = self.env.now
        yield self.env.timeout(duration)
        work_end = self.env.now
        self._add_worker_busy(worker, work_start, work_end)
        # Rellena hasta la capacidad, termina el quiebre y avisa a los usuarios que esperaban.
        level_before = float(self.stock[kind].level)
        missing = float(self.stock[kind].capacity - self.stock[kind].level)
        if missing > 0:
            yield self.stock[kind].put(missing)
        self._end_stockout_if_active(kind)
        self.supply_points[kind].release(point_request)
        self.replenishments[f'{kind}_{effective_reason}'] += 1
        changed = self.stock_changed[kind]
        if not changed.triggered:
            changed.succeed()
        self.stock_changed[kind] = self.env.event()
        yield from self._travel_worker(worker, reception, domain='operation')
        worker.latest_end = max(worker.latest_end, self.env.now)
        yield self.reception_workers.put(worker)
        self.reception_resource.release(request)
        self.replenishment_active[kind] = False
        self.replenishment_priority[kind] = None
        self.replenishment_reason[kind] = None
        self.replenishment_wake[kind] = self.env.event()
        self._signal_staff_change()

    # ===== 9. SALIDA DE USUARIOS Y CIERRE DEL PERSONAL =====
    # Ruta de salida 13 -> 6 -> 1 sin límite de tiempo; al salir se calcula su insatisfacción.
    def _exit_user(self, user: UserVisit) -> Generator:
        if user.exit_time is not None:
            return
        for location in (int(self.config['layout']['locations']['workout_start']), int(self.config['layout']['locations']['passage']), int(self.config['layout']['locations']['entrance'])):
            if user.location != location:
                yield from self._travel_user(user, location, guarded=False)
        user.exit_time = self.env.now
        user.dissatisfaction = self._dissatisfaction(user)
        self.occupancy.change(self.env.now, -1)
        self.last_exit = max(self.last_exit, self.env.now)
        self._signal_staff_change()

    # Cierre del personal
    def _staff_shutdown_process(self) -> Generator:
        yield self.close_event
        trainers = self.env.process(self._shutdown_trainers())
        technicians = self.env.process(self._shutdown_technicians())
        yield (trainers & technicians)
        while not (self.occupancy.current == 0 and self.staff_departed['trainers'] and self.staff_departed['technicians'] and (len(self.reception_workers.items) == len(self.workers['receptionists'])) and (not any(self.replenishment_active.values()))):
            changed = self.staff_state_changed
            yield changed
        yield from self._depart_group('receptionists', self.reception_workers)
        self.staff_departed['receptionists'] = True

    def _shutdown_trainers(self) -> Generator:
        while len(self.trainer_workers.items) < len(self.workers['trainers']):
            changed = self.staff_state_changed
            yield changed
        yield from self._depart_group('trainers', self.trainer_workers)
        self.staff_departed['trainers'] = True
        self._signal_staff_change()

    def _shutdown_technicians(self) -> Generator:
        while not (self.occupancy.current == 0 and self.maintenance_pending == 0 and (len(self.technician_workers.items) == len(self.workers['technicians']))):
            changed = self.staff_state_changed
            yield changed
        yield from self._depart_group('technicians', self.technician_workers)
        self.staff_departed['technicians'] = True
        self._signal_staff_change()

    def _depart_group(self, key: str, store: simpy.Store) -> Generator:
        workers = []
        while store.items:
            workers.append((yield store.get()))
        processes = [self.env.process(self._depart_worker(worker)) for worker in workers]
        for process in processes:
            yield process

    # Desde recepción va directo a la entrada; desde el salón pasa por 13 y 6.
    def _depart_worker(self, worker: Worker) -> Generator:
        reception = int(self.config['layout']['locations']['reception'])
        workout_start = int(self.config['layout']['locations']['workout_start'])
        passage = int(self.config['layout']['locations']['passage'])
        entrance = int(self.config['layout']['locations']['entrance'])
        if worker.location == reception:
            route = [entrance]
        else:
            route = [workout_start, passage, entrance]
        for destination in route:
            if worker.location != destination:
                yield from self._travel_worker(worker, destination, domain='operation')
        worker.exit_time = self.env.now
        worker.latest_end = max(worker.latest_end, self.env.now)

    # Avisa cambios relevantes para el cierre del personal y crea una señal nueva.
    def _signal_staff_change(self) -> None:
        if not self.staff_state_changed.triggered:
            self.staff_state_changed.succeed()
        self.staff_state_changed = self.env.event()

    # ===== 10. DESPLAZAMIENTOS, GRILLA Y AUXILIARES =====
    # Mueve al usuario. guarded=True: si el tiempo no alcanza, camina lo que puede (posición
    # interpolada) y retorna False.
    def _travel_user(self, user: UserVisit, destination: int, guarded: bool) -> Generator[Any, Any, bool]:
        origin = user.location
        if origin == destination:
            return True
        duration = self.travel_time(origin, destination, user.speed)
        if guarded:
            remaining = self._remaining_guard(user)
            if remaining <= 0:
                return False
            if duration > remaining:
                yield self.env.timeout(remaining)
                user.travel_time += remaining
                user.location = self._interpolate_location(origin, destination, remaining / duration)
                return False
        yield self.env.timeout(duration)
        user.travel_time += duration
        user.location = destination
        return True

    def _worker_speed(self, worker: Worker) -> float:
        return float(worker.speed)

    def _worker_travel_duration(self, worker: Worker, destination: int) -> float:
        speed = self._worker_speed(worker)
        return self.travel_time(worker.location, destination, speed)

    # Mueve a un trabajador. El tiempo caminando cuenta como tiempo ocupado.
    def _travel_worker(self, worker: Worker, destination: int, *, domain: str, speed: float | None=None) -> Generator[Any, Any, float]:
        origin = worker.location
        if origin == destination:
            return 0.0
        speed = self._worker_speed(worker) if speed is None else float(speed)
        worker.speed = speed
        duration = self.travel_time(origin, destination, speed)
        yield self.env.timeout(duration)
        worker.travel_time += duration
        self._add_worker_busy(worker, self.env.now - duration, self.env.now)
        worker.latest_end = max(worker.latest_end, self.env.now)
        worker.location = destination
        return duration

    # Marca como omitidos todos los ejercicios pendientes.
    def _omit_pending(self, user: UserVisit, *, reason: str) -> None:
        for exercise in user.exercises:
            if exercise.status == 'pending':
                exercise.status = 'omitted'
                user.omitted += 1

    # Insatisfacción 
    def _dissatisfaction(self, user: UserVisit) -> float:
        profile = self.config['profiles'][user.profile]
        max_stay = float(profile['max_stay'])
        routine = 1.0 - (user.completed / user.planned if user.planned else 1.0)
        wait = min(1.0, user.operational_wait / max_stay)
        cardio = 1.0 if user.cardio_planned and (not user.cardio_completed) else 0.0
        supplies = min(1.0, (user.wait_water + user.wait_towels) / max_stay)
        weights = profile['dissatisfaction_weights']
        value = float(weights['routine']) * routine + float(weights['wait']) * wait + float(weights['cardio']) * cardio + float(weights['supplies']) * supplies
        return min(1.0, max(0.0, value))

    # Tiempo que le queda al usuario
    def _remaining_guard(self, user: UserVisit) -> float:
        return max(0.0, min(user.deadline, self.close_time) - self.env.now)

    def _can_start(self, user: UserVisit) -> bool:
        return self.env.now < min(user.deadline, self.close_time) - 1e-12

    # Suma tiempo ocupado al trabajador (total y solo hasta el cierre).
    def _add_worker_busy(self, worker: Worker, start: float, end: float) -> None:
        elapsed = max(0.0, float(end) - float(start))
        worker.busy_time += elapsed
        worker.busy_time_to_close += max(0.0, min(float(end), self.close_time) - max(float(start), 0.0))

    def cell_coordinates(self, cell: Any) -> tuple[float, float]:
        if isinstance(cell, (tuple, list)) and len(cell) == 2:
            return (float(cell[0]), float(cell[1]))
        columns = int(self.config['layout']['columns'])
        size = float(self.config['layout']['cell_size_m'])
        row, col = divmod(int(cell) - 1, columns)
        return ((col + 0.5) * size, (row + 0.5) * size)

    # Punto intermedio entre dos celdas (para quien queda a mitad de camino).
    def _interpolate_location(self, first: Any, second: Any, fraction: float) -> tuple[float, float]:
        ax, ay = self.cell_coordinates(first)
        bx, by = self.cell_coordinates(second)
        weight = min(1.0, max(0.0, float(fraction)))
        return (ax + weight * (bx - ax), ay + weight * (by - ay))

    # Distancia 
    def distance(self, first: Any, second: Any) -> float:
        ax, ay = self.cell_coordinates(first)
        bx, by = self.cell_coordinates(second)
        manhattan = abs(ax - bx) + abs(ay - by)
        euclidean = math.hypot(ax - bx, ay - by)
        weights = self.config['layout']['distance_weights']
        return float(weights['manhattan']) * manhattan + float(weights['euclidean']) * euclidean

    # Tiempo de viaje (min) = distancia (m) / velocidad (m/min).
    def travel_time(self, first: Any, second: Any, speed: float) -> float:
        if speed <= 0:
            raise ValueError('La velocidad debe ser positiva')
        return self.distance(first, second) / speed

    # ===== 11. MÉTRICAS Y COSTOS =====
    def _build_metrics(self) -> dict[str, float]:
        admitted = len(self.users)
        rejected = len(self.rejected)
        arrivals = admitted + rejected
        all_attempts = list(self.users) + list(self.rejected)
        total_planned = sum((user.planned for user in self.users))
        total_completed = sum((user.completed for user in self.users))
        routine_completed = sum((user.completed == user.planned for user in self.users))
        cardio_planned = sum((user.cardio_planned for user in self.users))
        cardio_completed = sum((user.cardio_completed for user in self.users))
        stays = [float(user.exit_time - user.arrival) for user in self.users if user.exit_time is not None]
        travels = [user.travel_time for user in self.users]
        operational_waits = [user.operational_wait for user in self.users]
        total_waits = [user.total_wait for user in self.users]
        dissatisfactions = [user.dissatisfaction for user in self.users]
        global_dissatisfactions = dissatisfactions + [1.0] * rejected
        machine_units = [unit for units in self.machines.values() for unit in units]
        costs = self._costs(machine_units)
        last_staff_exit = max((w.exit_time or 0.0 for group in self.workers.values() for w in group))

        # Agrega mean_, median_, p75_ y p90_ de una lista de valores.
        def stats_into(prefix: str, values: list[float], target: dict[str, float]) -> None:
            clean = np.asarray([float(v) for v in values if v is not None and np.isfinite(v)], dtype=float)
            if len(clean) == 0:
                target[f'mean_{prefix}'] = 0.0
                target[f'median_{prefix}'] = 0.0
                target[f'p75_{prefix}'] = 0.0
                target[f'p90_{prefix}'] = 0.0
                return
            target[f'mean_{prefix}'] = float(np.mean(clean))
            target[f'median_{prefix}'] = float(np.median(clean))
            target[f'p75_{prefix}'] = float(np.percentile(clean, 75))
            target[f'p90_{prefix}'] = float(np.percentile(clean, 90))
        # Utilización = tiempo ocupado hasta el cierre / (n.º de trabajadores * 900 min). Incluye caminar.
        trainer_busy = sum((w.busy_time_to_close for w in self.workers['trainers']))
        reception_busy = sum((w.busy_time_to_close for w in self.workers['receptionists']))
        technician_busy = sum((w.busy_time_to_close for w in self.workers['technicians']))
        repair_waits = [float(row['queue_wait']) for row in self.repair_records]
        # Métricas globales de la jornada.
        metrics: dict[str, float] = {'replication': float(self.replication), 'arrivals': float(arrivals), 'admitted': float(admitted), 'rejected': float(rejected), 'rejected_capacity': float(self.rejection_reasons['capacity']), 'rejected_admission_closed': float(self.rejection_reasons['admission_closed']), 'rejection_rate': rejected / arrivals if arrivals else 0.0, 'mean_occupancy': self.occupancy.mean_until(self.close_time), 'max_occupancy': float(self.occupancy.maximum), 'proportion_at_capacity': self.occupancy.proportion_at(self.close_time, self.capacity), 'occupancy_at_close': float(self.occupancy_at_close), 'mean_water_wait': float(np.mean([u.wait_water for u in self.users])) if self.users else 0.0, 'mean_towel_wait': float(np.mean([u.wait_towels for u in self.users])) if self.users else 0.0, 'completion_rate': total_completed / total_planned if total_planned else 0.0, 'exercise_completion_rate': total_completed / total_planned if total_planned else 0.0, 'routine_completion_rate': routine_completed / admitted if admitted else 0.0, 'planned_exercises': float(total_planned), 'completed_exercises': float(total_completed), 'omitted_exercises': float(sum((u.omitted for u in self.users))), 'pending_exercises': float(sum((exercise.status == 'pending' for user in self.users for exercise in user.exercises))), 'postponed_exercises': float(sum((u.postponed for u in self.users))), 'cardio_planned': float(cardio_planned), 'cardio_completed': float(cardio_completed), 'cardio_completion_rate': cardio_completed / cardio_planned if cardio_planned else 0.0, 'global_dissatisfaction': float(np.mean(global_dissatisfactions)) if global_dissatisfactions else 0.0, 'machine_failures': float(sum((u.failure_count for u in machine_units))), 'machine_downtime': float(sum((u.downtime for u in machine_units))), 'repair_count': float(len(self.repair_records)), 'total_repair_wait': float(sum(repair_waits)), 'trainer_requests': float(self.trainer_request_count), 'mean_trainer_wait': float(np.mean(self.trainer_waits)) if self.trainer_waits else 0.0, 'trainer_utilization': trainer_busy / (len(self.workers['trainers']) * self.close_time), 'reception_utilization': reception_busy / (len(self.workers['receptionists']) * self.close_time), 'technician_utilization': technician_busy / (len(self.workers['technicians']) * self.close_time), 'water_stockouts': float(self.stockouts['water']), 'towel_stockouts': float(self.stockouts['towels']), 'water_stockout_duration': self._stockout_duration('water'), 'towel_stockout_duration': self._stockout_duration('towels'), 'water_replenishments': float(sum((v for k, v in self.replenishments.items() if k.startswith('water')))), 'towel_replenishments': float(sum((v for k, v in self.replenishments.items() if k.startswith('towels')))), 'water_replenishments_urgent': float(self.replenishments['water_urgent']), 'water_replenishments_periodic': float(self.replenishments['water_periodic']), 'towel_replenishments_urgent': float(self.replenishments['towels_urgent']), 'towel_replenishments_periodic': float(self.replenishments['towels_periodic']), 'water_delivered_liters': float(self.total_water_delivered), 'towels_delivered': float(self.total_towels_delivered), 'post_close_operation_minutes': max(0.0, last_staff_exit - self.close_time), 'overtime_operation_minutes': max(0.0, max(self.last_exit, last_staff_exit) - self.close_time)}
        stats_into('stay', stays, metrics)
        stats_into('travel_time', travels, metrics)
        stats_into('operational_wait', operational_waits, metrics)
        stats_into('total_wait', total_waits, metrics)
        stats_into('dissatisfaction', dissatisfactions, metrics)
        stats_into('global_dissatisfaction', global_dissatisfactions, metrics)
        stats_into('repair_wait', repair_waits, metrics)
        for profile in self.config['profiles']:
            # Métricas por perfil.
            group = [u for u in self.users if u.profile == profile]
            rejected_group = [u for u in self.rejected if u.profile == profile]
            group_attempts = len(group) + len(rejected_group)
            planned = sum((u.planned for u in group))
            completed = sum((u.completed for u in group))
            routines_done = sum((u.completed == u.planned for u in group))
            cardio_p = sum((u.cardio_planned for u in group))
            cardio_c = sum((u.cardio_completed for u in group))
            metrics[f'arrivals_{profile}'] = float(group_attempts)
            metrics[f'admitted_{profile}'] = float(len(group))
            metrics[f'rejected_{profile}'] = float(len(rejected_group))
            metrics[f'rejection_rate_{profile}'] = len(rejected_group) / group_attempts if group_attempts else 0.0
            metrics[f'completion_rate_{profile}'] = completed / planned if planned else 0.0
            metrics[f'exercise_completion_rate_{profile}'] = completed / planned if planned else 0.0
            metrics[f'routine_completion_rate_{profile}'] = routines_done / len(group) if group else 0.0
            metrics[f'planned_exercises_{profile}'] = float(planned)
            metrics[f'completed_exercises_{profile}'] = float(completed)
            metrics[f'omitted_exercises_{profile}'] = float(sum((u.omitted for u in group)))
            metrics[f'pending_exercises_{profile}'] = float(sum((ex.status == 'pending' for u in group for ex in u.exercises)))
            metrics[f'cardio_planned_{profile}'] = float(cardio_p)
            metrics[f'cardio_completed_{profile}'] = float(cardio_c)
            metrics[f'cardio_completion_rate_{profile}'] = cardio_c / cardio_p if cardio_p else 0.0
            metrics[f'mean_reception_wait_{profile}'] = float(np.mean([u.wait_reception for u in group])) if group else 0.0
            metrics[f'mean_machine_wait_{profile}'] = float(np.mean([u.wait_machine for u in group])) if group else 0.0
            metrics[f'mean_assistance_wait_{profile}'] = float(np.mean([u.wait_assistance for u in group])) if group else 0.0
            metrics[f'mean_cardio_wait_{profile}'] = float(np.mean([u.wait_cardio for u in group])) if group else 0.0
            metrics[f'mean_supply_wait_{profile}'] = float(np.mean([u.supply_wait for u in group])) if group else 0.0
            metrics[f'mean_wait_{profile}'] = float(np.mean([u.operational_wait for u in group])) if group else 0.0
            stats_into(f'stay_{profile}', [u.exit_time - u.arrival for u in group if u.exit_time is not None], metrics)
            stats_into(f'operational_wait_{profile}', [u.operational_wait for u in group], metrics)
            stats_into(f'total_wait_{profile}', [u.total_wait for u in group], metrics)
            stats_into(f'dissatisfaction_{profile}', [u.dissatisfaction for u in group], metrics)
        # Utilización de cada trabajador.
        for group_name, workers in self.workers.items():
            for worker in workers:
                metrics[f'worker_{worker.worker_id}_utilization'] = worker.busy_time_to_close / self.close_time
        # Métricas por bloque horario (y por perfil dentro de cada bloque).
        intervals = list(self.config['arrival_rates_per_hour']['intervals'])
        for block_index, interval in enumerate(intervals, start=1):
            a, b = (float(interval['start']), float(interval['end']))
            block_attempts = [u for u in all_attempts if a <= u.arrival < b]
            block_users = [u for u in self.users if a <= u.arrival < b]
            block_rejected = [u for u in self.rejected if a <= u.arrival < b]
            suffix = f'block_{block_index}'
            metrics[f'arrivals_{suffix}'] = float(len(block_attempts))
            metrics[f'admitted_{suffix}'] = float(len(block_users))
            metrics[f'rejected_{suffix}'] = float(len(block_rejected))
            metrics[f'rejection_rate_{suffix}'] = len(block_rejected) / len(block_attempts) if block_attempts else 0.0
            stats_into(f'total_wait_{suffix}', [u.total_wait for u in block_users], metrics)
            stats_into(f'operational_wait_{suffix}', [u.operational_wait for u in block_users], metrics)
            for profile in self.config['profiles']:
                patt = [u for u in block_attempts if u.profile == profile]
                pus = [u for u in block_users if u.profile == profile]
                prej = [u for u in block_rejected if u.profile == profile]
                ps = f'{profile}_{suffix}'
                metrics[f'arrivals_{ps}'] = float(len(patt))
                metrics[f'admitted_{ps}'] = float(len(pus))
                metrics[f'rejected_{ps}'] = float(len(prej))
                metrics[f'rejection_rate_{ps}'] = len(prej) / len(patt) if patt else 0.0
                stats_into(f'total_wait_{ps}', [u.total_wait for u in pus], metrics)
                stats_into(f'operational_wait_{ps}', [u.operational_wait for u in pus], metrics)
        # Métricas por tipo de máquina y por unidad.
        for machine_type, units in self.machines.items():
            operational_util = sum((u.occupied_time_to_close for u in units)) / (len(units) * self.close_time)
            effective_util = sum((u.busy_time_to_close for u in units)) / (len(units) * self.close_time)
            metrics[f'operational_utilization_{machine_type}'] = operational_util
            metrics[f'effective_utilization_{machine_type}'] = effective_util
            metrics[f'utilization_{machine_type}'] = effective_util
            metrics[f'mean_queue_length_{machine_type}'] = float(np.mean([u.mean_queue_until(self.close_time) for u in units]))
            waits_type = [wait for unit in units for wait in unit.queue_waits]
            metrics[f'mean_machine_wait_{machine_type}'] = float(np.mean(waits_type)) if waits_type else 0.0
            metrics[f'uses_{machine_type}'] = float(sum((u.usage_count for u in units)))
            metrics[f'failures_{machine_type}'] = float(sum((u.failure_count for u in units)))
            metrics[f'downtime_{machine_type}'] = float(sum((u.downtime for u in units)))
            repairs_type = [float(r['queue_wait']) for r in self.repair_records if r['machine_type'] == machine_type]
            metrics[f'mean_repair_wait_{machine_type}'] = float(np.mean(repairs_type)) if repairs_type else 0.0
            for unit in units:
                prefix = f'unit_{unit.unit_id}'
                metrics[f'{prefix}_operational_utilization'] = unit.occupied_time_to_close / self.close_time
                metrics[f'{prefix}_effective_utilization'] = unit.busy_time_to_close / self.close_time
                metrics[f'{prefix}_utilization'] = unit.busy_time_to_close / self.close_time
                metrics[f'{prefix}_failures'] = float(unit.failure_count)
                metrics[f'{prefix}_downtime'] = float(unit.downtime)
                metrics[f'{prefix}_uses'] = float(unit.usage_count)
                metrics[f'{prefix}_max_queue'] = float(unit.max_queue)
                metrics[f'{prefix}_mean_queue_length'] = unit.mean_queue_until(self.close_time)
                metrics[f'{prefix}_mean_queue_wait'] = float(np.mean(unit.queue_waits)) if unit.queue_waits else 0.0
        metrics.update(costs)
        return {key: round(float(value), 6) for key, value in metrics.items()}

    # Costo operacional total 
    def _costs(self, units: list[MachineUnit]) -> dict[str, float]:
        ordinary_hours = float(self.config['schedule']['ordinary_hours'])
        personnel = 0.0
        overtime_by_group: dict[str, float] = {}
        for key in ('receptionists', 'trainers', 'technicians'):
            spec = self.config['staff'][key]
            # Costo ordinario = 15 h * costo/h * n.º de trabajadores (un trabajador extra en P3 se cobra solo).
            personnel += ordinary_hours * float(spec['ordinary_cost_per_hour']) * len(self.workers[key])
            group_overtime = 0.0
            for worker in self.workers[key]:
                exit_time = worker.exit_time if worker.exit_time is not None else worker.latest_end
                # Horas extra por trabajador: lo que pasó del cierre, redondeado hacia arriba en horas.
                overtime = math.ceil(max(0.0, exit_time - self.close_time) / 60.0)
                group_overtime += overtime
                personnel += overtime * float(spec['overtime_cost_per_hour'])
            overtime_by_group[key] = group_overtime
        overtime_hours_total = sum(overtime_by_group.values())
        # Insumos: litros de agua y toallas entregadas.
        supplies = self.total_water_delivered * float(self.config['supplies']['water_cost_per_liter']) + self.total_towels_delivered * float(self.config['supplies']['towel_cost'])
        # Uso de máquinas: minutos de uso * costo por minuto.
        machine_use = sum((unit.busy_time * float(self.config['machines'][unit.machine_type]['use_cost_per_minute']) for unit in units))
        # Fallas: costo de reparación + minutos fuera de servicio * costo por minuto.
        failures = sum((unit.failure_count * float(self.config['machines'][unit.machine_type]['repair_cost']) + unit.downtime * float(self.config['machines'][unit.machine_type]['downtime_cost_per_minute']) for unit in units))
        # Rechazos y experiencia (insatisfacción * costo, según perfil).
        rejection = sum((float(self.config['profiles'][u.profile]['rejection_cost']) for u in self.rejected))
        experience = sum((u.dissatisfaction * float(self.config['profiles'][u.profile]['dissatisfaction_cost']) for u in self.users))
        total = personnel + supplies + machine_use + failures + rejection + experience
        return {'cost_personnel': personnel, 'cost_supplies': supplies, 'cost_machine_use': machine_use, 'cost_failures': failures, 'cost_rejection': rejection, 'cost_experience': experience, 'total_cost': total, 'cost_per_admitted': total / len(self.users) if self.users else math.nan, 'overtime_receptionists_hours': overtime_by_group['receptionists'], 'overtime_trainers_hours': overtime_by_group['trainers'], 'overtime_technicians_hours': overtime_by_group['technicians'], 'overtime_staff_hours': overtime_hours_total}
