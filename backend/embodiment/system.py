"""Bounded, deterministic computational body. Cycles model ordering, not ms."""
import copy
import math
import random
from collections import deque
from backend.embodiment.anatomy import canonical, tissues, PARENTS
from backend.embodiment.reproduction import reproductive_snapshot
from backend.physiology.endocrine import clamp

DEFAULT_CONFIG = {
    'body': {'biological_sex': 'female', 'age_group': 'adult', 'neural_cycles': 8,
             'max_events': 256, 'max_signals': 256, 'max_injuries': 64,
             'max_samples': 128, 'slow_interval': 10},
    'reproductive_system': {'enabled': True, 'cycle_simulation': True},
    'nervous_system': {'interoception': True, 'nociception': True, 'noise': .015},
    'endocrine': {'enabled': True}, 'immune_system': {'enabled': True},
    'injury_simulation': {'enabled': True},
}
MECHANISMS = ('blunt', 'cut', 'burn', 'strain', 'inflammation', 'pressure', 'temperature', 'fatigue')
JOINTS = ('head', 'torso', 'left_arm', 'right_arm', 'left_hand', 'right_hand', 'left_leg', 'right_leg', 'left_foot', 'right_foot')
MODALITIES = ('pain', 'heartbeat', 'breathing', 'hunger', 'thirst', 'bladder', 'fatigue', 'temperature',
              'nausea', 'strain', 'inflammation', 'organ', 'pelvic', 'hormonal', 'proprioception')

def finite(value, low=0, high=1):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError('invalid bounded body value')
    return value

def tuples(value):
    return tuple(tuples(v) for v in value) if isinstance(value, (tuple, list)) else value

class EmbodiedSystem:
    VERSION = 1
    def __init__(self, physiology, config=None, seed=1, saved=None):
        self.physiology = physiology
        self.config = copy.deepcopy(DEFAULT_CONFIG)
        for section in self.config: self.config[section].update((config or {}).get(section, {}))
        for values in self.config.values():
            for key, value in values.items():
                if key in ('enabled', 'interoception', 'nociception', 'cycle_simulation') and not isinstance(value, bool):
                    raise ValueError('body feature flags must be boolean')
        for key in ('neural_cycles', 'max_events', 'max_signals', 'max_injuries', 'max_samples', 'slow_interval'):
            value = self.config['body'][key]
            if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 4096: raise ValueError('invalid body scheduler limit')
        finite(self.config['nervous_system']['noise'], 0, .2)
        if self.config['body']['biological_sex'] != 'female' or self.config['body']['age_group'] != 'adult':
            raise ValueError('currently supported body profile is adult female')
        self.rng = random.Random(seed)
        self.tick = self.cycle = self.sequence = 0
        self.regions = tissues()
        self.injuries, self.queue, self.delivered = [], [], []
        self.events = deque(maxlen=self.config['body']['max_events'])
        self.hormone_history = deque(maxlen=self.config['body']['max_samples'])
        self.hydration, self.energy, self.fatigue = .85, .85, .12
        self.bladder, self.thirst, self.sleep_debt = .15, .15, 0.
        self.stress = {'threat': 0., 'hpa': 0., 'adrenaline': 0., 'cortisol': 0., 'long_term_load': 0.}
        self.autonomic = {'sympathetic': .1, 'parasympathetic': .7, 'arousal': .15}
        self.vitals = {'heart_rate': 72., 'respiratory_rate': 14., 'temperature': 36.8, 'systolic': 118., 'diastolic': 76., 'oxygenation': .98}
        self.immune = {'enabled': self.config['immune_system']['enabled'], 'activity': .1 if self.config['immune_system']['enabled'] else 0., 'recovery': .8 if self.config['immune_system']['enabled'] else 0.}
        self.muscles = {'activation': {key: 0. for key in JOINTS}, 'load': 0., 'tension': .1}
        self.posture = {'joints': {key: 0. for key in JOINTS}, 'balance': 1., 'position': None, 'last_action': None}
        self.counts = {'neural': 0, 'cardiovascular': 0, 'slow': 0, 'motor': 0, 'dropped_signals': 0, 'merged_contacts': 0}
        self.summary = {'contacts': 0, 'healed': 0, 'motor_intents': 0, 'sleep_ticks': 0}
        self.physiology.reproductive_enabled = self.config['reproductive_system']['enabled']
        self.physiology.endocrine_enabled = self.config['endocrine']['enabled']
        self.physiology.nociception_enabled = self.config['nervous_system']['nociception']
        self.physiology.interoception_enabled = self.config['nervous_system']['interoception']
        if saved is None and not all((self.physiology.reproductive_enabled, self.physiology.endocrine_enabled, self.physiology.nociception_enabled)):
            if not self.physiology.endocrine_enabled:
                self.physiology.endocrine.values = {name: 0. for name in self.physiology.endocrine.values}
            self.physiology.refresh_body(immediate=True)
        if saved is not None:
            try: self._restore(saved)
            except (KeyError, TypeError, IndexError, AttributeError, OverflowError) as error:
                raise ValueError('invalid body checkpoint') from error

    def _event(self, kind, region='body', parents=(), before=None, after=None, source='body', target='brain', explanation=''):
        self.sequence += 1
        event = {'id': f'b{self.sequence}', 'parents': list(parents), 'tick': self.tick, 'cycle': self.cycle,
                 'kind': kind, 'region': region, 'source': source, 'target': target,
                 'before': before, 'after': after, 'explanation': explanation}
        self.events.append(event)
        return event

    def _schedule(self, region, modality, strength, parent):
        if len(self.queue) >= self.config['body']['max_signals']:
            self.counts['dropped_signals'] += 1; return
        noise = self.config['nervous_system']['noise']
        self.queue.append({'origin': region, 'modality': modality, 'strength': clamp(strength + self.rng.uniform(-noise, noise)),
                           'uncertainty': noise, 'attention': clamp(.5 + strength * .5),
                           'pathway': ['peripheral_nerve', 'spinal_cord', 'brainstem', 'thalamus', 'sensory_fabric'],
                           'stage': 0, 'scheduled_cycle': self.cycle + 1, 'created_cycle': self.cycle,
                           'causal_id': parent, 'provenance': 'tissue/receptor state'})

    def contact(self, region, mechanism, severity):
        region = canonical(region)
        if mechanism not in MECHANISMS: raise ValueError('unknown injury mechanism')
        finite(severity)
        if not self.config['injury_simulation']['enabled'] or severity == 0: return None
        tissue = self.regions[region]
        before = tissue['integrity']; damage = severity * .4
        tissue.update(integrity=clamp(before - damage), inflammation=clamp(tissue['inflammation'] + severity * .3),
                      swelling=clamp(tissue['swelling'] + severity * .2), nociception=max(tissue['nociception'], severity),
                      pain=severity if self.config['nervous_system']['nociception'] else 0., last_update_tick=self.tick)
        event = self._event('contact', region, before=before, after=tissue['integrity'], source='world', target='tissue', explanation=mechanism)
        injury = next((i for i in self.injuries if i['region'] == region and i['type'] == mechanism), None)
        if injury is None and len(self.injuries) < self.config['body']['max_injuries']:
            self.injuries.append({'id': event['id'], 'region': region, 'type': mechanism, 'severity': severity,
                      'tissue_damage': damage, 'bleeding': severity * .2 if mechanism == 'cut' else 0.,
                      'inflammation': tissue['inflammation'], 'swelling': tissue['swelling'], 'nociception': severity,
                      'healing_progress': 0., 'created_tick': self.tick})
        elif injury is not None:
            injury.update(severity=max(injury['severity'], severity), tissue_damage=clamp(injury['tissue_damage'] + damage),
                          nociception=max(injury['nociception'], severity), healing_progress=0.)
            self.counts['merged_contacts'] += 1
        self.summary['contacts'] += 1
        if self.config['nervous_system']['nociception']: self._schedule(region, 'pain', severity, event['id'])
        return event

    def threat(self, strength, parents=()):
        finite(strength); before = self.stress['threat']
        self.stress['threat'] = max(before, strength)
        return self._event('threat_appraisal', 'brain', parents, before, self.stress['threat'], 'sensory', 'autonomic', 'observed threat appraisal')

    def _signals(self):
        result = []
        for _ in range(self.config['body']['neural_cycles']):
            self.cycle += 1; pending = []
            for signal in self.queue:
                if signal['scheduled_cycle'] > self.cycle: pending.append(signal); continue
                destination = signal['pathway'][signal['stage']]
                self.regions[signal['origin']]['nerve_activity'] = signal['strength']
                destination_region = {'peripheral_nerve': 'peripheral_nerves', 'spinal_cord': 'spinal_cord',
                                      'brainstem': 'brainstem', 'thalamus': 'brain', 'sensory_fabric': 'brain'}[destination]
                self.regions[destination_region]['nerve_activity'] = max(self.regions[destination_region]['nerve_activity'], signal['strength'])
                event = self._event('signal_delivered', signal['origin'], [signal['causal_id']],
                                    source=signal['pathway'][max(0, signal['stage'] - 1)], target=destination,
                                    after=signal['strength'], explanation=signal['modality'])
                signal['causal_id'] = event['id']
                if destination == 'spinal_cord' and signal['modality'] == 'pain' and signal['strength'] > .55 and signal['origin'] in JOINTS:
                    joint = signal['origin']; before = self.posture['joints'][joint]
                    self.posture['joints'][joint] = clamp(before + .25 * signal['strength'])
                    self._event('spinal_reflex', joint, [event['id']], before, self.posture['joints'][joint], 'spinal_cord', 'muscle', 'withdrawal from nociceptive contact')
                signal['stage'] += 1
                if signal['stage'] == len(signal['pathway']):
                    signal.update(delivered_cycle=self.cycle, latency_cycles=self.cycle - signal['created_cycle'])
                    result.append(copy.deepcopy(signal))
                    if signal['modality'] == 'pain': self.threat(signal['strength'], [event['id']])
                else: signal['scheduled_cycle'] = self.cycle + 1; pending.append(signal)
            self.queue = pending; self.counts['neural'] += 1
        self.delivered = result[-self.config['body']['max_signals']:]
        return self.delivered

    def _interoception(self):
        if not self.config['nervous_system']['interoception']: return
        signals = [('heart', 'heartbeat', (self.vitals['heart_rate'] - 50) / 130),
                   ('left_lung', 'breathing', self.vitals['respiratory_rate'] / 40),
                   ('stomach', 'hunger', self.physiology.hunger), ('mouth', 'thirst', self.thirst),
                   ('bladder', 'bladder', self.bladder), ('skeletal_muscles', 'fatigue', self.fatigue),
                   ('skin', 'temperature', abs(self.vitals['temperature'] - 36.8) / 3),
                   ('stomach', 'nausea', self.regions['stomach']['inflammation']),
                   ('skeletal_muscles', 'strain', self.muscles['load']),
                   ('immune_tissue', 'inflammation', self.immune['activity']),
                   ('kidneys', 'organ', 1 - self.regions['kidneys']['integrity'])]
        if self.config['reproductive_system']['enabled']:
            signals += [('uterus', 'pelvic', self.physiology.symptoms['pain']),
                        ('endocrine_glands', 'hormonal', self.physiology.endocrine.values['estradiol'])]
        for region, modality, strength in signals:
            if strength < .03: continue
            event = self._event('interoceptor', region, after=clamp(strength), target='peripheral_nerve', explanation=modality)
            self._schedule(region, modality, strength, event['id'])

    def _nociception(self):
        if not self.config['nervous_system']['nociception']: return
        for region, tissue in self.regions.items():
            if tissue['nociception'] <= .03: continue
            parents = [i['id'] for i in self.injuries if i['region'] == region]
            event = self._event('nociceptor', region, parents, after=tissue['nociception'],
                                source='tissue', target='peripheral_nerve', explanation='ongoing tissue nociception')
            self._schedule(region, 'pain', tissue['nociception'], event['id'])

    def _fast_state(self, sleeping):
        pain = max(r['nociception'] for r in self.regions.values()) if self.config['nervous_system']['nociception'] else 0.
        before = copy.deepcopy(self.vitals)
        stress = self.stress; stress['threat'] = clamp(stress['threat'] * (.85 if sleeping else .94))
        sympathetic = clamp(.1 + .65 * stress['threat'] + .2 * pain + .15 * self.muscles['load'])
        self.autonomic.update(sympathetic=sympathetic, parasympathetic=clamp(.8 - .6 * sympathetic + (.15 if sleeping else 0)),
                              arousal=clamp(.15 + .75 * sympathetic - .1 * self.fatigue))
        if self.config['endocrine']['enabled']: stress['adrenaline'] = clamp(stress['adrenaline'] + .45 * (sympathetic - stress['adrenaline']))
        self.vitals.update(heart_rate=60 + 60 * sympathetic + 20 * self.muscles['load'], respiratory_rate=12 + 15 * sympathetic + 5 * self.muscles['load'],
                           systolic=110 + 35 * sympathetic, diastolic=70 + 20 * sympathetic,
                           temperature=36.7 + self.physiology.symptoms['temperature_delta'] + .25 * self.immune['activity'],
                           oxygenation=clamp(.98 - .1 * (1 - self.regions['left_lung']['integrity'])))
        if abs(before['heart_rate'] - self.vitals['heart_rate']) > .5:
            parents = [e['id'] for e in list(self.events)[-32:] if e['kind'] == 'threat_appraisal'][-1:]
            self._event('vital_response', 'heart', parents, before, copy.deepcopy(self.vitals), 'autonomic', 'heart', 'sympathetic and muscle-load response')
        self.muscles['tension'] = sympathetic; self.muscles['load'] *= .8
        for region in self.regions.values():
            region.update(nerve_activity=region['nerve_activity'] * .75,
                          perfusion=clamp(.8 - .1 * sympathetic - .3 * (1 - region['integrity'])),
                          pain=clamp(region['nociception'] * (1 + .2 * stress['threat'])) if self.config['nervous_system']['nociception'] else 0.,
                          temperature=self.vitals['temperature'] + region['inflammation'] * .4, last_update_tick=self.tick)
            region['oxygenation'] = clamp(self.vitals['oxygenation'] * region['perfusion'] / .8)
        if self.config['reproductive_system']['enabled']:
            self.regions['uterus']['pain'] = max(self.regions['uterus']['pain'], self.physiology.symptoms['pain'])
            self.regions['breasts']['pain'] = max(self.regions['breasts']['pain'], self.physiology.symptoms['breast_tenderness'])
        self.counts['cardiovascular'] += 1

    def _slow_state(self, sleeping):
        stress = self.stress
        if self.config['endocrine']['enabled']:
            stress['hpa'] = clamp(stress['hpa'] + .15 * (stress['threat'] - stress['hpa']))
            stress['cortisol'] = clamp(stress['cortisol'] + .12 * (stress['hpa'] - stress['cortisol']))
        stress['long_term_load'] = clamp(stress['long_term_load'] + .02 * (stress['cortisol'] - stress['long_term_load']))
        self.sleep_debt = clamp(self.sleep_debt + (-.03 if sleeping else .002 + .006 * stress['long_term_load']))
        if self.immune['enabled']:
            self.immune.update(activity=clamp(.1 + .6 * max(r['inflammation'] for r in self.regions.values())),
                               recovery=clamp(.8 + (.15 if sleeping else 0) - .4 * stress['cortisol']))
            rate = .02 * self.immune['recovery']
            for region in self.regions.values():
                region['integrity'] = clamp(region['integrity'] + rate)
                for key in ('inflammation', 'swelling'): region[key] *= 1 - rate * 2
                region['nociception'] *= 1 - rate * 3
            for injury in self.injuries:
                injury['tissue_damage'] = clamp(injury['tissue_damage'] - rate)
                injury['healing_progress'] = clamp(injury['healing_progress'] + rate)
                for key in ('bleeding', 'inflammation', 'swelling', 'nociception'): injury[key] *= 1 - rate * 3
            old = len(self.injuries)
            self.injuries = [i for i in self.injuries if i['tissue_damage'] > 0 or i['nociception'] > .03]
            self.summary['healed'] += old - len(self.injuries)
        self.counts['slow'] += 1

    def advance(self, tick, sleeping=False):
        if isinstance(tick, bool) or not isinstance(tick, int) or tick != self.tick + 1: raise ValueError('body ticks must advance consecutively')
        self.tick = tick
        self.physiology.tick(endocrine_enabled=self.config['endocrine']['enabled'],
                             cycle_enabled=self.config['reproductive_system']['enabled'] and self.config['reproductive_system']['cycle_simulation'])
        if self.config['endocrine']['enabled']:
            for name in ('estradiol', 'progesterone'):
                self.physiology.endocrine.values[name] *= 1 - .002 * self.stress['long_term_load']
        if sleeping:
            self.summary['sleep_ticks'] += 1; self.physiology.sleep_pressure = clamp(self.physiology.sleep_pressure - .01); self.energy = clamp(self.energy + .01)
        else: self.energy = clamp(self.energy - .0005 + (.0008 if self.muscles['load'] < .05 else 0))
        self.hydration = clamp(self.hydration - .0001); self.thirst = 1 - self.hydration; self.bladder = clamp(self.bladder + .0002)
        self.fatigue = clamp(.6 * self.physiology.symptoms['fatigue'] + .3 * (1 - self.energy) + .1 * self.sleep_debt)
        self._nociception(); self._interoception(); signals = self._signals(); self._fast_state(sleeping)
        if tick % self.config['body']['slow_interval'] == 0:
            self._slow_state(sleeping)
            if self.config['endocrine']['enabled']:
                sample = {'tick': tick, 'cycle_day': self.physiology.clock.day, **self.physiology.endocrine.snapshot(), 'cortisol': self.stress['cortisol'], 'adrenaline': self.stress['adrenaline']}
                self.hormone_history.append(sample)
                self._event('hormone_update', 'endocrine_glands', after=copy.deepcopy(sample), target='body', explanation='hourly endocrine and slow HPA sample')
        return copy.deepcopy(signals)

    def motor(self, action, environment):
        WORLD_ACTIONS = ('move_up', 'move_down', 'move_left', 'move_right', 'rest',
                         'inspect', 'interact', 'avoid', 'socialize', 'sex', 'self_care')
        if action not in WORLD_ACTIONS: raise ValueError('unknown motor action')
        intent = self._event('motor_intent', source='brain', target='spinal_cord', after=action, explanation='selected legal action')
        nerve = self._event('motor_nerve', parents=[intent['id']], source='spinal_cord', target='skeletal_muscles', after=action)
        moving = action.startswith('move_') or action == 'avoid'
        capacity = clamp((1 - .55 * self.fatigue) * self.posture['balance'] * min(self.regions['left_leg']['integrity'], self.regions['right_leg']['integrity']))
        effort = .4 if moving else .12 if action == 'interact' else 0.
        for joint in JOINTS:
            value = effort * capacity if joint in ('left_leg', 'right_leg', 'left_foot', 'right_foot', 'torso') else effort * .3
            self.muscles['activation'][joint] = value; self.posture['joints'][joint] = clamp(self.posture['joints'][joint] * .7 + value)
        self.muscles['load'] = clamp(self.muscles['load'] + effort); self.energy = clamp(self.energy - effort * .01)
        executed = action if not moving or capacity >= .2 else 'rest'
        reward = environment.act(executed)
        self.posture['position'] = copy.deepcopy(environment.state().get('agent'))
        self.posture['last_action'] = executed
        event = self._event('muscle_execution', 'skeletal_muscles', [nerve['id']], after={'action': executed, 'capacity': capacity}, source='muscle', target='world', explanation='capacity-limited motor execution')
        self._schedule('skeletal_muscles', 'proprioception', effort * capacity, event['id'])
        if executed == 'rest':
            self.energy = clamp(self.energy + .025); self.hydration = clamp(self.hydration + .002); self.bladder = clamp(self.bladder - .05)
        self.counts['motor'] += 1; self.summary['motor_intents'] += 1
        return reward

    def outcome(self, outcome):
        finite(outcome.get('reward', 0), -1, 1)
        contact = outcome.get('contact')
        injury = self.contact(contact['region'], contact['mechanism'], contact['severity']) if contact else None
        if outcome.get('reward', 0) < 0: self.threat(clamp(abs(outcome['reward'])))
        if outcome.get('action') == 'interact' and outcome.get('reward', 0) > 0:
            self.energy = clamp(self.energy + outcome['reward'] * .05); self.hydration = clamp(self.hydration + outcome['reward'] * .025)
        return max(-1., min(1., outcome.get('reward', 0) - (contact['severity'] * .75 if injury else 0)))

    def memory_context(self):
        return {**self.physiology.memory_context(), 'embodied': {'pain': self.snapshot()['pain'], 'stress': copy.deepcopy(self.stress),
                'posture': copy.deepcopy(self.posture), 'causal_ids': [e['id'] for e in self.events if e['tick'] == self.tick][-24:]}}

    def record_memory(self, memory):
        return self._event('memory_encoded', parents=[e['id'] for e in self.events if e['tick'] == self.tick][-24:],
                           source='hippocampus_adapter', target='episodic_storage',
                           after={key: memory[key] for key in ('observation', 'action', 'reward')},
                           explanation='bodily context stored with actual episode')

    def trace(self, region):
        region = canonical(region); events = [copy.deepcopy(e) for e in self.events if e['region'] == region]
        return {'region': region, 'events': events, 'evidence': bool(events), 'note': 'retained events; older causal parents may be outside rolling window'}

    def explain(self, state):
        groups = {'stress': ('threat_appraisal', 'vital_response'), 'pain': ('contact', 'signal_delivered', 'spinal_reflex'),
                  'movement': ('motor_intent', 'motor_nerve', 'muscle_execution'), 'injury': ('contact',), 'hormones': ('hormone_update',), 'reproductive': ('hormone_update',)}
        if state not in groups: raise ValueError('unknown explainable state')
        events = [copy.deepcopy(e) for e in self.events if e['kind'] in groups[state]][-32:]
        return {'state': state, 'evidence': bool(events), 'events': events, 'explanation': 'recorded changes and causal parents' if events else 'No retained causal evidence for this state.'}

    def snapshot(self):
        pain = max(r['pain'] for r in self.regions.values()); locations = [key for key, r in self.regions.items() if r['pain'] > .05]
        experience = [{'sensation': label, 'strength': value} for label, value in [('hunger', self.physiology.hunger), ('thirst', self.thirst), ('fatigue', self.fatigue), ('pain', pain), ('stress', self.stress['threat'])] if value > .2]
        return copy.deepcopy({'version': self.VERSION, 'tick': self.tick, 'age': self.tick / self.physiology.ticks_per_day,
                'profile': {'biological_sex': 'female', 'age_group': 'adult', 'id': 'adult_female_v1'},
                'vitals': self.vitals, 'autonomic': self.autonomic, 'stress': self.stress,
                'metabolism': {'energy': self.energy, 'hydration': self.hydration, 'hunger': self.physiology.hunger, 'thirst': self.thirst,
                               'fatigue': self.fatigue, 'sleep_pressure': self.physiology.sleep_pressure, 'sleep_debt': self.sleep_debt, 'digestion': self.autonomic['parasympathetic']},
                'immune': self.immune, 'temperature': {'core': self.vitals['temperature']}, 'sensory': {'bladder_fullness': self.bladder, 'perceived_signals': self.delivered},
                'pain': {'intensity': pain, 'locations': locations}, 'injuries': self.injuries, 'muscles': self.muscles, 'posture': self.posture,
                'reproductive': reproductive_snapshot(self.physiology, self.hydration, self.regions, self.config['reproductive_system']['enabled']),
                'endocrine': {'enabled': self.config['endocrine']['enabled'], 'hormones': self.physiology.endocrine.snapshot(), 'adrenaline': self.stress['adrenaline'], 'cortisol': self.stress['cortisol'], 'history': list(self.hormone_history)},
                'internal_experience': experience, 'regions': self.regions,
                'nervous': {'cycle': self.cycle, 'queue': self.queue, 'delivered': self.delivered, 'latency_unit': 'model neural cycles', 'enabled': self.config['nervous_system']},
                'events': list(self.events), 'diagnostics': self.counts, 'history_summary': self.summary})

    def saved_state(self):
        fields = ('tick', 'cycle', 'sequence', 'config', 'regions', 'injuries', 'queue', 'delivered', 'hydration', 'energy', 'fatigue', 'bladder', 'thirst', 'sleep_debt', 'stress', 'autonomic', 'vitals', 'immune', 'muscles', 'posture', 'counts', 'summary')
        return copy.deepcopy({'version': self.VERSION, **{key: getattr(self, key) for key in fields}, 'events': list(self.events),
                              'hormone_history': list(self.hormone_history), 'rng': self.rng.getstate(), 'physiology': self.physiology.saved_state()})

    def _restore(self, saved):
        saved = copy.deepcopy(saved)
        if saved.get('version') != self.VERSION: raise ValueError('unsupported body checkpoint version')
        def numeric_tree(value):
            if isinstance(value, dict):
                for v in value.values(): numeric_tree(v)
            elif isinstance(value, (list, tuple)):
                for v in value: numeric_tree(v)
            elif isinstance(value, float) and not math.isfinite(value): raise ValueError('nonfinite body checkpoint')
        numeric_tree(saved)
        if saved.get('config') != self.config: raise ValueError('body checkpoint configuration mismatch')
        if set(saved.get('regions', {})) != set(PARENTS): raise ValueError('invalid body anatomy')
        for key in ('tick', 'cycle', 'sequence'):
            value = saved.get(key)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0: raise ValueError('invalid body clock')
        for key in ('hydration', 'energy', 'fatigue', 'bladder', 'thirst', 'sleep_debt'): finite(saved[key])
        for key in ('stress', 'autonomic'):
            if set(saved[key]) != set(getattr(self, key)): raise ValueError('invalid body state fields')
            for value in saved[key].values(): finite(value)
        for region, tissue in saved['regions'].items():
            if tissue['id'] != region or tissue['parent'] != PARENTS[region]: raise ValueError('invalid body region reference')
            for key in ('integrity', 'perfusion', 'oxygenation', 'inflammation', 'swelling', 'nociception', 'nerve_activity', 'pain'): finite(tissue[key])
            finite(tissue['temperature'], 20, 50)
        for field, maximum in [('events', 'max_events'), ('queue', 'max_signals'), ('delivered', 'max_signals'), ('injuries', 'max_injuries'), ('hormone_history', 'max_samples')]:
            if not isinstance(saved[field], list) or len(saved[field]) > self.config['body'][maximum]: raise ValueError('body checkpoint capacity exceeded')
        for signal in saved['queue'] + saved['delivered']:
            if canonical(signal['origin']) != signal['origin']: raise ValueError('noncanonical saved signal origin')
            if signal['modality'] not in MODALITIES or not isinstance(signal['provenance'], str): raise ValueError('invalid signal modality/provenance')
            self._validate_causal_id(signal['causal_id'], saved['sequence'])
            finite(signal['strength']); finite(signal['uncertainty'], 0, .2); finite(signal['attention'])
            if not isinstance(signal['pathway'], list) or not 1 <= len(signal['pathway']) <= 8: raise ValueError('invalid body pathway')
            if isinstance(signal['stage'], bool) or not isinstance(signal['stage'], int) or not 0 <= signal['stage'] <= len(signal['pathway']): raise ValueError('invalid signal stage')
            if signal in saved['queue'] and signal['stage'] >= len(signal['pathway']): raise ValueError('completed queued signal')
            for key in ('scheduled_cycle', 'created_cycle'):
                value = signal[key]
                if isinstance(value, bool) or not isinstance(value, int) or value < 0: raise ValueError('invalid signal clock')
            if signal['created_cycle'] > saved['cycle'] or signal['scheduled_cycle'] < signal['created_cycle']:
                raise ValueError('invalid signal chronology')
            if signal['pathway'] != ['peripheral_nerve', 'spinal_cord', 'brainstem', 'thalamus', 'sensory_fabric']:
                raise ValueError('unknown saved neural pathway')
        for signal in saved['queue']:
            if signal['scheduled_cycle'] <= saved['cycle']: raise ValueError('overdue saved signal')
        for signal in saved['delivered']:
            if signal['stage'] != len(signal['pathway']): raise ValueError('incomplete delivered signal')
            for key in ('delivered_cycle', 'latency_cycles'):
                if isinstance(signal[key], bool) or not isinstance(signal[key], int) or signal[key] < 0: raise ValueError('invalid delivered clock')
            if signal['delivered_cycle'] > saved['cycle'] or signal['latency_cycles'] != signal['delivered_cycle'] - signal['created_cycle']:
                raise ValueError('invalid delivery chronology')
        for injury in saved['injuries']:
            if canonical(injury['region']) != injury['region']: raise ValueError('noncanonical injury region')
            if injury['type'] not in MECHANISMS: raise ValueError('invalid saved injury')
            for key in ('severity', 'tissue_damage', 'bleeding', 'inflammation', 'swelling', 'nociception', 'healing_progress'): finite(injury[key])
        test_rng = random.Random(); test_rng.setstate(tuples(saved['rng']))
        event_ids = set()
        for event in saved['events']:
            if canonical(event['region']) != event['region']: raise ValueError('noncanonical event region')
            self._validate_causal_id(event['id'], saved['sequence'])
            if event['id'] in event_ids: raise ValueError('duplicate causal event')
            event_ids.add(event['id'])
            if not isinstance(event['parents'], list): raise ValueError('invalid causal parents')
            for parent in event['parents']: self._validate_causal_id(parent, saved['sequence'])
            for key in ('kind','source','target','explanation'):
                if not isinstance(event[key], str): raise ValueError('invalid event description')
            for key in ('tick','cycle'):
                if isinstance(event[key], bool) or not isinstance(event[key], int) or not 0 <= event[key] <= saved[key]: raise ValueError('invalid event clock')
            event['before']; event['after']
        for key, bounds in {'heart_rate': (30, 250), 'respiratory_rate': (0, 60), 'temperature': (20, 50),
                            'systolic': (50, 250), 'diastolic': (20, 180), 'oxygenation': (0, 1)}.items():
            finite(saved['vitals'][key], *bounds)
        if set(saved['posture']['joints']) != set(JOINTS): raise ValueError('invalid body joints')
        for value in saved['posture']['joints'].values(): finite(value)
        for value in saved['muscles']['activation'].values(): finite(value)
        finite(saved['posture']['balance']); finite(saved['muscles']['load']); finite(saved['muscles']['tension'])
        if saved['posture']['position'] is not None:
            position = saved['posture']['position']
            if not isinstance(position, list) or len(position) != 2 or any(isinstance(v, bool) or not isinstance(v, int) for v in position):
                raise ValueError('invalid body position')
        physiological = saved['physiology']
        for values in (physiological['endocrine'], physiological['symptoms'], physiological['reward']):
            for value in values.values(): finite(value)
        for key in ('libido', 'relief', 'rest_relief', 'sleep_pressure', 'hunger', 'tension'): finite(physiological[key])
        clock = physiological['clock']
        finite(clock['cycle_length'], 21, 35); finite(clock['day'], 1, clock['cycle_length'] + 1)
        if not isinstance(clock['cycle_index'], int) or clock['cycle_index'] < 0: raise ValueError('invalid cycle index')
        from backend.physiology.female_physiology import FemalePhysiologySystem
        restored = FemalePhysiologySystem(ticks_per_day=self.physiology.ticks_per_day, saved=saved['physiology'])
        self.physiology.__dict__.update(restored.__dict__)
        self.physiology.interoception.physiology = self.physiology; self.physiology.reproductive.body = self.physiology
        for key in ('tick', 'cycle', 'sequence', 'regions', 'injuries', 'queue', 'delivered', 'hydration', 'energy', 'fatigue', 'bladder', 'thirst', 'sleep_debt', 'stress', 'autonomic', 'vitals', 'immune', 'muscles', 'posture', 'counts', 'summary'): setattr(self, key, saved[key])
        self.events.extend(saved['events']); self.hormone_history.extend(saved['hormone_history']); self.rng = test_rng

    @staticmethod
    def _validate_causal_id(value, sequence):
        if not isinstance(value, str) or not value.startswith('b') or not value[1:].isdigit() or not 1 <= int(value[1:]) <= sequence:
            raise ValueError('invalid causal reference')
