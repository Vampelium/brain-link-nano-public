"""Validate checkpoint metadata before constructing a usable neural state."""
import math
import numpy as np


def integer(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f'invalid checkpoint integer: {name}')


def number(value, name, minimum=None, maximum=None):
    if (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
            or (minimum is not None and value < minimum) or (maximum is not None and value > maximum)):
        raise ValueError(f'invalid checkpoint number: {name}')


def bounded_list(value, name, limit):
    if not isinstance(value, list) or len(value) > limit: raise ValueError(f'invalid checkpoint list: {name}')


def validate_metadata(state, config, edges):
    c = config
    for key in ('seed', 'age', 'cycle_age', 'delay_cursor', 'memory_recurrence'):
        integer(state[key], key)
    if state['delay_cursor'] > c.max_delay: raise ValueError('invalid delay cursor')
    channels = {'reward', 'novelty', 'arousal', 'stress', 'curiosity', 'confidence', 'fatigue'}
    body = {'energy', 'fatigue', 'stress', 'reward', 'novelty', 'social_drive', 'danger', 'curiosity', 'confidence'}
    for key, names in (('modulators', channels), ('internal_state', body)):
        if not isinstance(state[key], dict) or set(state[key]) != names: raise ValueError(f'invalid {key}')
        for name, value in state[key].items(): number(value, name, -1 if name == 'reward' else 0, 1)
    if not isinstance(state['events'], dict) or set(state['events']) not in ({'created','pruned','strengthened','weakened'}, {'created','pruned','strengthened','weakened','replaced'}):
        raise ValueError('invalid plasticity counters')
    for key, value in state['events'].items(): integer(value, key)
    integer(state.get('structural_age',0),'structural age')
    number(state.get('inhibitory_gain',1.),'inhibitory gain',.25,4)
    for name in ('delivered_excitation','delivered_inhibition'): number(state.get(name,0.),name,0)
    candidates = state.get('connection_candidates',{})
    if not isinstance(candidates,dict) or len(candidates)>c.growth_candidates*c.trace_limit: raise ValueError('candidate evidence exceeds limit')
    for key,r in candidates.items():
        try: source,target=map(int,key.split(':'))
        except (ValueError,AttributeError): raise ValueError('invalid candidate pair')
        if not 0<=source<c.neurons or not 0<=target<c.neurons or source==target: raise ValueError('invalid candidate index')
        integer(r['samples'],'candidate samples',1); integer(r['seen'],'candidate observation')
        if r['seen']>state.get('structural_age',0): raise ValueError('invalid candidate clock')
        number(r['score'],'candidate coactivity',0,1)
    bounded_list(state['populations'], 'populations', c.populations)
    if len(state['populations']) != c.populations: raise ValueError('missing population metadata')
    for record in state['populations']:
        if not isinstance(record['label'], str) or not isinstance(record['local_state'], dict):
            raise ValueError('invalid population metadata')
    actions = state['actions']
    if not isinstance(actions, dict) or len(actions) > c.neurons//4: raise ValueError('invalid output bindings')
    used = set()
    for name, indices in actions.items():
        if not isinstance(name, str) or not name: raise ValueError('invalid action name')
        bounded_list(indices, 'output indices', c.neurons)
        if not indices: raise ValueError('empty output binding')
        for index in indices:
            integer(index, 'output index')
            if index >= c.neurons or index in used: raise ValueError('invalid/overlapping output index')
            used.add(index)
    if state['last_action'] is not None and state['last_action'] not in actions: raise ValueError('invalid last action')
    for key in ('action_scores', 'action_counts'):
        if not isinstance(state[key], dict) or not set(state[key]).issubset(actions): raise ValueError(f'invalid {key}')
    for key, value in state['action_scores'].items(): number(value, key, 0, 1)
    for key, value in state['action_counts'].items(): integer(value, key)
    bounded_list(state['action_eligibility'], 'action eligibility', edges)
    if len(state['action_eligibility']) != edges: raise ValueError('action eligibility dimension mismatch')
    for value in state['action_eligibility']: number(value, 'action eligibility', 0, 1)
    for key in ('reward_history', 'activity_history', 'prediction_errors', 'traces'):
        bounded_list(state[key], key, c.trace_limit)
    for value in state['reward_history']: number(value, 'reward history')
    for vector in state['activity_history']:
        if not isinstance(vector, list) or len(vector) != c.populations: raise ValueError('invalid activity history')
        for value in vector: number(value, 'population activity', 0, 1)
    for record in state['prediction_errors']:
        number(record['sensory_error'], 'sensory error', 0, 1)
        number(record['reward_error'], 'reward error')
    for trace in state['traces']:
        bounded_list(trace['indices'], 'trace indices', c.neurons)
        if len(trace['indices']) != len(trace['values']) or len(set(trace['indices'])) != len(trace['indices']):
            raise ValueError('invalid trace dimensions')
        for index in trace['indices']:
            integer(index, 'trace index')
            if index >= c.neurons: raise ValueError('trace index out of range')
        for value in trace['values']: number(value, 'trace activity', 0, 1)
        number(trace['reward'], 'trace reward')
        integer(trace['age'], 'trace age')
        if trace['age'] > state['age'] or not isinstance(trace['category'], str): raise ValueError('invalid trace metadata')
    records = state['category_statistics']
    if not isinstance(records, dict) or len(records) > 32: raise ValueError('category history exceeds limit')
    for name, record in records.items():
        if not isinstance(name, str): raise ValueError('invalid category name')
        integer(record['count'], 'category count', 1)
        for key in ('sum', 'square', 'reward_sum'):
            if not isinstance(record[key], list) or len(record[key]) != c.populations: raise ValueError('invalid category statistics')
            for value in record[key]: number(value, 'category statistic')
        if 'active_count' in record:
            integer(record['binned_count'], 'binned category count')
            if len(record['active_count']) != c.populations: raise ValueError('invalid binned category statistics')
            for value in record['active_count']:
                integer(value, 'active category count')
                if value > record['binned_count']: raise ValueError('active category count exceeds samples')
    development = state['development']
    integer(development['stage'], 'development stage')
    if development['stage'] > 6 or not isinstance(development['evidence'], dict) or not isinstance(development['milestones'], dict):
        raise ValueError('invalid developmental state')
    for record in development['milestones'].values():
        number(record['score'], 'milestone score', 0, 1)
        integer(record['samples'], 'milestone samples')
    baselines = state.get('retention_baselines', {})
    if not isinstance(baselines, dict) or len(baselines) > c.trace_limit: raise ValueError('invalid retention baselines')
    for value in baselines.values(): number(value, 'retention baseline', 0, 1+1e-12)
    retention = state.get('retention_metrics', {'samples': 0, 'mean_similarity': 0., 'lost_fraction': 0.})
    integer(retention['samples'], 'retention samples')
    if retention['samples'] > c.trace_limit: raise ValueError('invalid retention sample count')
    number(retention['mean_similarity'], 'retention similarity', 0, 1+1e-12)
    number(retention['lost_fraction'], 'lost fraction', 0, 1)


def reject_constant(value):
    raise ValueError(f'nonfinite checkpoint metadata: {value}')
