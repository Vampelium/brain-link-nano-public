"""Measured population differences; labels never become cognitive services."""
import math
import numpy as np


def population_activity(f):
    return np.bincount(f.population_ids, weights=f.activation, minlength=f.config.populations) / f.population_sizes


def record_category(f, category):
    category = str(category)[:100]
    if category not in f.category_statistics:
        if len(f.category_statistics) >= 32: f.category_statistics.pop(next(iter(f.category_statistics)))
        f.category_statistics[category] = {'count': 0, 'sum': [0.] * f.config.populations,
                                           'square': [0.] * f.config.populations,
                                           'reward_sum': [0.] * f.config.populations}
    record = f.category_statistics[category]
    activity = population_activity(f)
    record['count'] += 1
    if 'active_count' not in record:
        record['active_count'] = [0] * f.config.populations
        record['binned_count'] = 0
    record['binned_count'] += 1
    record['active_count'] = (np.asarray(record['active_count']) + (activity > f.config.target_activity)).tolist()
    record['sum'] = (np.asarray(record['sum']) + activity).tolist()
    record['square'] = (np.asarray(record['square']) + activity**2).tolist()
    record['reward_sum'] = (np.asarray(record['reward_sum']) + activity*f.neuromodulators['reward']).tolist()


def specialization(f):
    records = [(category, record) for category, record in f.category_statistics.items() if record['count'] >= 10]
    reports = []
    if len(records) < 2: return reports
    for population in range(f.config.populations):
        for category, record in records:
            mean = record['sum'][population] / record['count']
            other = sum(r['sum'][population] for name, r in records if name != category)
            count = sum(r['count'] for name, r in records if name != category)
            baseline = other / max(1, count)
            variance = max(0, record['square'][population]/record['count'] - mean**2)
            se = math.sqrt(variance / record['count'])
            if mean - baseline > max(.05, 2*se):
                reports.append({'population': population, 'category': category, 'samples': record['count'],
                                'mean_activity': mean, 'other_mean': baseline, 'standard_error': se,
                                'observation': f'Population {population} activates preferentially during {category} observations.'})
    return reports


def diagnostics(f):
    c, s = f.config, f.synapses
    activity = population_activity(f)
    proportions = activity / max(float(activity.sum()), 1e-12)
    entropy = float(-np.sum(proportions * np.log2(np.maximum(proportions, 1e-12))))
    weights = np.abs(s.weight)
    type_counts=np.bincount(f.types,minlength=3)
    assemblies=f.detect_assemblies()
    alerts = []
    if not np.isfinite(f.activation).all() or not np.isfinite(weights).all(): alerts.append('nonfinite_state')
    driven=c.cell_model=='rate' or bool(f.drive_history.mean()>.25)
    if f.age > 100 and driven and f.recent_activity.mean() < 1e-7: alerts.append('activity_collapse')
    if f.recent_activity.mean() > .9: alerts.append('runaway_activation')
    if len(weights) and weights.max() > c.max_weight + 1e-10: alerts.append('runaway_plasticity')
    if f.retention_metrics['samples'] and f.retention_metrics['lost_fraction'] >= .5:
        alerts.append('catastrophic_forgetting')
    if len(f.activity_history) >= 20:
        variation = np.std(np.asarray(f.activity_history), axis=0).mean()
        if f.age>1000 and driven and variation < 1e-8: alerts.append('network_stagnation')
        recent=np.asarray(f.activity_history)[-20:]
        totals=recent.sum(axis=1)
        shares=np.divide(recent.max(axis=1),totals,out=np.zeros(len(recent)),where=totals>0)
        winners=np.argmax(recent,axis=1)
        if driven and (shares>.95).all() and len(np.unique(winners))==1: alerts.append('population_domination')
    history = np.asarray(f.activity_history)
    synchrony = 0.
    if len(history) >= 3 and history.shape[1] > 1:
        centered = history - history.mean(axis=0)
        norms = np.sqrt(np.sum(centered**2, axis=0))
        valid = norms > 1e-10
        if np.count_nonzero(valid) > 1:
            z = centered[:, valid] / norms[valid]
            correlations = z.T @ z
            synchrony = float((correlations.sum()-len(correlations))/(len(correlations)*(len(correlations)-1)))
    total_actions = sum(f.action_counts.values())
    action_p = np.array(list(f.action_counts.values()), dtype=float)/max(1, total_actions)
    records = [r for r in f.category_statistics.values() if r.get('binned_count', 0)]
    information = np.zeros(c.populations)
    if records:
        counts = np.asarray([r['binned_count'] for r in records], dtype=float)
        active = np.asarray([r['active_count'] for r in records], dtype=float)
        total = counts.sum()
        for joint in (active/total, (counts[:, None]-active)/total):
            marginal = joint.sum(axis=0)
            denominator = (counts/total)[:, None] * marginal[None, :]
            ratio = np.divide(joint, denominator, out=np.ones_like(joint), where=denominator > 0)
            information += np.sum(joint*np.log2(np.maximum(ratio, 1e-12)), axis=0)
    return {'average_activity': float(f.activation.mean()), 'population_entropy': entropy,
            'average_fan_in':len(s)/c.neurons,'average_fan_out':len(s)/c.neurons,
            'maximum_fan_in':int(np.bincount(s.target,minlength=c.neurons).max()),
            'maximum_fan_out':int(np.bincount(s.source,minlength=c.neurons).max()),
            'cell_type_counts':dict(zip(('excitatory','inhibitory','modulatory'),map(int,type_counts))),
            'excitation_inhibition_ratio':float(type_counts[0]/type_counts[1]) if type_counts[1] else None,
            'delivered_excitation':f.delivered_excitation,'delivered_inhibition':f.delivered_inhibition,
            'inhibitory_gain':f.inhibitory_gain,'mean_firing_rate':float(f.firing_rate.mean()),
            'active_cells':int(np.count_nonzero(f.activation>c.activity_threshold)),
            'active_assemblies':sum(r['activation']>c.activity_threshold for r in assemblies),
            'assemblies':assemblies,'propagation':f.propagation_metrics.copy(),
            'population_synchrony': synchrony, 'sparsity': 1-len(s)/(c.neurons*(c.neurons-1)),
            'category_mutual_information': information.tolist(),
            'weight_distribution': {'min': float(weights.min()) if len(weights) else 0.,
                                    'max': float(weights.max()) if len(weights) else 0.,
                                    'mean': float(weights.mean()) if len(weights) else 0.},
            'plasticity_events': f.events.copy(), 'memory_recurrence': f.memory_recurrence,
            'action_diversity': float(-np.sum(action_p*np.log2(np.maximum(action_p, 1e-12)))),
            'reward_trend': float(np.mean(f.reward_history)) if f.reward_history else 0.,
            'prediction_error': dict(f.prediction_errors[-1]) if f.prediction_errors else None,
            'specialization': specialization(f), 'alerts': alerts, 'development': f.development.copy(),
            'retention': f.retention_metrics.copy()}


def graph_view(f, limit=200):
    if not isinstance(limit, int) or limit < 0: raise ValueError('graph limit must be a nonnegative integer')
    limit = min(limit, 2000)
    s = f.synapses
    # Prefer currently used pathways in the view; limit response size independently of graph size.
    indices = np.argsort(-s.usage, kind='stable')[:limit]
    return {'populations': f.snapshot()['populations'],
            'edges': [{'source': int(s.source[i]), 'target': int(s.target[i]),
                       'weight': float(s.weight[i]), 'usage': float(s.usage[i]), 'age': int(s.age[i])}
                      for i in indices], 'total_edges': len(s), 'truncated': len(s) > limit}
