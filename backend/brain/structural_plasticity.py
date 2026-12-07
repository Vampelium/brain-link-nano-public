"""Bounded activity-correlation proposals and age/usage-based pruning."""
import numpy as np
from backend.brain.plasticity import normalize


def adapt_structure(fabric):
    f, c, s = fabric, fabric.config, fabric.synapses
    f.structural_age += 1
    # Inspection fixtures may add edges directly; real state aligns at every update.
    if len(f.action_eligibility) != len(s):
        f.action_eligibility = np.pad(f.action_eligibility, (0, max(0, len(s)-len(f.action_eligibility))))[:len(s)]
    keep = s.protected | ~((s.age > c.prune_age) & (np.abs(s.weight) < c.prune_weight) & (s.usage < c.prune_usage))
    pruned = int(np.count_nonzero(~keep))
    s.retain(keep)
    f.action_eligibility = f.action_eligibility[keep]
    active = np.flatnonzero((f.activation > c.activity_threshold) & (f.recent_activity > c.activity_threshold))
    created = replaced = rejected = 0
    sampled = set()
    if len(active) > 1:
        for _ in range(c.growth_candidates):
            source, target = map(int, f.rng.choice(active, 2, replace=False))
            sampled.add((source,target))
    # One observation per pair per update; duplicate random proposals are not evidence.
    for source,target in sorted(sampled):
        key = f'{source}:{target}'
        record = f.connection_candidates.setdefault(key,{'samples':0,'score':0.,'seen':f.structural_age})
        record['samples'] += 1
        record['score'] += (float(f.activation[source]*f.activation[target])-record['score'])/record['samples']
        record['seen'] = f.structural_age
    f.connection_candidates = {k:v for k,v in f.connection_candidates.items() if f.structural_age-v['seen'] < c.trace_limit}
    cap = c.growth_candidates*c.trace_limit
    f.connection_candidates = dict(sorted(f.connection_candidates.items(),key=lambda item:(item[1]['seen'],item[0]))[-cap:]) if cap else {}
    allowance = int(c.growth_candidates*f.internal_state['energy'])
    for key,record in sorted(f.connection_candidates.items(),key=lambda item:(-item[1]['score'],item[0])):
        if created >= allowance: break
        if record['samples'] < c.growth_min_samples or record['score'] < c.growth_correlation: continue
        source,target = map(int,key.split(':'))
        if f.activation[source] <= c.activity_threshold or f.activation[target] <= c.activity_threshold: continue
        if np.any((s.source==source)&(s.target==target)): continue
        weight = max(c.min_weight,min(c.max_weight,.02))*(-1 if f.types[source]==1 else 1)
        if not s.add(source,target,weight,created_cycle=f.cycle_age):
            eligible = ~s.protected&(s.age>c.prune_age)&(s.usage<c.prune_usage)&(np.abs(s.weight)<4*c.prune_weight)
            if np.count_nonzero(s.source==source)>=c.max_outgoing: eligible &= s.source==source
            if np.count_nonzero(s.target==target)>=c.effective_max_incoming: eligible &= s.target==target
            victims = np.flatnonzero(eligible & (s.usage<record['score']))
            if not len(victims): rejected += 1; continue
            victim = int(victims[np.argmin(np.abs(s.weight[victims]))])
            keep = np.ones(len(s),dtype=bool); keep[victim]=False
            s.retain(keep); f.action_eligibility=f.action_eligibility[keep]
            if not s.add(source,target,weight,created_cycle=f.cycle_age): raise RuntimeError('replacement capacity inconsistency')
            replaced += 1
        created += 1
        f.action_eligibility=np.pad(f.action_eligibility,(0,1))
    normalize(f)
    result = {'created': created, 'pruned': pruned, 'replaced':replaced,
              'rejected_capacity':rejected,'protected':int(s.protected.sum())}
    for key in ('created','pruned','replaced'): f.events[key] += result[key]
    return result
