"""Overlapping sampled coactivity neighborhoods; evidence never dispatches behavior."""
import numpy as np
from backend.diagnostics.connectivity import bounded_limit


def detect_assemblies(f,limit=16):
    limit=min(64,bounded_limit(limit))
    rows=min(f.cycle_age,f.config.history_cycles)
    if rows<8 or not limit: return []
    if f.config.cell_model=='spiking':
        cycles=np.arange(f.cycle_age-rows,f.cycle_age)
        history=f.firing_history[cycles%f.config.history_cycles]
    else:
        traces=list(f.traces)[-f.config.history_cycles:]
        if len(traces)<8: return []
        history=np.array([t.vector(f.config.neurons)>f.config.activity_threshold for t in traces])
        rows=len(history)
    counts=history.sum(axis=0)
    leaders=np.argsort(-counts,kind='stable')[:min(128,limit*4)]
    s=f.synapses
    strong=max(.02,float(np.percentile(np.abs(s.weight),75))) if len(s) else .02
    reports=[]; seen=set()
    for seed in leaders:
        if counts[seed]<3: continue
        edges=np.unique(np.concatenate((s.outgoing_edges([int(seed)]),s.incoming_edges([int(seed)]))))
        edges=edges[(s.weight[edges]>=strong)&(f.types[s.source[edges]]!=2)]
        neighbors=np.unique(np.concatenate((s.source[edges],s.target[edges])))[:128]
        if len(neighbors)<3: continue
        coactive=np.sum(history[:,neighbors]&history[:,seed,None],axis=0)
        score=coactive/np.maximum(1,np.sqrt(counts[seed]*counts[neighbors]))
        members=neighbors[(score>=.65)&(counts[neighbors]>=3)]
        key=tuple(map(int,members))
        if len(members)<3 or key in seen: continue
        seen.add(key)
        other=members!=seed
        selected_scores=score[(score>=.65)&(counts[neighbors]>=3)]
        recurrence=int(np.count_nonzero(history[:,members].sum(axis=1)>=2))
        reports.append({'members':list(key),'samples':rows,'recurrence':recurrence,
                        'coactivity':float(selected_scores[other].mean()),
                        'activation':float(f.activation[members].mean()),
                        'observation':f'{len(members)} connected cells show repeated joint activity in {rows} sampled cycles.'})
    reports.sort(key=lambda r:(-r['coactivity'],-r['recurrence'],r['members']))
    return reports[:limit]
