"""Read-only, bounded cell/edge inspection and population aggregation."""
import numpy as np


def index(value,count):
    if isinstance(value,(bool,np.bool_)) or not isinstance(value,(int,np.integer)) or value<0: raise ValueError('index must be a nonnegative integer')
    if value>=count: raise IndexError('index out of range')
    return int(value)


def bounded_limit(value):
    if isinstance(value,bool) or not isinstance(value,int): raise ValueError('limit must be an integer')
    return max(0,min(2000,value))


def edge_record(f,i):
    s=f.synapses
    cell_type=('excitatory','inhibitory','modulatory')[int(f.types[s.source[i]])]
    return {'source':int(s.source[i]),'target':int(s.target[i]),'weight':float(s.weight[i]),
            'type':cell_type,'delay':int(s.delay[i]),'arrival_latency':int(s.delay[i])+1,
            'plasticity_rate':float(s.plasticity[i]),'usage':float(s.usage[i]),'age':int(s.age[i]),
            'eligibility':float(s.eligibility[i]),'created_cycle':int(s.created_cycle[i]) if s.created_cycle[i]>=0 else None,
            'last_used_cycle':int(s.last_used_cycle[i]) if s.last_used_cycle[i]>=0 else None,
            'protected':bool(s.protected[i])}


def inspect_connection(f,source,target):
    source=index(source,f.config.neurons); target=index(target,f.config.neurons)
    edges=f.synapses.outgoing_edges([source]); edges=edges[f.synapses.target[edges]==target]
    return edge_record(f,int(edges[0])) if len(edges) else None


def inspect_neuron(f,cell,limit=10):
    cell=index(cell,f.config.neurons); limit=bounded_limit(limit); n=f.neurons[cell]
    incoming=n.incoming_synapses; outgoing=n.outgoing_synapses
    def strongest(edges):
        selected=edges[np.argsort(-np.abs(f.synapses.weight[edges]),kind='stable')[:limit]]
        return [edge_record(f,int(i)) for i in selected]
    return {'id':cell,'type':n.cell_type.name.lower(),'population':n.population_id,
            'activation':n.activation,'membrane_state':n.membrane_state,'threshold':n.threshold,
            'resting_state':n.resting_state,'refractory_state':n.refractory_state,
            'firing_rate':float(f.firing_rate[cell]),'firing_count':int(f.firing_count[cell]),
            'recently_fired':bool(f.last_fired[cell]>=max(1,f.cycle_age-f.config.history_cycles+1)),
            'last_fired_cycle':int(f.last_fired[cell]) if f.last_fired[cell]>=0 else None,
            'firing_history':n.firing_history,'plasticity_rate':n.plasticity_rate,
            'homeostatic_target':n.homeostatic_target,'incoming_synapses':len(incoming),
            'outgoing_synapses':len(outgoing),'strongest_incoming':strongest(incoming),
            'strongest_outgoing':strongest(outgoing)}


def population_graph(f,population=None,limit=200):
    limit=bounded_limit(limit); s=f.synapses; c=f.config
    activity=f.firing_rate if c.cell_model=='spiking' else f.activation
    if population is None:
        ids=np.arange(min(c.populations,limit))
        means=np.bincount(f.population_ids,weights=activity,minlength=c.populations)/f.population_sizes
        nodes=[{'id':int(i),'label':f.populations[i].label,'activity':float(means[i]),
                'cells':int(f.population_sizes[i])} for i in ids]
        source=f.population_ids[s.source]; target=f.population_ids[s.target]
        keys,inverse,counts=np.unique(source.astype(np.int64)*c.populations+target,return_inverse=True,return_counts=True)
        strength=np.bincount(inverse,weights=np.abs(s.weight),minlength=len(keys))/counts if len(keys) else np.array([])
        weight=np.bincount(inverse,weights=s.weight,minlength=len(keys))/counts if len(keys) else np.array([])
        visible=(keys//c.populations<len(ids))&(keys%c.populations<len(ids))
        chosen=np.flatnonzero(visible)
        chosen=chosen[np.argsort(-strength[chosen],kind='stable')[:limit]]
        edges=[{'source':int(keys[i]//c.populations),'target':int(keys[i]%c.populations),
                'weight':float(weight[i]),'strength':float(strength[i]),'synapses':int(counts[i])} for i in chosen]
        total_nodes=c.populations; total_edges=len(keys); scope='populations'
    else:
        population=index(population,c.populations)
        members=np.flatnonzero(f.population_ids==population); ids=members[:limit]
        nodes=[{'id':int(i),'population':population,'type':f.neurons[int(i)].cell_type.name.lower(),
                'activity':float(activity[i])} for i in ids]
        all_edges=np.flatnonzero((f.population_ids[s.source]==population)&(f.population_ids[s.target]==population))
        selected=all_edges[np.isin(s.source[all_edges],ids)&np.isin(s.target[all_edges],ids)]
        selected=selected[np.argsort(-np.abs(s.weight[selected]),kind='stable')[:limit]]
        edges=[edge_record(f,int(i)) for i in selected]
        total_nodes=len(members); total_edges=len(all_edges); scope='cells'
    return {'scope':scope,'population':population,'nodes':nodes,'edges':edges,
            'total_nodes':int(total_nodes),'total_edges':int(total_edges),
            'truncated':len(nodes)<total_nodes or len(edges)<total_edges}
