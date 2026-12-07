"""Bounded directed synapses stored in aligned arrays; graph views are derived."""
import numpy as np


class SynapticGraph:
    ARRAY_NAMES = ('source', 'target', 'weight', 'plasticity', 'delay', 'age', 'usage',
                   'eligibility', 'prediction_weight', 'created_cycle', 'last_used_cycle', 'protected', 'timing_credit')

    def __init__(self, config):
        self.config = config
        self.revision = 0
        for name in self.ARRAY_NAMES:
            dtype = (np.int32 if name in ('source','target','delay','age') else
                     np.int64 if name in ('created_cycle','last_used_cycle') else
                     np.bool_ if name == 'protected' else np.float64)
            setattr(self, name, np.empty(0, dtype=dtype))

    def __len__(self): return len(self.source)

    def _indexes(self):
        key=(self.revision,id(self.source),id(self.target),len(self))
        if getattr(self,'_index_key',None)==key: return
        self._index_key=key
        for name in ('source','target'):
            values=getattr(self,name)
            order=np.argsort(values,kind='stable')
            ptr=np.concatenate(([0],np.cumsum(np.bincount(values,minlength=self.config.neurons))))
            setattr(self,'_'+name+'_order',order); setattr(self,'_'+name+'_ptr',ptr)

    def _edges(self, ids, name):
        ids=np.asarray(ids)
        if ids.ndim!=1 or (ids.size and (not np.issubdtype(ids.dtype,np.integer)
                or (ids<0).any() or (ids>=self.config.neurons).any())): raise ValueError('invalid adjacency indices')
        self._indexes()
        ids=np.unique(ids.astype(np.int64))
        ptr=getattr(self,'_'+name+'_ptr'); order=getattr(self,'_'+name+'_order')
        lengths=ptr[ids+1]-ptr[ids]
        offsets=np.arange(lengths.sum())-np.repeat(np.cumsum(lengths)-lengths,lengths)+np.repeat(ptr[ids],lengths)
        return order[offsets]

    def outgoing_edges(self, ids): return self._edges(ids,'source')
    def incoming_edges(self, ids): return self._edges(ids,'target')

    def _validate(self, r):
        c = self.config
        for name, upper in (('source',c.neurons-1),('target',c.neurons-1),('delay',c.max_delay)):
            v = r.get(name,0)
            if isinstance(v,(bool,np.bool_)) or not isinstance(v,(int,np.integer)) or not 0 <= v <= upper:
                raise ValueError('invalid synapse index or delay')
        if r['source'] == r['target']: raise ValueError('self connection')
        for name in ('weight','plasticity'):
            v = r.get(name,1.)
            if isinstance(v,(bool,np.bool_)) or not isinstance(v,(int,float,np.number)) or not np.isfinite(v):
                raise ValueError('invalid synapse parameter')
        if not c.min_weight <= abs(r['weight']) <= c.max_weight or r.get('plasticity',1.) < 0:
            raise ValueError('invalid synapse weight/plasticity')
        for name,lower,upper in (('created_cycle',0,np.iinfo(np.int64).max),
                                 ('last_used_cycle',-1,np.iinfo(np.int64).max),
                                 ('age',0,np.iinfo(np.int32).max)):
            v=r.get(name,-1 if name=='last_used_cycle' else 0)
            if isinstance(v,(bool,np.bool_)) or not isinstance(v,(int,np.integer)) or not lower<=v<=upper:
                raise ValueError('invalid synapse clock')
        for name,lower,upper in (('usage',0,1),('eligibility',0,np.inf),
                                 ('prediction_weight',0,1),('timing_credit',-1,1)):
            v=r.get(name,0.)
            if isinstance(v,(bool,np.bool_)) or not isinstance(v,(int,float,np.number)) or not np.isfinite(v) or not lower<=v<=upper:
                raise ValueError('invalid synapse trace')
        if not isinstance(r.get('protected',False),(bool,np.bool_)): raise ValueError('invalid protection flag')

    def append_batch(self, records):
        rows = list(records)
        if not rows: return np.empty(0,dtype=np.int64)
        for r in rows: self._validate(r)
        c = self.config
        source = np.array([r['source'] for r in rows],dtype=np.int32)
        target = np.array([r['target'] for r in rows],dtype=np.int32)
        pairs = source.astype(np.int64)*c.neurons+target
        existing = self.source.astype(np.int64)*c.neurons+self.target
        if (len(self)+len(rows) > c.edge_capacity or len(np.unique(pairs)) != len(pairs)
                or np.isin(pairs,existing).any()
                or (np.bincount(self.source,minlength=c.neurons)+np.bincount(source,minlength=c.neurons) > c.max_outgoing).any()
                or (np.bincount(self.target,minlength=c.neurons)+np.bincount(target,minlength=c.neurons) > c.effective_max_incoming).any()):
            raise ValueError('synapse batch exceeds capacity or duplicates wiring')
        defaults = {'plasticity':1.,'delay':0,'age':0,'usage':0.,'eligibility':0.,
                    'prediction_weight':0.,'created_cycle':0,'last_used_cycle':-1,'protected':False,'timing_credit':0.}
        start = len(self)
        prepared={}
        for name in self.ARRAY_NAMES:
            current = getattr(self,name)
            values = [r.get(name,defaults.get(name)) for r in rows]
            prepared[name]=np.concatenate((current,np.asarray(values,dtype=current.dtype)))
        # Reserve each edge's minimum before scaling; creation shares finite
        # source resources with existing wiring, including saturated sources.
        magnitude=np.abs(prepared['weight']); excess=magnitude-c.min_weight
        sums=np.bincount(prepared['source'],weights=excess,minlength=c.neurons)
        counts=np.bincount(prepared['source'],minlength=c.neurons)
        remaining=np.maximum(0,c.weight_budget-counts*c.min_weight)
        scaled=c.min_weight+excess*np.minimum(1,remaining[prepared['source']]/np.maximum(sums[prepared['source']],1e-12))
        prepared['weight']=np.copysign(scaled,prepared['weight'])
        for name,value in prepared.items(): setattr(self,name,value)
        self.revision += 1
        return np.arange(start,len(self),dtype=np.int64)

    def add(self, source, target, weight, delay=0, plasticity=1., created_cycle=0, protected=False):
        r = dict(source=source,target=target,weight=weight,delay=delay,plasticity=plasticity,
                 created_cycle=created_cycle,protected=protected)
        self._validate(r)
        c = self.config
        if (len(self) >= c.edge_capacity or np.count_nonzero(self.source==source) >= c.max_outgoing
                or np.count_nonzero(self.target==target) >= c.effective_max_incoming
                or np.any((self.source==source)&(self.target==target))): return False
        self.append_batch([r])
        return True

    def retain(self, mask):
        mask = np.asarray(mask)
        if mask.dtype != np.bool_ or mask.shape != (len(self),): raise ValueError('invalid retention mask')
        for name in self.ARRAY_NAMES: setattr(self,name,getattr(self,name)[mask].copy())
        self.revision += 1

    def initialize(self, rng, population_ids, types):
        c = self.config
        if not c.outgoing: return
        sources = list(range(c.neurons))
        targets = [(i+1)%c.neurons for i in sources]
        protected = [True]*c.neurons
        incoming = np.ones(c.neurons,dtype=np.int32)
        outgoing = np.ones(c.neurons,dtype=np.int32)
        neighbors = [{targets[i]} for i in sources]
        ids = np.arange(c.neurons)
        for source in range(c.neurons):
            local_goal = int(c.outgoing*c.local_fraction)
            while outgoing[source] < c.outgoing and len(sources) < c.edge_capacity:
                available = (incoming < c.effective_max_incoming)&(ids != source)
                available[list(neighbors[source])] = False
                local = np.flatnonzero(available&(population_ids==population_ids[source]))
                use_local = len(local) and outgoing[source]-1 < local_goal
                pool = local if use_local else np.flatnonzero(available)
                if not len(pool): break
                target = int(rng.choice(pool))
                sources.append(source); targets.append(target); protected.append(False)
                neighbors[source].add(target); incoming[target] += 1; outgoing[source] += 1
        self.source = np.asarray(sources,dtype=np.int32)
        self.target = np.asarray(targets,dtype=np.int32)
        low,high = np.clip([.02,.06],c.min_weight,c.max_weight)
        self.weight = rng.uniform(low,high,len(sources))*np.where(types[self.source]==1,-1,1)
        n = len(self)
        for name in self.ARRAY_NAMES:
            if name in ('source','target','weight'): continue
            current = getattr(self,name)
            value = 1 if name == 'plasticity' else -1 if name == 'last_used_cycle' else 0
            setattr(self,name,np.full(n,value,dtype=current.dtype))
        self.protected[:] = protected
        self.revision += 1
