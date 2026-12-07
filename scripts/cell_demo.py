"""Controlled cell experiments. Stimulus/reward rules exist only in this environment."""
import argparse
import copy
import json
from pathlib import Path
import numpy as np
from backend.brain.fabric import NeuralFabric
from backend.brain.populations import FabricConfig
from backend.brain.plasticity import normalize
from backend.encoding.sensory import SensoryEncoder


def reset_transients(f):
    # Trial boundary; wiring, thresholds and lifetime firing/history remain learned.
    for name in ('activation','membrane','refractory','delay_buffer','firing_rate',
                 'previous_activation','last_signal','pre_trace','post_trace'):
        getattr(f,name)[:] = 0
    f.synapses.eligibility[:]=0; f.synapses.timing_credit[:]=0


def propagation_experiment():
    def trial(weight):
        c=FabricConfig(neurons=16,populations=4,outgoing=0,max_outgoing=8,cell_model='spiking',
                       cycles=1,threshold=.05,noise=0,competition=0)
        f=NeuralFabric(c,1); f.types[:]=0
        f.synapses.add(0,1,1.); f.synapses.add(1,2,weight)
        x=np.zeros(16); x[0]=.2; f.step(x,learn=False)
        curve=[f.activation[:3].tolist()]
        for _ in range(5): f.step(learn=False); curve.append(f.activation[:3].tolist())
        return np.asarray(curve)
    curve=trial(1.); weakened=trial(.01)
    first=[int(np.flatnonzero(curve[:,i])[0])+1 for i in range(3)]
    return {'cell_model':'spiking','first_firing_cycles':first,'curve':curve.tolist(),
            'weakened_c_firings':int(weakened[:,2].sum())}


def action_brain(seed,names=None,cell_model='spiking'):
    c=FabricConfig(neurons=128,populations=8,outgoing=0,max_outgoing=32,cycles=8,
                   cell_model=cell_model,threshold=.025,leak=.8,competition=0,noise=0,
                   refractory_period=1,firing_rate_decay=.8,learning_rate=0,decay=0,
                   reward_rate=.25,weight_budget=4,inhibitory_fraction=0,modulatory_fraction=0,
                   homeostasis_rate=0,structural_interval=100000000,exploration=.2)
    f=NeuralFabric(c,seed); rng=np.random.default_rng(seed+500)
    rows=[]
    for source in range(32):
        for target in rng.choice(np.arange(32,96),4,replace=False):
            rows.append(dict(source=source,target=int(target),weight=.3))
    for source in range(32,96):
        pool=np.arange(32,96); pool=pool[pool!=source]
        rows.append(dict(source=source,target=int(rng.choice(pool)),weight=.01))
    f.synapses.append_batch(rows)
    f.bind_actions(names or ['approach','avoid'],source_indices=np.arange(32,96))
    normalize(f)
    return f


def action_experiment(seed=1,trials=2000,cell_model='spiking'):
    f=action_brain(seed,cell_model=cell_model); frozen=copy.deepcopy(f)
    frozen.synapses.plasticity[:]=0
    frozen_weights=frozen.synapses.weight.copy()
    encoder=SensoryEncoder(128,np.arange(32),seed)
    cues=[encoder.encode({'properties':{'color':color}}) for color in ('red','blue')]
    blank=np.zeros(128); rng=np.random.default_rng(seed+1000)
    def environment(stimulus,action,reverse=False):
        desired=('avoid','approach') if reverse else ('approach','avoid')
        return 1. if action==desired[stimulus] else -1.
    def present(brain,stimulus,learn=False):
        brain.step(blank,cycles=8,learn=False)
        brain.step(cues[stimulus],cycles=8,learn=learn)
    def evaluate(brain,reverse=False):
        correct=0
        for i in range(200):
            stimulus=i%2; present(brain,stimulus)
            a=brain.choose_action(['approach','avoid'],exploration=0)
            correct += environment(stimulus,a,reverse)>0
        return correct/200
    baseline=evaluate(f)
    def train(reverse=False):
        for _ in range(trials):
            stimulus=int(rng.integers(2))
            for brain in (f,frozen):
                present(brain,stimulus,True)
                a=brain.choose_action(['approach','avoid'])
                brain.reward(environment(stimulus,a,reverse))
    train(); trained=evaluate(f); frozen_accuracy=evaluate(frozen)
    train(True); reversed_accuracy=evaluate(f,True)
    s=f.synapses
    return {'seed':seed,'cell_model':cell_model,'trials_per_phase':trials,'held_out_trials':200,
            'baseline_accuracy':baseline,'frozen_accuracy':frozen_accuracy,'trained_accuracy':trained,
            'reversed_accuracy':reversed_accuracy,'frozen_weights_unchanged':bool(np.array_equal(frozen_weights,frozen.synapses.weight)),
            'direct_sensory_output_edges':int(np.count_nonzero((s.source<32)&(s.target>=96))),
            'protocol':{'sensory_cells':32,'hidden_cells':64,'output_cells':32,'drive_cycles':8,
                        'blank_cycles':8,'structural_learning':False,'legacy_preferences':False}}


def sequence_experiment(seed=1,trials=2000):
    c=FabricConfig(neurons=96,populations=8,outgoing=8,max_outgoing=24,cell_model='spiking',cycles=1,
                   threshold=.04,noise=0,competition=0,refractory_period=1,stdp_enabled=True,
                   stdp_rate=.01,timing_decay=.05,learning_rate=.002,decay=0,max_weight=.6,
                   weight_budget=.65,homeostasis_rate=0,structural_interval=100000000,
                   inhibitory_fraction=0,modulatory_fraction=0,local_fraction=.2)
    f=NeuralFabric(c,seed); untrained=copy.deepcopy(f); shuffled=copy.deepcopy(f); reversed_brain=copy.deepcopy(f)
    rng=np.random.default_rng(seed+1); cells=rng.choice(48,12,replace=False).reshape(3,4)
    patterns=[]
    for group in cells:
        x=np.zeros(96); x[group]=.5; patterns.append(x)
    def train(brain,condition):
        for _ in range(trials):
            reset_transients(brain)
            order=rng.permutation(3) if condition=='shuffled' else [2,1,0] if condition=='reversed' else [0,1,2]
            for i in order: brain.step(patterns[int(i)])
            brain.step(cycles=3)
    def probe(brain):
        reset_transients(brain); curves=[]
        for cycle in range(13):
            brain.step(patterns[0] if cycle==0 else None,learn=False)
            curves.append([float(brain.activation[cells[i]].mean()) for i in (1,2)])
        values=np.asarray(curves)
        def first(column):
            fired=np.flatnonzero(values[:,column]>0)
            return int(fired[0])+1 if len(fired) else None
        b,c=first(0),first(1)
        return {'b_curve':values[:,0].tolist(),'c_curve':values[:,1].tolist(),'b_first_cycle':b,'c_first_cycle':c,
                'ordered':b is not None and c is not None and b<c,
                'b_recruitment':float(values[:,0].sum()),'c_recruitment':float(values[:,1].sum())}
    baseline=probe(untrained)
    train(f,'ordered'); train(shuffled,'shuffled'); train(reversed_brain,'reversed')
    learned=probe(f); shuffled_probe=probe(shuffled); reversed_probe=probe(reversed_brain)
    ablated=copy.deepcopy(f); ablated.synapses.weight[:]=c.min_weight
    return {'seed':seed,'cell_model':'spiking','trials':trials,'lookup_assisted':False,
            'untrained':baseline,'trained':learned,'shuffled':shuffled_probe,'reversed':reversed_probe,'ablated':probe(ablated),
            'protocol':{'timing_decay':c.timing_decay,'stdp_rate':c.stdp_rate,'hebbian_rate':c.learning_rate,
                        'weight_budget':c.weight_budget,'structural_learning':False,'probe_cycles':13}}


def association_experiment(seed=1,trials=2000):
    c=FabricConfig(neurons=128,populations=8,outgoing=8,max_outgoing=24,cell_model='spiking',cycles=1,
                   threshold=.025,noise=0,competition=0,refractory_period=1,learning_rate=.02,
                   decay=.00002,homeostasis_rate=0,inhibitory_fraction=0,modulatory_fraction=0,
                   structural_interval=8,growth_candidates=32,growth_min_samples=3)
    f=NeuralFabric(c,seed); untrained=copy.deepcopy(f); shuffled=copy.deepcopy(f)
    encoder=SensoryEncoder(128,np.arange(64),seed)
    words=['red','round','sweet','apple']; alternatives=['blue','angular','bitter','stone']
    features=[encoder.encode(word) for word in words]
    other=[encoder.encode(word) for word in alternatives]
    pattern=np.maximum.reduce(features); cue=np.maximum.reduce(features[:2])
    missing=np.flatnonzero((np.maximum.reduce(features[2:])>0)&(cue==0))
    rng=np.random.default_rng(seed+10)
    # Match each feature's presentation count while destroying joint timing.
    bits=np.tile(np.arange(trials)%2,(4,1))
    for row in bits: rng.shuffle(row)
    for tick in range(trials):
        reset_transients(f); reset_transients(shuffled)
        f.step(pattern if tick%2 else np.maximum.reduce(other))
        mixed=np.maximum.reduce([features[j] if bits[j,tick] else other[j] for j in range(4)])
        shuffled.step(mixed)
    def probe(brain):
        reset_transients(brain)
        recruitment=0.
        for cycle in range(12):
            brain.step(cue if cycle==0 else None,learn=False)
            recruitment += float(brain.activation[missing].mean()) if len(missing) else 0.
        return recruitment
    trained=probe(f); ablated=copy.deepcopy(f); ablated.synapses.weight[:]=c.min_weight
    return {'seed':seed,'cell_model':'spiking','trials':trials,'lookup_assisted':False,'missing_cells':len(missing),
            'untrained_missing_recruitment':probe(untrained),'trained_missing_recruitment':trained,
            'shuffled_missing_recruitment':probe(shuffled),'ablated_missing_recruitment':probe(ablated),
            'protocol':{'features':words,'cue_features':words[:2],'probe_cycles':12,
                        'control':'independent feature timing with matched per-feature exposure counts'}}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment',choices=['propagation','actions','sequence','association','all'],default='all')
    parser.add_argument('--seeds',type=int,nargs='+',default=[1,2,3,4,5]); parser.add_argument('--trials',type=int,default=2000)
    parser.add_argument('--cell-model',choices=['rate','spiking'],default='spiking',help='Action experiment dynamics; temporal experiments always spiking')
    parser.add_argument('--json',action='store_true'); parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if args.trials<1: parser.error('trials must be positive')
    result={}
    if args.experiment in ('propagation','all'): result['propagation']=propagation_experiment()
    if args.experiment in ('actions','all'): result['actions']=[action_experiment(s,args.trials,args.cell_model) for s in args.seeds]
    if args.experiment in ('sequence','all'): result['sequence']=[sequence_experiment(s,args.trials) for s in args.seeds]
    if args.experiment in ('association','all'): result['association']=[association_experiment(s,args.trials) for s in args.seeds]
    output=json.dumps(result,indent=2,allow_nan=False)
    if args.output: args.output.write_text(output,encoding='utf-8')
    print(output)


if __name__=='__main__': main()
