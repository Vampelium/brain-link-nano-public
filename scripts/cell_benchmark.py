"""Count actual neural cycles; mixed drive, learning, quiet windows and replay."""
import argparse
import copy
import json
from pathlib import Path
import time
import tracemalloc
import numpy as np
from backend.brain.fabric import NeuralFabric
from backend.brain.populations import FabricConfig
from backend.core.config import load_config


def benchmark_config(neurons=1024,preset=None):
    if neurons<32: raise ValueError('at least 32 cells required')
    if preset=='development':
        path=Path(__file__).resolve().parents[1]/'config'/'brain.cells.yaml'
        values=load_config(path)['fabric']; values.pop('mode')
        values.update(neurons=neurons,populations=min(32,neurons//4),outgoing=min(32,neurons//4),max_outgoing=min(64,neurons-1))
        if values['max_incoming']>=neurons: values['max_incoming']=neurons-1
        return FabricConfig(**values)
    if preset is not None: raise ValueError('unknown preset')
    return FabricConfig(neurons=neurons,populations=min(16,neurons//4),outgoing=min(24,neurons//4),
                        max_outgoing=min(48,neurons-1),cell_model='spiking',propagation_mode='sparse',stdp_enabled=True)


def compare_propagation(f,seed):
    rng=np.random.default_rng(seed+2); results=[]
    for fraction in (.01,.5):
        brains=[]
        for mode in ('reference','sparse'):
            brain=copy.deepcopy(f); brain.config.propagation_mode=mode
            # Profiling drives cells directly, with learning off and matched inputs.
            x=np.zeros(brain.config.neurons)
            x[rng.choice(brain.config.neurons,max(1,int(brain.config.neurons*fraction)),replace=False)]=.8
            if brains: x=brains[0][2].copy()
            start=time.perf_counter()
            for _ in range(200): brain.step(x,cycles=1,learn=False)
            seconds=time.perf_counter()-start
            brains.append((mode,brain,x))
            results.append({'activity_fraction':fraction,'mode':mode,'cycles':200,'seconds':seconds,
                            'visited_edges_last_cycle':brain.propagation_metrics['visited_edges']})
        for name in f.ARRAY_NAMES:
            if name not in ('drive_history',): np.testing.assert_allclose(getattr(brains[0][1],name),getattr(brains[1][1],name),atol=1e-12,rtol=0)
    return results


def run(cycles=100000,neurons=1024,seed=1234,preset=None,compare=False):
    if isinstance(cycles,bool) or not isinstance(cycles,int) or cycles<1: raise ValueError('positive neural cycles required')
    c=benchmark_config(neurons,preset); f=NeuralFabric(c,seed); f.bind_actions(['approach','avoid'])
    rng=np.random.default_rng(seed+1)
    cues=[]
    for _ in range(8):
        x=np.zeros(neurons); x[rng.choice(neurons//2,min(16,neurons//8),replace=False)]=.8; cues.append(x)
    blank=np.zeros(neurons); minimum=1.; maximum=0.; ticks=0; replay_cycles=0; responding=0; driven=0
    start=time.perf_counter(); tracemalloc.start(); peak=0
    try:
        while f.cycle_age<cycles:
            quiet=f.cycle_age%5000<100
            signal=blank if quiet else cues[int(rng.integers(len(cues)))]
            f.step(signal,cycles=min(c.cycles,cycles-f.cycle_age))
            a=f.choose_action(['approach','avoid'])
            if ticks%20==0:
                reward=(1 if a=='approach' else -1)*(1 if f.cycle_age<cycles//2 else -1)
                f.reward(reward)
            average=float(f.activation.mean()); minimum=min(minimum,average); maximum=max(maximum,average)
            if not quiet: driven+=1; responding+=bool(f.firing_rate.mean()>1e-7)
            if average>=.9: raise AssertionError('global activation burst')
            if ticks%100==0 or f.cycle_age==cycles:
                f.check_invariants()
                if len(f.traces)>c.trace_limit or len(f.activity_history)>c.trace_limit or len(f.connection_candidates)>c.growth_candidates*c.trace_limit:
                    raise AssertionError('unbounded history/evidence')
            if ticks%1000==999:
                n=min(4,(cycles-f.cycle_age)//c.cycles)
                if n:
                    before=f.cycle_age; f.sleep(n); replay_cycles+=f.cycle_age-before
            ticks+=1
            if ticks==min(250,max(1,cycles//c.cycles)):
                _,peak=tracemalloc.get_traced_memory(); tracemalloc.stop()
    finally:
        if tracemalloc.is_tracing():
            _,peak=tracemalloc.get_traced_memory(); tracemalloc.stop()
    elapsed=time.perf_counter()-start; f.check_invariants()
    if driven and responding/driven<.95: raise AssertionError('sustained driven silence')
    arrays=sum(getattr(f,n).nbytes for n in f.ARRAY_NAMES)+sum(getattr(f.synapses,n).nbytes for n in f.synapses.ARRAY_NAMES)+f.action_eligibility.nbytes
    indexes=sum(getattr(f.synapses,n,np.empty(0)).nbytes for n in ('_source_order','_target_order','_source_ptr','_target_ptr'))
    result={'requested_cycles':cycles,'actual_neural_cycles':f.cycle_age,'tick_kind':'neural cycle',
            'fabric_ticks_including_replay':f.age,'replay_cycles':replay_cycles,'neurons':neurons,'seed':seed,
            'cell_model':c.cell_model,'propagation_mode':c.propagation_mode,'seconds':elapsed,'cycles_per_second':cycles/elapsed,
            'array_bytes':arrays,'adjacency_index_bytes':indexes,'sampled_allocation_peak_bytes':peak,
            'synapses':len(f.synapses),'max_synapses':c.edge_capacity,'min_average_activity':minimum,
            'max_average_activity':maximum,'driven_response_fraction':responding/max(1,driven),'invariants_passed':True,
            'events':f.events.copy(),'history_lengths':{'traces':len(f.traces),'activity':len(f.activity_history),
                'candidates':len(f.connection_candidates),'firing_cycles':c.history_cycles},'diagnostics':f.diagnostics()}
    if compare: result['propagation_comparison']=compare_propagation(f,seed)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cycles',type=int,default=100000); parser.add_argument('--neurons',type=int)
    parser.add_argument('--seed',type=int,default=1234); parser.add_argument('--preset',choices=['development'])
    parser.add_argument('--compare-propagation',action='store_true'); parser.add_argument('--json',action='store_true')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args(); neurons=args.neurons or (5000 if args.preset else 1024)
    output=json.dumps(run(args.cycles,neurons,args.seed,args.preset,args.compare_propagation),indent=2,allow_nan=False)
    if args.output: args.output.write_text(output,encoding='utf-8')
    print(output)


if __name__=='__main__': main()
