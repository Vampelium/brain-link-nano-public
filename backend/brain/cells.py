"""Lightweight integrate-and-fire cells over the existing shared arrays."""
import numpy as np


def integrate(fabric, current, modulation, external_drive):
    f,c = fabric,fabric.config
    gain = np.clip(1+.4*f.neuromodulators['novelty']+.2*f.neuromodulators['arousal']
                   -.3*f.neuromodulators['fatigue']+modulation,.25,2)
    blocked = f.refractory > 0
    membrane = f.resting+c.leak*(f.membrane-f.resting)+gain*current+external_drive+f.bias
    if c.noise: membrane += f.rng.uniform(0,c.noise,c.neurons)
    if c.competition:
        means = np.bincount(f.population_ids,weights=np.maximum(membrane-f.resting,0),minlength=c.populations)/f.population_sizes
        membrane -= c.competition*means[f.population_ids]
    membrane = np.clip(membrane,-1,1)
    membrane[blocked] = f.reset[blocked]
    fired = (~blocked)&(membrane >= f.threshold)
    f.refractory[:] = np.maximum(0,f.refractory-1)
    f.refractory[fired] = c.refractory_period
    membrane[fired] = f.reset[fired]
    f.membrane[:] = membrane
    f.activation[:] = fired
    f.firing_rate[:] = c.firing_rate_decay*f.firing_rate+(1-c.firing_rate_decay)*fired
    f.last_fired[fired] = f.cycle_age+1
    f.firing_count += fired
    f.firing_history[f.cycle_age % c.history_cycles] = fired
