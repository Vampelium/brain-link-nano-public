"""Lightweight views and configuration; all dynamics live in the shared graph."""
from dataclasses import dataclass, fields
from enum import IntEnum
import math
import numpy as np


class NeuronType(IntEnum):
    EXCITATORY = 0
    INHIBITORY = 1
    MODULATORY = 2


@dataclass
class FabricConfig:
    neurons: int = 1024
    populations: int = 16
    outgoing: int = 24
    max_outgoing: int = 48
    cycles: int = 4
    max_delay: int = 3
    leak: float = .65
    threshold: float = .015
    competition: float = .08
    noise: float = .001
    local_fraction: float = .65
    inhibitory_fraction: float = .15
    modulatory_fraction: float = .02
    learning_rate: float = .003
    reward_rate: float = .15
    activity_threshold: float = .02
    decay: float = .00002
    min_weight: float = .0001
    max_weight: float = 1.0
    weight_budget: float = 2.0
    target_activity: float = .08
    homeostasis_rate: float = .001
    homeostasis_interval: int = 20
    structural_interval: int = 100
    growth_candidates: int = 16
    prune_age: int = 500
    prune_weight: float = .002
    trace_limit: int = 128
    exploration: float = .1
    cell_model: str = 'rate'
    refractory_period: int = 2
    history_cycles: int = 64
    firing_rate_decay: float = .9
    stdp_enabled: bool = False
    stdp_rate: float = .001
    stdp_depression: float = 1.05
    timing_decay: float = .9
    eligibility_decay: float = .9
    max_incoming: int | None = None
    max_synapses: int | None = None
    density_limit: float | None = None
    growth_min_samples: int = 3
    growth_correlation: float = .05
    prune_usage: float = .0001
    adaptive_inhibition: bool = False
    propagation_mode: str = 'reference'
    spiking_threshold_floor: float = .001

    @property
    def effective_max_incoming(self): return min(128, self.neurons-1) if self.max_incoming is None else self.max_incoming

    @property
    def edge_capacity(self):
        limit = min(self.neurons*self.max_outgoing, self.neurons*self.effective_max_incoming)
        if self.max_synapses is not None: limit = min(limit, self.max_synapses)
        if self.density_limit is not None: limit = min(limit, int(self.density_limit*self.neurons*(self.neurons-1)))
        return limit

    def __post_init__(self):
        counts = ('neurons', 'populations', 'outgoing', 'max_outgoing', 'cycles',
                  'max_delay', 'homeostasis_interval', 'structural_interval',
                  'growth_candidates', 'prune_age', 'trace_limit', 'refractory_period', 'history_cycles', 'growth_min_samples')
        for name in counts:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f'{name} must be a nonnegative integer')
        if (self.neurons < 4 or not 1 <= self.populations <= self.neurons
                or self.cycles < 1 or self.trace_limit < 1 or self.history_cycles < 1 or self.growth_min_samples < 1
                or self.homeostasis_interval < 1 or self.structural_interval < 1
                or not self.outgoing <= self.max_outgoing < self.neurons):
            raise ValueError('incompatible fabric dimensions or limits')
        if self.cell_model not in ('rate', 'spiking') or not isinstance(self.stdp_enabled, bool) or not isinstance(self.adaptive_inhibition,bool):
            raise ValueError('invalid cell model or timing switch')
        if self.propagation_mode not in ('reference','sparse'): raise ValueError('invalid propagation mode')
        for field in fields(self):
            if field.name not in counts and field.name not in ('cell_model', 'propagation_mode', 'stdp_enabled', 'adaptive_inhibition', 'max_incoming', 'max_synapses', 'density_limit'):
                value = getattr(self, field.name)
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                    raise ValueError(f'{field.name} must be finite and nonnegative')
        for name in ('leak', 'competition', 'local_fraction', 'inhibitory_fraction',
                     'modulatory_fraction', 'target_activity', 'exploration', 'decay',
                     'firing_rate_decay', 'timing_decay', 'eligibility_decay', 'growth_correlation', 'prune_usage'):
            if getattr(self, name) > 1:
                raise ValueError(f'{name} must be at most 1')
        if self.leak >= 1 or self.inhibitory_fraction + self.modulatory_fraction >= 1:
            raise ValueError('leak and neuron fractions must leave a stable excitatory circuit')
        if not 0 <= self.min_weight < self.max_weight or self.weight_budget <= 0:
            raise ValueError('invalid weight bounds')
        if self.max_outgoing * self.min_weight > self.weight_budget:
            raise ValueError('weight budget cannot maintain configured edge minimums')
        for name in ('max_incoming', 'max_synapses'):
            value = getattr(self, name)
            if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
                raise ValueError(f'invalid {name}')
        if self.effective_max_incoming >= self.neurons: raise ValueError('invalid incoming limit')
        if self.density_limit is not None and (isinstance(self.density_limit, bool) or not isinstance(self.density_limit, (int,float))
                or not math.isfinite(self.density_limit) or not 0 < self.density_limit <= 1): raise ValueError('invalid density limit')
        if self.outgoing and self.edge_capacity < self.neurons: raise ValueError('capacity cannot support connected backbone')
        if not 0 < self.spiking_threshold_floor <= .5: raise ValueError('invalid spiking threshold floor')


class NeuralCell:
    def __init__(self, fabric, index):
        self.fabric, self.id = fabric, index

    @property
    def activation(self): return float(self.fabric.activation[self.id])
    @property
    def threshold(self): return float(self.fabric.threshold[self.id])
    @property
    def bias(self): return float(self.fabric.bias[self.id])
    @property
    def refractory_state(self): return int(self.fabric.refractory[self.id])
    @property
    def neuron_type(self): return NeuronType(int(self.fabric.types[self.id]))
    @property
    def population_id(self): return int(self.fabric.population_ids[self.id])
    @property
    def outgoing_connections(self): return self.fabric.synapses.outgoing_edges([self.id])
    @property
    def outgoing_synapses(self): return self.outgoing_connections
    @property
    def incoming_synapses(self): return self.fabric.synapses.incoming_edges([self.id])
    @property
    def membrane_state(self): return float(self.fabric.membrane[self.id])
    @property
    def resting_state(self): return float(self.fabric.resting[self.id])
    @property
    def cell_type(self): return self.neuron_type
    @property
    def recent_activity(self): return float(self.fabric.recent_activity[self.id])
    @property
    def plasticity_rate(self): return float(self.fabric.cell_plasticity[self.id])
    @property
    def homeostatic_target(self): return float(self.fabric.homeostatic_targets[self.id])
    @property
    def firing_history(self):
        f = self.fabric
        return [cycle for cycle in range(max(1, f.cycle_age-f.config.history_cycles+1), f.cycle_age+1)
                if f.firing_history[(cycle-1) % f.config.history_cycles, self.id]]


Neuron = NeuralCell


class NeuronViews:
    def __init__(self, fabric): self.fabric = fabric
    def __len__(self): return self.fabric.config.neurons
    def __getitem__(self, index):
        if not 0 <= index < len(self): raise IndexError(index)
        return Neuron(self.fabric, index)


class NeuralPopulation:
    def __init__(self, fabric, index, start, stop):
        self.fabric, self.id = fabric, index
        self.start, self.stop = start, stop
        self.label = f'P{index:02d}'
        self.local_state = {}
        self.connectivity_profile = {'kind': 'sparse recurrent'}

    @property
    def neurons(self): return range(self.start, self.stop)
    @property
    def activity_vector(self): return self.fabric.activation[self.start:self.stop]
