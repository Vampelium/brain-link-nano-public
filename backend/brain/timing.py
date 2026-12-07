"""Optional bounded timing credit from actual cell emissions, never labels."""
import numpy as np


def update(fabric, fired):
    f,c,s = fabric,fabric.config,fabric.synapses
    if c.stdp_enabled and getattr(f,'_collect_timing',True):
        pre,post = fired[s.source],fired[s.target]
        directional = (pre != post)
        delta = f.pre_trace[s.source]*post-c.stdp_depression*f.post_trace[s.target]*pre
        s.timing_credit[:] = np.clip(s.timing_credit+delta*directional,-1,1)
    else:
        s.timing_credit[:] = 0
    f.pre_trace[:] = c.timing_decay*f.pre_trace+(1-c.timing_decay)*fired
    f.post_trace[:] = c.timing_decay*f.post_trace+(1-c.timing_decay)*fired


def apply(fabric):
    f,c,s = fabric,fabric.config,fabric.synapses
    result = c.stdp_rate*s.timing_credit if c.stdp_enabled else np.zeros(len(s))
    s.timing_credit[:] = 0
    return result
