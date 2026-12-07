"""Atomic checkpoints. Arrays never require pickle; old generations remain usable."""
import json
import os
from pathlib import Path
import tempfile
import time
import uuid
import numpy as np
from backend.brain.fabric import NeuralFabric
from backend.brain.populations import FabricConfig
from backend.persistence.validation import validate_metadata, integer, reject_constant

VERSION = 2


def migrate_v1(metadata, arrays):
    """Preserve old wiring/rate behavior; unknown firing history stays unknown."""
    config = metadata['config'].copy()
    n = config['neurons']
    targets = arrays['synapse_target']
    if not np.issubdtype(targets.dtype,np.integer) or (targets<0).any() or (targets>=n).any():
        raise ValueError('invalid legacy graph indices')
    config['cell_model'] = 'rate'
    config['max_incoming'] = max(min(128,n-1),int(np.bincount(targets,minlength=n).max()))
    metadata['config'] = config
    return metadata, arrays


def save_checkpoint(fabric, path, brain_tick):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    generation = uuid.uuid4().hex
    arrays = {name: getattr(fabric, name) for name in fabric.ARRAY_NAMES}
    arrays.update({'synapse_' + name: getattr(fabric.synapses, name) for name in fabric.synapses.ARRAY_NAMES})
    metadata = {'version': VERSION, 'generation': generation, 'brain_tick': brain_tick,
                'config': fabric.configuration(), 'state': fabric.metadata()}
    arrays['metadata'] = np.asarray(json.dumps(metadata, allow_nan=False))
    handle, tmp = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(handle, 'wb') as stream:
            np.savez_compressed(stream, **arrays)
            stream.flush(); os.fsync(stream.fileno())
        for attempt in range(40):
            try:
                os.replace(tmp, path)
                break
            except PermissionError:
                if attempt == 39:
                    raise
                time.sleep(0.01)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)
    return generation


def load_checkpoint(path, expected_generation=None):
    try:
        with np.load(path, allow_pickle=False) as archive:
            metadata = json.loads(str(archive['metadata']), parse_constant=reject_constant)
            if metadata['version'] not in (1, VERSION):
                raise ValueError('unsupported fabric checkpoint version')
            if expected_generation is not None and metadata['generation'] != expected_generation:
                raise ValueError('fabric checkpoint generation mismatch')
            arrays = {name:archive[name].copy() for name in archive.files if name != 'metadata'}
            legacy = metadata['version'] == 1
            if legacy: metadata,arrays = migrate_v1(metadata,arrays)
            config = FabricConfig(**metadata['config'])
            integer(metadata['brain_tick'], 'brain tick')
            validate_metadata(metadata['state'], config, len(arrays['synapse_source']))
            fabric = NeuralFabric(config, seed=metadata['state']['seed'])
            for name in fabric.ARRAY_NAMES:
                if legacy and name not in arrays:
                    if name not in ('membrane','resting','reset','firing_rate','last_fired','firing_count',
                                    'pre_trace','post_trace','cell_plasticity','homeostatic_targets','firing_history','drive_history'):
                        raise ValueError('missing legacy cell array')
                    arrays[name] = getattr(fabric,name).copy()
                value = arrays[name]
                if (value.shape != getattr(fabric, name).shape or value.dtype != getattr(fabric, name).dtype
                        or not np.isfinite(value).all()):
                    raise ValueError(f'invalid checkpoint array: {name}')
                setattr(fabric, name, value)
            n = len(arrays['synapse_source'])
            if n > config.edge_capacity:
                raise ValueError('checkpoint exceeds graph capacity')
            for name in fabric.synapses.ARRAY_NAMES:
                key = 'synapse_'+name
                if legacy and key not in arrays and name in ('created_cycle','last_used_cycle','protected','timing_credit'):
                    default = -1 if name in ('created_cycle','last_used_cycle') else 0
                    arrays[key] = np.full(n,default,dtype=getattr(fabric.synapses,name).dtype)
                value = arrays[key]
                if value.shape != (n,) or value.dtype != getattr(fabric.synapses, name).dtype or not np.isfinite(value).all():
                    raise ValueError(f'invalid checkpoint edge array: {name}')
                setattr(fabric.synapses, name, value)
            fabric.restore_metadata(metadata['state'])
            fabric.check_invariants()
            fabric.checkpoint_brain_tick = metadata['brain_tick']
            fabric.checkpoint_version = metadata['version']
            return fabric
    except (KeyError, TypeError, IndexError, OverflowError, AttributeError) as error:
        raise ValueError('invalid fabric checkpoint') from error


def checkpoint_base(db_path):
    path = Path(db_path)
    return path.with_name(path.name + '.fabric')


def save_brain_fabric(brain, state_updates=None):
    """Write a new file before committing its generation pointer to SQLite."""
    base = checkpoint_base(brain.db.path)
    filename = base.name + '-' + uuid.uuid4().hex + '.npz'
    path = base.with_name(filename)
    generation = save_checkpoint(brain.fabric, path, brain.tick_count)
    old = brain.db.load_state('fabric_checkpoint')
    with brain.db.connection:
        # Database.execute nests transaction contexts, so issue this pair directly.
        brain.db.connection.execute('INSERT OR REPLACE INTO brain_state VALUES (?,?)',
                                    ('fabric_checkpoint', json.dumps({'file': filename, 'generation': generation,
                                                                     'tick': brain.tick_count})))
        brain.db.connection.execute('INSERT OR REPLACE INTO brain_state VALUES (?,?)',
                                    ('tick', json.dumps(brain.tick_count)))
        for key, value in (state_updates or {}).items():
            brain.db.connection.execute('INSERT OR REPLACE INTO brain_state VALUES (?,?)',
                                        (key, json.dumps(value, allow_nan=False)))
        if hasattr(brain.environment, 'checkpoint_chunks'):
            brain.environment.checkpoint_chunks(brain.db.connection)
    if hasattr(brain.environment, 'checkpoint_committed'): brain.environment.checkpoint_committed()
    if old and old['file'] != filename:
        old_path = base.parent / old['file']
        if old_path.parent.resolve() == base.parent.resolve() and old_path.name.startswith(base.name + '-'):
            old_path.unlink(missing_ok=True)


def restore_brain_fabric(brain, config, seed):
    record = brain.db.load_state('fabric_checkpoint')
    if not record: return NeuralFabric(config, seed)
    base = checkpoint_base(brain.db.path)
    filename = record['file']
    if Path(filename).name != filename or not filename.startswith(base.name + '-'):
        raise ValueError('invalid fabric checkpoint filename')
    fabric = load_checkpoint(base.parent / filename, record['generation'])
    if fabric.checkpoint_brain_tick != record['tick'] or record['tick'] != brain.tick_count:
        raise ValueError('SQLite and fabric checkpoint tick mismatch')
    return fabric


def clear_brain_checkpoints(db_path):
    base = checkpoint_base(db_path)
    for path in base.parent.iterdir():
        if path.name.startswith(base.name + '-') and path.name.endswith('.npz'):
            suffix = path.name[len(base.name)+1:-4]
            if len(suffix) == 32 and all(char in '0123456789abcdef' for char in suffix): path.unlink()
