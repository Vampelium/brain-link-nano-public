"""Milestones are evidence records, never behavior switches."""
import math

MILESTONES = ('sensory_association', 'recurrent_persistence', 'action_reward', 'associative_recall', 'planning', 'skills')


def record_evidence(f, name, score, samples):
    if (name not in MILESTONES or isinstance(score, bool) or not isinstance(score, (int, float))
            or not math.isfinite(score) or not 0 <= score <= 1 or isinstance(samples, bool)
            or not isinstance(samples, int) or samples < 0):
        raise ValueError('development requires a known milestone, finite score and sample count')
    f.development['milestones'][name] = {'score': float(score), 'samples': samples}
    update(f)


def update(f):
    evidence = f.development.setdefault('evidence', {})
    evidence['plasticity_events'] = f.events['strengthened'] + f.events['weakened']
    evidence['activity_samples'] = f.age
    evidence['reward_samples'] = len(f.reward_history)
    evidence['recall_samples'] = f.memory_recurrence
    # A stage is only promoted by explicitly measured experiment evidence.
    milestones = f.development.setdefault('milestones', {})
    stage = 0
    for name in MILESTONES:
        record = milestones.get(name)
        if not record or record['samples'] < 10 or record['score'] < .8: break
        stage += 1
    f.development['stage'] = stage
