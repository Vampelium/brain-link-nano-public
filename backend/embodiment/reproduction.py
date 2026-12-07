"""Derived physiological observations, not diagnoses or fertility estimates."""
from backend.physiology.endocrine import clamp

def reproductive_snapshot(physiology, hydration, regions, enabled=True):
    if not enabled: return {'enabled': False}
    hormones = physiology.endocrine.snapshot()
    estrogen, progesterone = hormones['estradiol'], hormones['progesterone']
    irritation = 1 - regions['vagina']['integrity']
    inflammation = max(regions['cervix']['inflammation'], regions['vagina']['inflammation'])
    amount = clamp((.08 + .85 * estrogen - .12 * progesterone) * hydration * (1 - .4 * inflammation))
    clarity = clamp(.15 + .85 * estrogen - .45 * progesterone - .3 * inflammation)
    viscosity = clamp(.65 + .3 * progesterone - .6 * estrogen + .25 * (1 - hydration))
    stretchiness = clamp(estrogen * (1 - progesterone * .75) * hydration)
    appearance = ('none' if amount < .08 else 'slippery' if stretchiness > .55 else
                  'watery' if viscosity < .3 else 'clear' if clarity > .55 else
                  'creamy' if progesterone > .5 else 'white')
    menstrual = physiology.clock.phase == 'menstrual'
    flow = clamp((1 - (physiology.clock.day - 1) / physiology.profile.period_days) if menstrual else 0)
    contractions = physiology.symptoms['cramps']
    return {'enabled': True, 'cycle_day': round(physiology.clock.day, 3),
            'phase': physiology.clock.phase, 'hormones': hormones,
            'ovulation': {'active': physiology.clock.phase == 'ovulatory', 'signal': hormones['lh']},
            'uterus': {'endometrial_thickness': round(2 + 7 * estrogen + 3 * progesterone - 2 * flow, 3),
                       'contraction_level': contractions, 'bleeding_level': flow},
            'ovaries': {'left': regions['left_ovary'], 'right': regions['right_ovary']},
            'cervical_fluid': {'amount': amount, 'clarity': clarity, 'viscosity': viscosity,
                               'stretchiness': stretchiness, 'appearance': appearance,
                               'provenance': {'estradiol': estrogen, 'progesterone': progesterone,
                                              'hydration': hydration, 'inflammation': inflammation}},
            'vaginal_state': {'moisture': clamp(amount + .15 * hydration),
                              'irritation': irritation, 'inflammation': inflammation},
            'pelvic_sensitivity': clamp(.2 + contractions * .5 + inflammation * .3),
            'pelvic_pain': max(physiology.symptoms['pain'], regions['uterus']['pain'], regions['vagina']['pain']),
            'menstrual_flow': flow, 'observation': 'physiological simulated state'}
