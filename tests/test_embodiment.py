import copy
import unittest
from backend.physiology.female_physiology import FemalePhysiologySystem


class EmbodimentTests(unittest.TestCase):
    def test_restore_rejects_incomplete_or_noncanonical_signal_records(self):
        body = self.make_body(); body.contact('left_hand', 'burn', .4)
        edits = [lambda s:s['queue'][0].update(origin='left-hand'),
                 lambda s:s['queue'][0].pop('modality'), lambda s:s['queue'][0].pop('causal_id'),
                 lambda s:s['queue'][0].update(stage=True), lambda s:s['queue'][0].update(modality='invented'),
                 lambda s:s['events'][0].update(region='left-hand')]
        for edit in edits:
            state = body.saved_state(); edit(state)
            with self.subTest(edit=edit), self.assertRaises(ValueError): self.make_body(saved=state)

    def test_disabled_pathways_suppress_legacy_sensations_and_physiological_effects(self):
        config = {'reproductive_system': {'enabled': False}, 'endocrine': {'enabled': False},
                  'immune_system': {'enabled': False}, 'nervous_system': {'interoception': False, 'nociception': False}}
        calm, injured = self.make_body(config=config), self.make_body(config=config)
        injured.contact('left_hand', 'burn', .8)
        for tick in range(1, 21): calm.advance(tick); injured.advance(tick)
        self.assertEqual(injured.delivered, [])
        self.assertEqual(calm.vitals, injured.vitals)
        self.assertEqual(injured.physiology.symptoms['cramps'], 0)
        self.assertEqual(injured.physiology.symptoms['pain'], 0)
        self.assertEqual(injured.snapshot()['pain']['intensity'], 0)
        self.assertEqual(injured.immune['activity'], 0)
        self.assertFalse(injured.physiology.snapshot()['interoception']['enabled'])

    def test_checkpoint_preserves_raw_reward_and_future_physiology(self):
        body = self.make_body(); body.physiology.reward.dopamine = .49946
        body.physiology.reward.sexual_interest = .413587
        resumed = self.make_body(saved=body.saved_state())
        self.assertEqual(vars(body.physiology.reward), vars(resumed.physiology.reward))
        for tick in range(1, 21):
            body.advance(tick); resumed.advance(tick)
            self.assertEqual(body.physiology.saved_state(), resumed.physiology.saved_state())

    def make_body(self, **kwargs):
        from backend.embodiment.system import EmbodiedSystem
        return EmbodiedSystem(FemalePhysiologySystem(), seed=42, **kwargs)

    def test_contact_routes_delayed_pain_and_changes_body(self):
        body = self.make_body()
        before = body.snapshot()['vitals']['heart_rate']
        body.contact('left-hand', 'burn', .8)
        self.assertEqual(body.snapshot()['nervous']['delivered'], [])
        signals = body.advance(1)
        self.assertTrue(any(s['modality'] == 'pain' for s in signals))
        self.assertGreater(body.snapshot()['vitals']['heart_rate'], before)
        self.assertGreater(body.snapshot()['regions']['left_hand']['pain'], 0)
        self.assertGreater(body.snapshot()['posture']['joints']['left_hand'], 0)
        trace = body.trace('left_hand')['events']
        self.assertTrue(any(e['kind'] == 'spinal_reflex' for e in trace))
        self.assertTrue(any(e['kind'] == 'signal_delivered' for e in trace))
        self.assertTrue(all(e['parents'] for e in trace if e['kind'] == 'signal_delivered'))
        self.assertGreater(body.snapshot()['regions']['spinal_cord']['nerve_activity'], 0)

    def test_invalid_contact_has_no_side_effect_and_capacity_is_bounded(self):
        body = self.make_body(config={'body': {'max_injuries': 4, 'max_events': 16, 'max_signals': 16}})
        before = body.saved_state()
        for region, kind, severity in [('missing', 'burn', .3), ('skin', 'bad', .3), ('skin', 'cut', float('nan'))]:
            with self.assertRaises(ValueError): body.contact(region, kind, severity)
            self.assertEqual(before, body.saved_state())
        for _ in range(100): body.contact('left_hand', 'burn', .2)
        self.assertLessEqual(len(body.snapshot()['injuries']), 4)
        self.assertLessEqual(len(body.snapshot()['events']), 16)
        self.assertLessEqual(len(body.snapshot()['nervous']['queue']), 16)

    def test_healing_and_slow_stress_response(self):
        body = self.make_body()
        body.contact('skin', 'cut', .4)
        body.advance(1)
        acute = body.snapshot()
        self.assertGreater(acute['autonomic']['sympathetic'], .1)
        self.assertLess(acute['stress']['cortisol'], acute['stress']['adrenaline'])
        damage = acute['injuries'][0]['tissue_damage']
        for tick in range(2, 202): body.advance(tick, sleeping=True)
        self.assertTrue(not body.snapshot()['injuries'] or body.snapshot()['injuries'][0]['tissue_damage'] < damage)

    def test_fluid_responds_to_hormones_hydration_and_tissue(self):
        body = self.make_body()
        body.physiology.endocrine.values.update(estradiol=.9, progesterone=.05)
        wet = body.snapshot()['reproductive']['cervical_fluid']
        body.physiology.endocrine.values.update(estradiol=.2, progesterone=.9)
        thick = body.snapshot()['reproductive']['cervical_fluid']
        self.assertGreater(wet['stretchiness'], thick['stretchiness'])
        self.assertLess(wet['viscosity'], thick['viscosity'])
        body.hydration = .2
        self.assertLess(body.snapshot()['reproductive']['cervical_fluid']['amount'], thick['amount'])
        body.contact('vagina', 'inflammation', .5)
        self.assertGreater(body.snapshot()['reproductive']['vaginal_state']['inflammation'], 0)

    def test_deterministic_restore_and_read_only_inspection(self):
        body = self.make_body()
        body.contact('right_hand', 'burn', .5)
        saved = copy.deepcopy(body.saved_state())
        body.snapshot(); body.trace('right_hand'); body.explain('stress')
        self.assertEqual(saved, body.saved_state())
        other = self.make_body(saved=saved)
        for tick in range(1, 12):
            self.assertEqual(body.advance(tick), other.advance(tick))
            self.assertEqual(body.snapshot(), other.snapshot())
        invalid = copy.deepcopy(saved)
        invalid['queue'][0]['origin'] = 'missing'
        with self.assertRaises(ValueError): self.make_body(saved=invalid)

    def test_disabled_systems_report_disabled_and_do_not_injure(self):
        body = self.make_body(config={'injury_simulation': {'enabled': False}, 'reproductive_system': {'enabled': False}})
        body.contact('skin', 'cut', .5)
        self.assertEqual(body.snapshot()['injuries'], [])
        self.assertFalse(body.snapshot()['reproductive']['enabled'])

    def test_missing_explanation_does_not_invent_evidence(self):
        body = self.make_body()
        self.assertEqual(body.trace('left_hand')['events'], [])
        self.assertFalse(body.explain('stress')['evidence'])

    def test_disabled_endocrine_does_not_change_hormones(self):
        body = self.make_body(config={'endocrine': {'enabled': False}})
        before = body.physiology.endocrine.snapshot()
        for tick in range(1, 21): body.advance(tick)
        self.assertEqual(before, body.physiology.endocrine.snapshot())

    def test_pain_has_aversive_outcome_and_fatigue_limits_motor_execution(self):
        body = self.make_body()
        reward = body.outcome({'reward': .1, 'action': 'interact', 'contact': {'region': 'left_hand', 'mechanism': 'burn', 'severity': .8}})
        self.assertLess(reward, 0)
        class World:
            agent = [0, 0]
            def act(self, action):
                if action == 'move_up': self.agent[1] -= 1
                return 0.
            def state(self): return {'agent': self.agent}
        world = World()
        body.motor('move_up', world)
        healthy = body.muscles['activation']['left_leg']
        body.fatigue = .9
        body.motor('move_up', world)
        self.assertLess(body.muscles['activation']['left_leg'], healthy)
        body.regions['left_leg']['integrity'] = .1
        before = list(world.agent)
        body.motor('move_up', world)
        self.assertEqual(before, world.agent)

    def test_malformed_checkpoints_reject_impossible_states(self):
        body = self.make_body(); body.contact('skin', 'cut', .2)
        for edit in (lambda s:s['vitals'].update(heart_rate=-5),
                     lambda s:s['queue'][0].update(scheduled_cycle=-1),
                     lambda s:s['posture']['joints'].update(left_hand=5),
                     lambda s:s['physiology']['endocrine'].update(estradiol=2)):
            state = body.saved_state(); edit(state)
            with self.assertRaises(ValueError): self.make_body(saved=state)

    def test_invalid_motor_and_outcome_do_not_mutate(self):
        body = self.make_body(); before = body.saved_state()
        with self.assertRaises(ValueError): body.motor('teleport', None)
        self.assertEqual(before, body.saved_state())
        with self.assertRaises(ValueError): body.outcome({'reward': float('nan')})
        self.assertEqual(before, body.saved_state())

    def test_sustained_stress_affects_slow_state_and_recovers(self):
        calm, stress = self.make_body(), self.make_body()
        for tick in range(1, 301):
            stress.threat(.9); stress.advance(tick); calm.advance(tick)
        self.assertGreater(stress.stress['cortisol'], calm.stress['cortisol'])
        self.assertGreater(stress.sleep_debt, calm.sleep_debt)
        self.assertLess(stress.physiology.endocrine.values['estradiol'], calm.physiology.endocrine.values['estradiol'])
        before = stress.stress['cortisol']
        for tick in range(301, 601): stress.advance(tick, sleeping=True)
        self.assertLess(stress.stress['cortisol'], before)

    def test_mixed_body_run_remains_finite_bounded_and_restarts(self):
        body = self.make_body()
        for tick in range(1, 1001):
            if tick % 23 == 0: body.contact('left_hand', 'burn', .2)
            body.advance(tick, sleeping=tick % 50 < 10)
        import json
        state = json.loads(json.dumps(body.saved_state(), allow_nan=False))
        resumed = self.make_body(saved=state)
        self.assertEqual(body.advance(1001), resumed.advance(1001))
        self.assertLessEqual(len(body.events), 256)
        self.assertLessEqual(len(body.hormone_history), 128)

    def test_persistent_injury_continues_sending_nociception(self):
        body = self.make_body(); body.contact('left_hand', 'cut', .5)
        body.advance(1)
        self.assertTrue(any(s['modality']=='pain' and s['origin']=='left_hand' for s in body.advance(2)))
