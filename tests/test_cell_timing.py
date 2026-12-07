import unittest
import numpy as np
from test_cell_dynamics import spike


def train_order(order,enabled=True):
    f=spike(stdp_enabled=enabled,stdp_rate=.05,learning_rate=0,decay=0)
    f.synapses.add(0,1,.2); f.action_eligibility=np.zeros(1)
    for cell in order:
        x=np.zeros(16); x[cell]=.2; f.step(x)
    return f


class TimingTests(unittest.TestCase):
    def test_public_reward_motor_credit_expires_during_silence(self):
        import copy
        f=spike(learning_rate=0,decay=0)
        f.bind_actions(['a'],source_indices=np.array([0]))
        x=np.zeros(16); x[0]=.2; f.step(x,learn=False)
        f.choose_action(['a'],exploration=0)
        later=copy.deepcopy(f)
        for _ in range(100): later.step(learn=False)
        self.assertLess(float(later.action_eligibility.sum()),float(f.action_eligibility.sum())*.001)
        before=f.synapses.weight.copy(); old=later.synapses.weight.copy()
        f.reward(1); later.reward(1)
        self.assertGreater(float(np.max(abs(f.synapses.weight-before))),float(np.max(abs(later.synapses.weight-old)))*100)

    def test_pre_before_post_strengthens(self):
        f=train_order([0,1])
        self.assertGreater(f.synapses.weight[0],.2)
        self.assertGreater(f.pre_trace[0],0)

    def test_reverse_order_weakens(self):
        f=train_order([1,0])
        self.assertLess(f.synapses.weight[0],.2)

    def test_coincident_has_no_directional_credit(self):
        f=spike(stdp_enabled=True,stdp_rate=.05,learning_rate=0,decay=0)
        f.synapses.add(0,1,.2)
        x=np.zeros(16); x[:2]=.2; f.step(x)
        self.assertEqual(f.synapses.weight[0],.2)

    def test_timing_off_and_frozen_steps(self):
        self.assertEqual(train_order([0,1],False).synapses.weight[0],.2)
        f=spike(stdp_enabled=True,stdp_rate=.05,learning_rate=0,decay=0)
        f.synapses.add(0,1,.2)
        for cell in [0,1]:
            x=np.zeros(16); x[cell]=.2; f.step(x,learn=False)
        f.learn()
        self.assertEqual(f.synapses.weight[0],.2)
        self.assertTrue(np.all(f.synapses.timing_credit==0))

    def test_delayed_reward_eligibility_and_expiry(self):
        def reinforce(delay):
            f=spike(learning_rate=0,decay=0)
            f.synapses.add(0,1,.2)
            for cell in [0,1]:
                x=np.zeros(16); x[cell]=.2; f.step(x,learn=False)
            for _ in range(delay): f.step(learn=False)
            f.learn(reward_error=.7)
            return f.synapses.weight[0]
        self.assertGreater(reinforce(0),reinforce(5))
        self.assertGreater(reinforce(5),reinforce(100))
        self.assertAlmostEqual(reinforce(100),.2,places=4)

    def test_timing_polarity_and_budget(self):
        f=spike(stdp_enabled=True,stdp_rate=1,learning_rate=0,decay=0,weight_budget=.3)
        f.types[0]=1; f.synapses.add(0,1,-.2)
        for _ in range(50):
            for cell in [0,1]:
                x=np.zeros(16); x[cell]=.2; f.step(x)
        self.assertLessEqual(f.synapses.weight[0],0)
        self.assertLessEqual(abs(f.synapses.weight[0]),.3)
        f.check_invariants()


if __name__=='__main__': unittest.main()
