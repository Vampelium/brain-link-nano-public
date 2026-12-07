import unittest

from backend.cpe.protocol import CognitiveSignalRouter
from backend.cpe.state import CandidateSolution, GlobalCognitiveState
from backend.cpe.subsystems import (
    BrainAction,
    BrainAttention,
    BrainComm,
    BrainExecutive,
    BrainImagine,
    BrainLanguage,
    BrainLearn,
    BrainLogic,
    BrainMemory,
    BrainReason,
    BrainReflect,
    BrainSkill,
    BrainSocial,
    BrainWorld,
)


class TestCPESubsystems(unittest.TestCase):
    def test_comm_and_language_separation_and_vocab_learning(self):
        comm = BrainComm(seed=1)
        lang = BrainLanguage(seed=2)
        router = CognitiveSignalRouter(seed=3)

        v0 = comm.encoding_verbosity
        comm.apply_feedback("human", understood=False, clarity_score=0.2)
        self.assertGreater(comm.encoding_verbosity, v0)

        sig = comm.encode_external("Define blicket as magnetic metal.", router, tick=1, cycle=1)
        frame = lang.interpret(sig.payload, context_id="ctx-1")
        self.assertIn("blicket", frame["learned_words"])
        self.assertIn("blicket", lang.learned_lexicon)
        self.assertNotIn("blicket", lang.seed_lexicon)

        # Polysemy disambiguation by context
        lang.acquire_word("bank", concept="concept:river_edge", context="nature")
        lang.acquire_word("bank", concept="concept:financial_vault", context="finance")
        self.assertEqual(lang.lookup_word("bank", context="nature")["concept"], "concept:river_edge")
        self.assertEqual(lang.lookup_word("bank", context="finance")["concept"], "concept:financial_vault")

        sim_text = lang.realize_response(
            status="completed", answer=["a", "b"], strategy="creative", provenance="simulated", confidence=0.8, simulated=True
        )
        self.assertTrue(sim_text.startswith("[Simulated]"))

    def test_memory_seven_stores_interference_and_consolidation(self):
        mem = BrainMemory(seed=4, wm_limit=3)
        for i in range(5):
            mem.store_working(f"w{i}", i, concepts=[f"c{i}"], strength=0.5 + 0.05 * i, tick=i)
        self.assertEqual(len(mem.working), 3)
        self.assertGreaterEqual(len(mem.short_term), 2)

        # Conflicting outcomes on overlapping cues trigger interference discriminator isolation.
        mem.store_episode(cues=["mushroom", "biome=forest", "cap=red"], action="eat", outcome="sick", reward=-0.8, tick=1)
        mem.store_episode(cues=["mushroom", "biome=forest", "cap=brown"], action="eat", outcome="nourished", reward=0.8, tick=2)
        self.assertGreaterEqual(mem.interference_events, 1)

        hits_brown = mem.retrieve(["mushroom", "biome=forest", "cap=brown"], current_tick=3, stores=("episodic",))
        self.assertEqual(hits_brown[0]["record"]["outcome"], "nourished")

        mem.store_short_term("important discovery", concepts=["fusion"], importance=0.85, tick=3)
        cons = mem.consolidate(current_tick=4)
        self.assertGreaterEqual(cons["promoted_ltm"], 1)
        mem.store_procedural("proc-1", ["step_a", "step_b"], ["cue_x"], tick=4)
        snap = mem.snapshot()["counts"]
        self.assertEqual(snap["procedural"], 1)
        self.assertGreaterEqual(snap["associative_nodes"], 2)

    def test_attention_and_executive_replanning(self):
        att = BrainAttention(seed=5, top_k_focus=2)
        router = CognitiveSignalRouter(seed=5)
        s_rel = router.create_signal(
            source="language", destination="attention", classification="interpretation",
            associated_concepts=["target_key"], priority=0.9, activation_strength=0.85,
        )
        s_dist = router.create_signal(
            source="comm", destination="attention", classification="observation",
            associated_concepts=["noise"], payload={"distractor": True}, priority=0.2, activation_strength=0.2,
        )
        selected, _, _ = att.evaluate_signals([s_rel, s_dist], ["target_key"], task_type="logic")
        self.assertIn(s_rel, selected)
        self.assertGreater(att.subsystem_gains["logic"], att.subsystem_gains["social"])

        att.on_outcome(False, "bad_strat")
        shift = att.on_outcome(False, "bad_strat")
        self.assertTrue(shift["shifted"])

        exec_sub = BrainExecutive(seed=6)
        state = GlobalCognitiveState()
        goals = exec_sub.form_and_decompose_goals(
            {"goal": {"description": "master", "subgoals": ["step1", "step2"]}, "task_type": "planning"},
            state,
        )
        self.assertEqual(len(goals), 3)
        ready = exec_sub.ready_goals(state)
        # Subgoal 2 depends on subgoal 1, so subgoal 2 is not ready yet!
        ready_ids = {g.goal_id for g in ready}
        self.assertIn(goals[1].goal_id, ready_ids)
        self.assertNotIn(goals[2].goal_id, ready_ids)

        replan_res = exec_sub.replan(state, failed_action="jammed_door")
        self.assertTrue(replan_res["replanned"])
        self.assertIn("jammed_door", state.active_goals[0].target_predicate["avoid_actions"])

    def test_reason_and_logic_learned_vs_programmed(self):
        reason = BrainReason(seed=7)
        # Multi-hop deduction + Modus Tollens + insufficient info
        facts = [
            {"subject": "a", "relation": "gt", "object": "b"},
            {"subject": "b", "relation": "gt", "object": "c"},
            {"subject": "c", "relation": "gt", "object": "d"},
        ]
        ded = reason.deduce({"subject": "a", "relation": "gt", "object": "d"}, facts)
        self.assertEqual(ded["status"], "proved")
        self.assertIs(ded["answer"], True)

        insuf = reason.deduce({"subject": "a", "relation": "gt", "object": "z"}, facts)
        self.assertEqual(insuf["status"], "insufficient_information")
        self.assertIsNone(insuf["answer"])

        # Analogical structure mapping
        an = reason.analogize(
            [("heart", "pumps", "blood")],
            [("compressor", "pumps", "coolant")],
            ("compressor", "pumps", "?"),
        )
        self.assertEqual(an["answer"], "coolant")

        # Logic: distinguish programmed primitives from compositional learned operations
        logic = BrainLogic(seed=8)
        prim_res = logic.execute_operation("add", 3, 4)
        self.assertEqual(prim_res["provenance"], "programmed")

        syn1 = logic.synthesize_learned_operation("double_plus_3", [(1, 5), (2, 7), (5, 13)])
        self.assertTrue(syn1["synthesized"])
        self.assertEqual(syn1["origin"], "learned")
        learned_res = logic.execute_operation("double_plus_3", 10)
        self.assertEqual(learned_res["value"], 23)
        self.assertEqual(learned_res["provenance"], "learned")

        # Compose a second operation on top of previously learned `double_plus_3`!
        syn2 = logic.synthesize_learned_operation("neg_dp3", [(1, -5), (2, -7), (5, -13)])
        self.assertTrue(syn2["synthesized"])
        self.assertEqual(logic.execute_operation("neg_dp3", 4)["value"], -11)

        csp = logic.solve_constraints({"x": [1, 2, 3, 4], "y": [1, 2, 3, 4]}, ["x + y == 6", "x > y"])
        self.assertEqual(csp["solution"], {"x": 4, "y": 2})
        self.assertTrue(csp["verified"])

    def test_imagine_simulation_quarantine_and_sandbox_security(self):
        world = BrainWorld(seed=9)
        world.observe_facts([{"subject": "door", "relation": "state", "object": "closed", "origin": "observed"}])
        # Attempt to inject a simulated fact into BrainWorld — must be ignored!
        world.observe_facts([{"subject": "door", "relation": "state", "object": "open", "origin": "simulated"}])
        self.assertEqual(world.beliefs["door|state"]["object"], "closed")

        world.record_transition({"door": "closed"}, "unlock", {"door": "open"}, reward=0.8)
        imagine = BrainImagine(seed=10)
        rollout = imagine.simulate_plan({"door": "closed"}, ["unlock"], world, goal_conditions={"door": "open"})
        self.assertTrue(rollout["is_simulation"])
        self.assertEqual(rollout["provenance"], "simulated")
        self.assertTrue(rollout["goal_satisfied"])

        cf = imagine.counterfactual({"door": "closed"}, "wait", 0.0, ["unlock"], world)
        self.assertEqual(cf["provenance"], "simulated")
        self.assertEqual(cf["better_alternatives"][0]["alternative_action"], "unlock")

        action = BrainAction(seed=11, max_sandbox_steps=100)
        # Valid sandbox computation
        ok_cand = CandidateSolution(
            candidate_id="sb-ok", proposer="logic", strategy="math", action_type="sandbox_code",
            operations=[{"code": "result = sum(x * 2 for x in nums)", "inputs": {"nums": [1, 2, 3]}}],
            verified=True,
        )
        ok_out = action.execute(ok_cand)
        self.assertTrue(ok_out["executed"])
        self.assertEqual(ok_out["output"], 12)

        # Sandbox blocks imports
        bad_import = CandidateSolution(
            candidate_id="sb-imp", proposer="logic", strategy="math", action_type="sandbox_code",
            operations=[{"code": "import os\nresult = 1"}],
        )
        imp_out = action.execute(bad_import)
        self.assertFalse(imp_out["executed"])
        self.assertEqual(imp_out["status"], "execution_error")

        # Sandbox halts infinite loops via fuel limit
        inf_loop = CandidateSolution(
            candidate_id="sb-inf", proposer="logic", strategy="math", action_type="sandbox_code",
            operations=[{"code": "x = 0\nwhile True:\n    x += 1\nresult = x"}],
        )
        inf_out = action.execute(inf_loop)
        self.assertFalse(inf_out["executed"])
        self.assertIn("fuel limit", inf_out["error"])

        # Permission gate blocks unapproved action types
        unauth = CandidateSolution(
            candidate_id="sb-unauth", proposer="action", strategy="hack", action_type="shell_exec",
        )
        perm_out = action.execute(unauth)
        self.assertEqual(perm_out["status"], "permission_denied")

    def test_skill_composition_and_social_perspective_isolation(self):
        skill_sub = BrainSkill(seed=12, min_support=2)
        for i in range(2):
            skill_sub.observe_successful_sequence(["align", "weld"], [f"entity=plate_{i}", "job=hull"], reward=0.9, tick=i)
            skill_sub.observe_successful_sequence(["polish", "coat"], [f"entity=plate_{i}", "job=finish"], reward=0.8, tick=i)

        self.assertIn("cskill_align_weld", skill_sub.acquired_skills)
        comp = skill_sub.compose_skills("cskill_align_weld", "cskill_polish_coat", new_id="cskill_full_hull")
        self.assertEqual(comp["operations"], ["align", "weld", "polish", "coat"])
        self.assertEqual(comp["origin"], "acquired_skill")

        matches = skill_sub.match_skills(["entity=unseen_beam_99", "job=hull"])
        self.assertTrue(matches)

        # Social false-belief & intention conflict uncertainty
        social = BrainSocial(seed=13)
        social.process_social_events([
            {"type": "observe_location", "agent": "maya", "object": "key", "location": "desk"},
            {"type": "leave", "agent": "maya"},
            {"type": "move_object", "actor": "leo", "object": "key", "location": "pocket"},
        ])
        self.assertEqual(social.query_participant_belief("maya", "key")["belief"], "desk")
        self.assertEqual(social.query_participant_belief("leo", "key")["belief"], "pocket")

        social.process_social_events([
            {"type": "statement", "agent": "leo", "intent": "cooperate", "observed_action": "defect"}
        ])
        self.assertGreater(social.participants["leo"]["intent_uncertainty"], 0.65)


if __name__ == "__main__":
    unittest.main()
