import unittest

from rcpu.phase_evidence import (
    evaluate_held_out, fit_phase_conditioned_transitions,
    fit_state_only_transitions,
)


class PhaseEvidenceTests(unittest.TestCase):
    def test_phase_context_resolves_state_only_ambiguity(self):
        samples = [
            (0, 5), (1, 7), (2, 5), (3, 9), (0, 5), (1, 7),
        ]
        phase_model = fit_phase_conditioned_transitions(samples, 4, training_count=4)
        state_model = fit_state_only_transitions(samples, 4, training_count=4)
        self.assertEqual(phase_model.predict(0, 5), 7)
        self.assertEqual(phase_model.predict(2, 5), 9)
        self.assertIsNone(state_model.predict(5))

    def test_held_out_score_reports_unknowns_separately(self):
        samples = [(0, 5), (1, 7), (2, 5), (3, 9), (0, 5), (1, 7)]
        model = fit_phase_conditioned_transitions(samples, 4, training_count=4)
        report = evaluate_held_out(model, samples, start_index=3, modulus=4)
        self.assertEqual(report["held_out_transitions"], 2)
        self.assertEqual(report["resolved_transitions"], 1)
        self.assertEqual(report["unresolved_transitions"], 1)
        self.assertEqual(report["accuracy_on_resolved"], 1.0)

    def test_conflicting_phase_state_key_becomes_ambiguous(self):
        samples = [(0, 1), (1, 2), (0, 1), (2, 3)]
        model = fit_phase_conditioned_transitions(samples, 4)
        self.assertIsNone(model.predict(0, 1))

    def test_invalid_phase_or_training_window_rejected(self):
        with self.assertRaises(ValueError):
            fit_phase_conditioned_transitions([(4, 1), (0, 2)], 4)
        with self.assertRaises(ValueError):
            fit_phase_conditioned_transitions([(0, 1), (1, 2)], 4, training_count=1)


if __name__ == "__main__":
    unittest.main()
