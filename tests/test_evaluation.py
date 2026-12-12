import unittest
from copy import deepcopy

from pipeline.evaluate import DEFAULT_CASES, DEFAULT_MODEL, evaluate_file, load_cases, ranking_metrics
from pipeline.validate import DEFAULT_THRESHOLD, validate_report


class RankingMetricsTest(unittest.TestCase):
    def test_precision_at_relevant_positions(self):
        result = ranking_metrics(['c', 'a', 'd', 'b'], ['a', 'b', 'e'])
        self.assertAlmostEqual(result['ap7'], (1 / 2 + 2 / 4) / 3)
        self.assertAlmostEqual(result['recall7'], 2 / 3)
        self.assertTrue(result['hit7'])

    def test_a_repeated_product_does_not_create_an_extra_hit(self):
        result = ranking_metrics(['a', 'a', 'b'], ['a', 'b'])
        self.assertAlmostEqual(result['ap7'], (1 + 2 / 3) / 2)
        self.assertEqual(result['recall7'], 1)


class EvaluationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = evaluate_file(DEFAULT_CASES, DEFAULT_MODEL)
        cls.negative = evaluate_file(DEFAULT_CASES, DEFAULT_MODEL, negative_control=True)

    def test_invalid_cases_are_checked_separately_from_ranking(self):
        cases, digest = load_cases(DEFAULT_CASES)
        self.assertEqual(self.report['eval_sha256'], digest)
        self.assertEqual(len(cases), 15)
        for metrics in self.report['metrics'].values():
            self.assertEqual(metrics['ranking_cases'], 8)
            self.assertEqual(metrics['invalid_cases'], 4)
            self.assertEqual(metrics['contract_passed'], metrics['contract_cases'])
        for case in self.report['cases']:
            if case['category'] == 'invalid':
                self.assertEqual(case['candidate']['status'], 422)
                self.assertNotIn('ap7', case['candidate'])

    def test_current_model_passes_and_reverse_ranking_is_blocked(self):
        gate = validate_report(self.report)
        blocked = validate_report(self.negative)
        self.assertTrue(gate['passed'])
        self.assertFalse(blocked['passed'])
        self.assertEqual(gate['eval_sha256'], blocked['eval_sha256'])
        self.assertEqual(gate['model_sha256'], blocked['model_sha256'])
        self.assertEqual(gate['threshold'], blocked['threshold'])
        self.assertGreaterEqual(gate['map7'], DEFAULT_THRESHOLD)
        self.assertLess(blocked['map7'], DEFAULT_THRESHOLD)
        self.assertTrue(blocked['checks']['contracts'])

    def test_broken_contract_blocks_promotion_at_a_passing_map(self):
        report = deepcopy(self.report)
        report['metrics']['candidate']['contract_passed'] -= 1
        gate = validate_report(report)
        self.assertTrue(gate['checks']['minimum_map7'])
        self.assertFalse(gate['checks']['contracts'])
        self.assertFalse(gate['passed'])

    def test_incomplete_metric_result_cannot_pass(self):
        report = deepcopy(self.report)
        report['metrics']['candidate']['map7'] = float('nan')
        with self.assertRaises(ValueError):
            validate_report(report)


if __name__ == '__main__':
    unittest.main()
