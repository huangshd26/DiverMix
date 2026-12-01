"""Integration boundaries: distinct histories, new score namespace and native sampler."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import run_jev_request_fit_v3_1200 as experiment
import run_jev_request_fit_v3_score1200 as scoring


class ExperimentTests(unittest.TestCase):
    def test_registration_preserves_all_history_and_core_controls(self):
        self.assertEqual(len(experiment.ALL),16)
        self.assertEqual(len(set(experiment.ALL)),16)
        self.assertEqual(set(experiment.LABELS),set(experiment.ALL))
        self.assertEqual(experiment.location(experiment.METHOD),scoring.OUT)
        self.assertTrue(all(experiment.location(m)!=scoring.OUT for m in experiment.COMPARATORS))
        self.assertEqual(len(experiment.CORE),4)

    def test_transient_retry_never_retries_credit_auth_or_model_drift(self):
        for message in ['401 Unauthorized','402 credits exhausted','403 Forbidden','actual model version drift']:
            self.assertFalse(scoring.transient(RuntimeError(message)))
        for message in ['timeout','HTTP 429','503 service unavailable']:
            self.assertTrue(scoring.transient(RuntimeError(message)))


if __name__=='__main__':unittest.main()
