"""GPU changes must preserve the original, already-billed Score provenance."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import run_choice_dpp_b095_fit_score1200_gpu0 as run


class FitGPU0ExecutionTests(unittest.TestCase):
    def source(self, root):
        source = root/'original'; source.mkdir(); out = root/'gpu1'; out.mkdir()
        for folder in ['decisions', 'routing/request/calls']:
            (source/folder).mkdir(parents=True, exist_ok=True)
        run.save(source/'protocol.json', dict(original_score_namespace=True))
        run.save(source/'host_score_passed.json', dict(passed=True))
        for name in ['routing_audit.json', 'score_replay_audit.json']:
            run.save(source/name, dict(passed=True))
        for name in ['mixtures.json', 'routing_manifest.json', 'api_environment.json']:
            run.save(source/name, dict(original_payload=name))
        run.save(source/'decisions/request.json', dict(score=3.17, protocol='original'))
        run.save(source/'routing/request/calls/raw.json', dict(raw='original API response'))
        return source, out

    def test_import_keeps_all_original_bytes_and_source_hashes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); source, out = self.source(root)
            p = dict(score_source_protocol_sha256=run.sha(source/'protocol.json'))
            with patch.multiple(run, ROOT=root, OUT=out, SCORE_SOURCE=source), \
                 patch.object(run, 'verify', return_value=p), patch.object(run, 'verify_routing'):
                run.import_routing()
            manifest = run.read(out/'routing_import.json')
            self.assertEqual(manifest['additional_api_calls'], 0)
            self.assertEqual((out/'decisions/request.json').read_bytes(), (source/'decisions/request.json').read_bytes())
            self.assertEqual((out/'routing/request/calls/raw.json').read_bytes(), (source/'routing/request/calls/raw.json').read_bytes())
            for name, value in manifest['files'].items(): self.assertEqual(run.sha(root/name), value)

    def test_changed_score_protocol_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); source, out = self.source(root)
            with patch.multiple(run, ROOT=root, OUT=out, SCORE_SOURCE=source), \
                 patch.object(run, 'verify', return_value=dict(score_source_protocol_sha256='other')):
                with self.assertRaises(AssertionError): run.import_routing()
            self.assertFalse((out/'mixtures.json').exists())

    def test_score_replay_gate_is_required(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); source, out = self.source(root)
            run.save(source/'host_score_passed.json', dict(passed=False))
            p = dict(score_source_protocol_sha256=run.sha(source/'protocol.json'))
            with patch.multiple(run, ROOT=root, OUT=out, SCORE_SOURCE=source), patch.object(run, 'verify', return_value=p):
                with self.assertRaises(AssertionError): run.import_routing()
            self.assertFalse((out/'mixtures.json').exists())


if __name__ == '__main__': unittest.main()
