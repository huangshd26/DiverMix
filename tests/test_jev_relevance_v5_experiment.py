"""Three fixed temperatures, full old controls, sampler and audit regression."""
import ast
import json
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
import run_jev_relevance_v5_temperatures1200 as run
import run_jev_relevance_v5_score1200 as scoring
import audit_jev_relevance_v5_temperatures1200 as auditor
import continue_jev_relevance_v5_temperatures1200 as ctl
from jev_dpp_relevance_v5 import prepare_score_inputs,QUESTION


class ExperimentTests(unittest.TestCase):
 def tearDown(self):run.configure(1.)

 def test_distinct_outputs_and_all_twenty_frozen_controls(self):
  outputs=set();methods=set()
  for t in [1.,1.5,2.]:
   run.configure(t);outputs.add(run.OUT);methods.add(run.METHOD)
   self.assertEqual(len(set(run.ALL)),21);self.assertEqual(run.location(run.METHOD),run.OUT)
   self.assertEqual(len(run.CORE),9)
   self.assertTrue(all(run.history_location(m).is_dir() for m in run.COMPARATORS))
  self.assertEqual(len(outputs),3);self.assertEqual(len(methods),3)
  self.assertTrue(all('v5' in str(p) for p in outputs))

 def test_explicit_path_import_available_to_independent_final_audit(self):
  self.assertIs(auditor.Path,Path)
  for t in [1.,1.5,2.]:
   auditor.configure(t);self.assertEqual(auditor.OUT,run.OUT)

 def test_preflight_is_uniform_and_has_no_quality_or_cap_gate(self):
  cfg=json.loads(scoring.CONFIG.read_text());self.assertEqual(cfg['smoke']['request_count'],10)
  self.assertTrue(cfg['smoke']['no_expected_case_score_or_quality_gate'])
  cards=json.loads((scoring.SOURCE/'cards.json').read_text());requests=json.loads((scoring.SOURCE/'requests.json').read_text())
  selections=json.loads((scoring.SOURCE/'selections.json').read_text());mapping=json.loads((scoring.SOURCE/'mapping.json').read_text())
  ids=list(dict.fromkeys([max(selections,key=lambda r:selections[r]['k']),max(requests,key=lambda r:len(r['request']))['request_id']]+
   [mapping[t][i] for t,i in [('bbh.navigate',15),('qasc.default',7),('dbpedia_14.dbpedia_14',16),('amazon_polarity.amazon_polarity',20),
    ('bbh.web_of_lies',0),('adversarial_qa.droberta',18),('quail.default',6),('duorc.SelfRC',38)]]))
  self.assertEqual(len(ids),10);by_id={r['request_id']:r['request'] for r in requests}
  for rid in ids:
   for payload in prepare_score_inputs(by_id[rid],selections[rid]['expert_ids'],cards).values():
    self.assertEqual(set(payload['state']),{'request','target_expert'})
    self.assertEqual(len(payload['questions'][QUESTION]['criteria']),5)

 def test_scope_and_environment_match_existing_matched_rng_experiment(self):
  cfg=json.loads(scoring.CONFIG.read_text());self.assertEqual(cfg['temperatures'],[1.,1.5,2.])
  old=json.loads((run.V4_ROOTS[run.V4_METHODS[-1]]/'protocol.json').read_text())
  self.assertEqual(cfg['generation'],old['generation'])
  self.assertEqual(cfg['formal_requests_per_temperature']*3,3600)
  self.assertEqual(cfg['unique_selected_targets'],16891)
  self.assertEqual(len(run.COMPARATORS)*1200,24000)
  self.assertFalse(cfg['delete_experts']);self.assertFalse(cfg['uniform_blending']);self.assertFalse(cfg['expert_norm_division'])

 def test_supervisor_arm_paths_and_methods_align(self):
  for t in run.TEMPERATURES:
   run.configure(t);self.assertEqual(ctl.armroot(t),run.OUT);self.assertEqual(ctl.method(t),run.METHOD)

 def test_new_scripts_compile_and_score_has_no_semantic_extractor_dependency(self):
  for name in scoring.NEW+['scripts/jev_dpp_relevance_v5.py']:
   if name.endswith('.py'):compile((ROOT/name).read_text(),name,'exec')
  tree=ast.parse((ROOT/'scripts/jev_dpp_relevance_v5.py').read_text())
  imports=[n.module or '' for n in ast.walk(tree) if isinstance(n,ast.ImportFrom)]
  self.assertFalse(any('request_semantics' in x or 'request_contract' in x for x in imports))
  self.assertFalse(hasattr(scoring,'scale_controls'))


if __name__=='__main__':unittest.main()
