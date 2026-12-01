"""Offline freeze/verify of the user-approved Kernel Tw=.75 method; no generation/API."""
import argparse
import json
from pathlib import Path
import numpy as np
import run_kernel_weight_temperature1200 as run
from kernel_weight_temperature import coefficients

ROOT=Path(__file__).resolve().parents[1]
PROFILE='configs/jev_choice_dpp_kernel_tw075_v1.json'
POINTER='configs/jev_current_method.json'
MANIFEST=ROOT/'reports/jev_choice_dpp_kernel_tw075_v1_freeze/manifest.json'
DOCS=['docs/jev_kernel_tw075_frozen_method.md','docs/jev_semantic_routing_composition.md',
      'docs/Jev_DPP_Adaptive_LoRA_Composition_Research_Plan','docs/jev_semantic_implementation.md',
      'docs/main_idea.md',
      'docs/archive/jev_semantic_routing_composition_before_kernel_tw075_20261109.md',
      'docs/archive/Jev_DPP_Adaptive_LoRA_Composition_Research_Plan_before_kernel_tw075_20261109.md',
      'docs/archive/jev_semantic_implementation_before_kernel_tw075_20261109.md']

def validate():
 pointer=run.read(ROOT/POINTER);p=run.read(ROOT/PROFILE)
 assert pointer['profile']==PROFILE and pointer['method_version']==p['version']
 assert pointer['status']==p['status']=='frozen'
 assert p['version']=='jev-choice-dpp-kernel-tw075-v1'
 assert p['selection']['rho']==16 and p['selection']['eta']==1 and p['selection']['beta']==.95
 assert p['weights']['temperature']==.75 and p['weights']['variant']=='kernel_only'
 for k in ['choice_probability_multiplier','score_inputs','uniform_blending','delete_experts','expert_norm_division']:
  assert p['weights'][k] is False,k
 assert p['weights']['score_api_calls']==p['weights']['noul_calls']==0
 assert p['composition']['fusion'] is False and p['composition']['preserve_native_update_magnitude'] is True
 assert p['evidence']['independent_generalization_confirmed'] is False
 run.configure(.75);protocol=run.verify(True);r=run.OUT
 assert str(r.relative_to(ROOT))==p['evidence']['root'] and run.METHOD==p['evidence']['method']
 assert run.sha(r/'protocol.json')==p['evidence']['protocol_sha256']
 assert p['reproduction']['generation']==protocol['generation']
 for key in ['pool_sha256','cards_sha256']:assert p['pool'][key]==protocol[key]
 for f in ['completion_audit.json','independent_completion_audit.json','adaptation_passed.json','preflight/passed.json']:
  assert run.read(r/f)['passed'],f
 assert run.read(r/run.METHOD/'done.json')['samples']==1200
 actual=run.read(r/'mixtures.json');base=run.read(run.REFERENCE/'mixtures.json');members=0
 for rid,m in actual.items():
  old=base[rid]
  assert m['indices']==old['indices'] and m['expert_ids']==old['expert_ids'] and m['k']==old['k']
  assert m['weights']==coefficients(old['conditional_novelty'],old['weights'],.75)
  assert len(m['weights'])==m['k'] and min(m['weights'])>0 and np.isclose(sum(m['weights']),1.)
  assert m['weight_temperature']==.75 and 'scores' not in m
  members+=m['k']
 assert len(actual)==1200 and members==16891
 summary=run.read(r/'summary.json');assert p['evidence']['metrics']==summary['totals'][run.METHOD]
 # Capture the transitive scientific code/assets and immutable evidence, not only
 # the new pointer. Large historical records are checked by run.verify above.
 hashes=dict(protocol['source_sha256'])
 for name in protocol['files']:hashes[str((r/name).relative_to(ROOT))]=run.sha(r/name)
 for name in ['protocol.json','summary.json','completion_audit.json','independent_completion_audit.json','adaptation_passed.json','preflight/passed.json',run.METHOD+'/done.json']:
  hashes[str((r/name).relative_to(ROOT))]=run.sha(r/name)
 for name in [PROFILE,POINTER,'scripts/verify_jev_final_method.py',*DOCS]:hashes[name]=run.sha(ROOT/name)
 return dict(passed=True,version=p['version'],approved_date=p['approved_date'],requests=1200,members=members,
             weight_temperature=.75,score_calls=0,new_generations=0,metrics=p['evidence']['metrics'],
             scientific_and_document_sha256=hashes)

def main():
 parser=argparse.ArgumentParser();g=parser.add_mutually_exclusive_group(required=True)
 g.add_argument('--freeze',action='store_true');g.add_argument('--verify',action='store_true');a=parser.parse_args()
 if a.verify:
  frozen=run.read(MANIFEST)
  for n,h in frozen['scientific_and_document_sha256'].items():assert run.sha(ROOT/n)==h,n
 result=validate()
 if a.freeze:
  assert not MANIFEST.exists(),'A frozen version cannot be overwritten'
  run.save(MANIFEST,result)
 else:assert result==frozen,'Frozen profile/evidence changed'
 print(json.dumps({k:v for k,v in result.items() if k!='scientific_and_document_sha256'},ensure_ascii=False))

if __name__=='__main__':main()
