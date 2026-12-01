"""Choice-specific expert interfaces; preserve193 asset identities, no grouping."""
import json,re
from jev_readme_cards import load_pool
from jev_semantic_router import choice_question,file_sha
VERSION='choice-specific-public-interface-v1'
def load_choice_cards(root):
 original,meta=load_pool(root);records=json.loads((root/'data/jev_expert_cards/readme_v3/expert_cards.json').read_text());cards={};sources={}
 for c in records:
  eid=c['expert_id'];f=root/'data/jev_expert_cards/readme_v3/provenance'/(eid+'.json');p=json.loads(f.read_text());sources[str(f.relative_to(root))]=file_sha(f)
  assert file_sha(root/p['source_path'])==p['source_sha256'];sources[p['source_path']]=p['source_sha256']
  parts=[original[eid]['description'],'Public task dataset/subset: '+p['dataset'],'Public template name: '+p['template_name']]
  for v in p['public_template_variants']:
   inp,out=v['input_template'],v['output_template'];pattern=r'^\s*\{%\s*if\s+metadata\.split\s*!=\s*[\"\x27]test[\"\x27]\s*%\}'
   if re.match(pattern,inp):
    assert re.search(r'\{%\s*endif\s*%\}\s*$',out)
    inp=re.sub(pattern,'',inp,count=1);out=re.sub(r'\{%\s*endif\s*%\}\s*$','',out,count=1)
   parts+=['Public-template input instruction (unrendered placeholders):\n'+inp.strip(),'Public-template output expression (unrendered placeholders):\n'+out.strip()]
  if p['answer_choices'] is not None:parts.append('Public-template answer choices: '+p['answer_choices'])
  cards[eid]=dict(expert_id=eid,description='\n\n'.join(parts))
 assert len(cards)==193 and len({c['description'] for c in cards.values()})==193
 return cards,meta,sources

def ask_choice(backend,request,cards):
 if len(cards)!=193:raise ValueError('Exactly193 independent adapter options required')
 state={'request':request};questions=choice_question(cards)
 if not backend.fits(state,questions):raise ValueError('Whole193 Choice exceeds budget; no grouping or truncation allowed')
 answer=backend.ask(state,questions,'choice_whole_pool')['order'];p=answer['probabilities']
 if set(p)!=set(cards):raise ValueError('Incomplete193 probability result')
 return dict(probabilities=p,order=sorted(p,key=lambda eid:(-p[eid],eid)),returned_choice=answer.get('choice'),positive_expert_ids=sorted(eid for eid,v in p.items() if v>0))
