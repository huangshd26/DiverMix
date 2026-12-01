"""Validated README-v3 routing view. Offline metadata/results never enter prompts."""
import json
from pathlib import Path
from jev_semantic_router import load_pool as load_legacy_pool,file_sha,digest
VERSION='readme-v3'
def load_pool(root):
 root=Path(root);folder=root/'data/jev_expert_cards/readme_v3'
 original,metadata=load_legacy_pool(root)
 manifest=json.loads((folder/'manifest.json').read_text())
 if file_sha(folder/'expert_cards.json')!=manifest['cards_sha256']:raise ValueError('Changed v3 cards')
 if file_sha(folder/'source_manifest.json')!=manifest['source_manifest_sha256']:raise ValueError('Changed source manifest')
 records=json.loads((folder/'expert_cards.json').read_text());cards={c['expert_id']:c for c in records}
 if len(records)!=193 or set(cards)!=set(original):raise ValueError('V3 pool mismatch')
 assets={e['expert_id']:e for e in metadata['assets']};readmes={r['expert_id']:r for r in manifest['readmes']}
 selected={}
 for eid,c in cards.items():
  for key in ['asset_id','asset_sha256','config_sha256']:
   if c[key]!=assets[eid][key]:raise ValueError('V3 asset mismatch')
  doc=root/c['readme_path']
  if readmes[eid]['path']!=c['readme_path'] or file_sha(doc)!=readmes[eid]['sha256']:raise ValueError('README hash mismatch')
  text=doc.read_text()
  if text.count('<!-- JEV_ROUTING_START -->')!=1 or text.count('<!-- JEV_ROUTING_END -->')!=1:raise ValueError('Ambiguous routing boundary')
  section=text.split('<!-- JEV_ROUTING_START -->')[1].split('<!-- JEV_ROUTING_END -->')[0].strip()
  if section!=c['description']:raise ValueError('README routing section mismatch')
  selected[eid]=dict(expert_id=eid,description=section)
 metadata.update(legacy_cards_sha256=metadata['cards_sha256'],cards_sha256=file_sha(folder/'expert_cards.json'),card_version=VERSION,card_hashes={eid:digest(c) for eid,c in cards.items()},readme_manifest_sha256=file_sha(folder/'manifest.json'),routing_fields=['expert_id','description'])
 return selected,metadata
