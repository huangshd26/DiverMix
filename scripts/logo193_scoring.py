"""Author EM semantics with an explicit dispatch extension for the new tasks."""
import ast
import hashlib
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'vendor/LoGo/utils/model.py'
EXPECTED_SHA='d24efc962dd8fe64f08ebe2ca4cde003a0946461a35471b06683062c8bffa469'
QA={'adversarial_qa','duorc','quoref','web_questions'}
EM={'dream','race','quail','sciq','qasc','quarel','social_i_qa','amazon_polarity','bbh'}


def load_scorer():
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()==EXPECTED_SHA
    tree=ast.parse(SOURCE.read_text())
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='eval_single')
    namespace={'EVAL_METHOD_DICT':{**{k:'em_multi' for k in QA},**{k:'em' for k in EM}}}
    exec(compile(ast.Module(body=[fn],type_ignores=[]),str(SOURCE),'exec'),namespace)
    return namespace['eval_single']


SCORER=load_scorer()


def score(decoded,completion,task):
    first=(decoded.strip().splitlines() or [''])[0]
    if task.split('.')[0] in QA:
        assert isinstance(completion,list) and completion and all(isinstance(v,str) and v for v in completion)
        primary=SCORER(first,(completion[0],),task)
        sensitivity=SCORER(first,completion,task)
    else:
        assert isinstance(completion,str) and completion
        primary=sensitivity=SCORER(first,completion,task)
    return dict(primary=primary,all_alias_sensitivity=sensitivity,scored_text=first)
