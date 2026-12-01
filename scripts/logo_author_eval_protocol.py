"""Public LoGo evaluation semantics, independent of model loading.

This reproduces the released batch=1 code, including its list-label collation
quirk. It does not establish which unpublished labels/prompts produced Table 1.
"""
import ast
import hashlib
from pathlib import Path

AUTHOR_MODEL_SHA256 = 'd24efc962dd8fe64f08ebe2ca4cde003a0946461a35471b06683062c8bffa469'


def first_line(decoded):
    text = decoded.strip()
    return (text.splitlines() or [text])[0]


def batch1_label(completion):
    """Label consumed by zip(batch_outputs, labels) after default_collate.

    For one example with ['canonical', 'alias'], labels is
    [('canonical',), ('alias',)] and only ('canonical',) reaches eval_single.
    A string stays a string; em_multi then iterates its characters, as upstream.
    """
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion and all(isinstance(x, str) for x in completion):
        return (completion[0],)
    raise ValueError('Expected a string or nonempty flat list of strings')


def load_author_scorer(root):
    """Compile the unchanged upstream function without loading model modules."""
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
    from rouge_score import rouge_scorer

    path = Path(root) / 'vendor/LoGo/utils/model.py'
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != AUTHOR_MODEL_SHA256:
        raise ValueError('LoGo source hash differs from the audited release')
    tree = ast.parse(payload, filename=str(path))
    keep = [node for node in tree.body if
            isinstance(node, ast.FunctionDef) and node.name == 'eval_single' or
            isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'EVAL_METHOD_DICT' for t in node.targets)]
    namespace = dict(sentence_bleu=sentence_bleu, SmoothingFunction=SmoothingFunction,
                     rouge_scorer=rouge_scorer)
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(path), 'exec'), namespace)
    return namespace['eval_single']


def score_decoded(decoded, completion, dataset, scorer):
    return scorer(first_line(decoded), batch1_label(completion), dataset)
