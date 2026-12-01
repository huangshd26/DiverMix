"""Auditable Jev SDK transport, strict response checks and frozen-run replay."""
import json
import time
from pathlib import Path
from jev_semantic_router import atomic, canonical, digest, validate_response


class ContextBudget:
    """Local Llama tokenizer is a proxy, NOT Jev's unpublished tokenizer.

    Reserve 2x proxy tokens plus 2048 overhead. Provider errors remain explicit.
    Long context header is required for our 193 full-card Choice.
    """
    def __init__(self, tokenizer_path, long_context=True):
        from tokenizers import Tokenizer
        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self.long_context = long_context
        self.request_limit = 240000 if long_context else 60000
        self.question_limit = 240000 if long_context else 30000
        self.cache = {}

    def estimate(self, value):
        text = canonical(value); key = digest(value)
        if key not in self.cache:
            self.cache[key] = len(self.tokenizer.encode(text, add_special_tokens=False).ids)
            if len(self.cache) > 4096: self.cache.clear(); self.cache[key] = len(self.tokenizer.encode(text, add_special_tokens=False).ids)
        return 2*self.cache[key]+2048

    def measure(self, state, questions):
        return dict(request_reserved_tokens=self.estimate({'state': state, 'questions': questions}),
                    largest_question_reserved_tokens=max(self.estimate({'state': state, 'question': q}) for q in questions.values()))

    def fits(self, state, questions):
        m = self.measure(state, questions)
        return m['request_reserved_tokens'] <= self.request_limit and m['largest_question_reserved_tokens'] <= self.question_limit


class JevBackend:
    def __init__(self, client, directory, namespace, budget, secret='', replay_only=False):
        self.client, self.directory = client, Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.namespace, self.budget, self.secret = namespace, budget, secret
        self.replay_only = replay_only
        self.actual_model = None; self.references = []
        pin = self.directory/'actual_model.json'
        if pin.exists(): self.actual_model = json.loads(pin.read_text())['model']

    def fits(self, state, questions): return self.budget.fits(state, questions)

    def ask(self, state, questions, phase):
        if not self.fits(state, questions): raise ValueError('Context budget exceeded without truncation')
        payload = dict(state=state, questions=questions)
        signature = digest(dict(namespace=self.namespace, payload=payload))
        path = self.directory/(signature+'.json')
        if path.exists():
            record = json.loads(path.read_text())
            if record['payload'] != payload or record['namespace'] != self.namespace: raise ValueError('Cache namespace mismatch')
            raw = record['response']
            answers = validate_response(raw, questions, self.actual_model)
            self.references.append(dict(signature=signature, phase=phase, cached=True))
            return answers
        if self.replay_only: raise ValueError('Replay missing a completed API call')
        from typesafe_sdk import Choice, Noul, Score
        classes = dict(choice=Choice, noul=Noul, score=Score)
        typed = {k: classes[q['type']](**{f:v for f,v in q.items() if f != 'type'}) for k,q in questions.items()}
        record = dict(namespace=self.namespace, phase=phase, payload=payload, started_unix=time.time(),
                      context=self.budget.measure(state, questions), response=None)
        attempt = self.directory/(signature+'.attempt-'+str(time.time_ns())+'.json')
        atomic(attempt, record)
        start = time.monotonic()
        try:
            raw = self.client.system_one(state=state, questions=typed,
                extra_headers={'TypeSafe-Danger-Zone-Long-Context': 'true'} if self.budget.long_context else {}).model_dump(mode='json')
            record.update(response=raw, seconds=time.monotonic()-start)
            answers = validate_response(raw, questions, self.actual_model)
            if self.actual_model is None:
                self.actual_model = raw['model']; atomic(self.directory/'actual_model.json', dict(model=self.actual_model))
            atomic(path, record)
            record['status'] = 'ok'; atomic(attempt, record)
            self.references.append(dict(signature=signature, phase=phase, cached=False))
            return answers
        except Exception as exc:
            msg = str(exc)
            if self.secret: msg = msg.replace(self.secret, '[REDACTED]')
            record.update(status='error', error_type=type(exc).__name__, error=msg, seconds=time.monotonic()-start)
            atomic(attempt, record)
            raise RuntimeError(type(exc).__name__+': '+msg) from None

    def stats(self):
        rows = [json.loads(p.read_text()) for p in self.directory.glob('*.attempt-*.json')]
        raw = [r['response'] for r in rows if r.get('response')]
        return dict(attempts=len(rows), successful_calls=sum(r.get('status')=='ok' for r in rows),
            errors=sum(r.get('status')=='error' for r in rows), unresolved=sum('status' not in r for r in rows),
            input_tokens=sum(r['usage']['input_tokens'] for r in raw), output_tokens=sum(r['usage']['output_tokens'] for r in raw),
            api_seconds=sum(r.get('seconds',0) for r in rows), actual_model=self.actual_model,
            question_attempts=sum(len(r['payload']['questions']) for r in rows))
