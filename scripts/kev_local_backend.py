"""Pinned local Kev transport and provider-specific cache; frozen Jev code is untouched."""
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time
import urllib.parse
import urllib.request
import uuid

from jev_semantic_router import validate_response

VERSION = 'kev-native-choice-cache-v1'


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def ordered_digest(value):
    encoded = json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    with temporary.open('w', encoding='utf-8') as stream:
        os.chmod(temporary, 0o600)
        stream.write(json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def identity_fingerprint(config):
    return digest(dict(cache_protocol=VERSION, config={k: config[k] for k in [
        'version', 'base_url', 'model', 'provider', 'expected_model_info',
        'artifact_sha256', 'tokenizer', 'limits']}))


def check_model_info(response, config):
    entries = [m for m in response.get('models', []) if m.get('name') == config['model']]
    if len(entries) != 1:
        raise ValueError('Missing or ambiguous Kev model identity')
    actual = entries[0]
    for key, expected in config['expected_model_info'].items():
        value = actual.get(key)
        if key == 'temperature':
            matches = type(value) in (int, float) and math.isclose(value, expected, rel_tol=0, abs_tol=1e-12)
        else:
            matches = value == expected and type(value) is type(expected)
        if not matches:
            raise ValueError('Kev identity mismatch: ' + key)
    if actual.get('prefix_cache', {}).get('size') != 0:
        raise ValueError('Unexpected Kev prefix cache configuration')
    return {k: actual[k] for k in config['expected_model_info']}


def render(value, indent=0):
    """Mirror the pinned native kev.api.render text layout, without importing torch."""
    pad = '  ' * indent
    if value is None:
        return ''
    if isinstance(value, (str, int, float, bool)):
        return str(value)
    if isinstance(value, list):
        return '\n'.join(f'{pad}- {render(v, indent+1).lstrip()}' for v in value)
    return '\n'.join(f'{pad}{k}:\n{render(v, indent+1)}' if isinstance(v, (dict, list))
                     else f'{pad}{k}: {render(v)}' for k, v in value.items())


class NativeChoiceBudget:
    def __init__(self, root, config):
        from tokenizers import Tokenizer
        self.tokenizer = Tokenizer.from_file(str(Path(root)/config['tokenizer']))
        self.limits = config['limits']
        self.branch_cache = {}

    def count(self, text):
        text = re.sub(r'<\|([A-Za-z0-9_]+)\|>', r'<¦\1¦>', text)
        return len(self.tokenizer.encode(text, add_special_tokens=False).ids)

    def measure(self, state, questions):
        state_tokens = 1 + self.count(render(state))
        lengths = []
        for question in questions.values():
            if question.get('type') != 'choice' or not isinstance(question.get('criteria'), dict):
                raise ValueError('Kev adapter expects typed Choice questions')
            if not 1 <= len(question['criteria']) <= self.limits['max_options']:
                raise ValueError('Invalid number of Choice options')
            key = digest(question)
            if key not in self.branch_cache:
                branch = 2 + self.count(render(question.get('instructions')))
                for name, description in question['criteria'].items():
                    text = name if description in (None, '') else name + ': ' + render(description)
                    branch += 2 + self.count(text)
                self.branch_cache[key] = branch
            lengths.append(state_tokens + self.branch_cache[key])
        if not lengths:
            raise ValueError('At least one question is required')
        return dict(state_tokens=state_tokens, max_row_tokens=max(lengths),
                    fits=state_tokens <= self.limits['max_state_tokens'] and
                         max(lengths) <= self.limits['max_row_tokens'], truncation=False)


def dpp_distribution(raw):
    """Preserve native rounded probabilities separately; normalize only the DPP input."""
    if not raw or any(type(p) not in (int, float) or not math.isfinite(p) or not 0 <= p <= 1 for p in raw.values()):
        raise ValueError('Invalid Kev probability distribution')
    total = math.fsum(raw.values())
    tolerance = len(raw) * 0.00005 + 1e-12
    if total <= 0 or abs(total-1) > tolerance:
        raise ValueError('Kev probability sum exceeds its four-decimal rounding bound')
    values = {key: value/total for key, value in raw.items()}
    return values, dict(version='kev-four-decimal-to-unit-mass-v1', raw_sum=total,
                        divisor=total, rounding_bound=tolerance, zero_support_preserved=True,
                        max_abs_change=max(abs(values[k]-raw[k]) for k in raw))


class KevChoiceBackend:
    def __init__(self, root, config, *, client=None, probe=None, budget=None, replay_only=False):
        self.root, self.config = Path(root).resolve(), config
        parsed = urllib.parse.urlsplit(config['base_url'])
        if parsed.scheme != 'http' or parsed.hostname not in {'127.0.0.1', 'localhost', '::1'} or parsed.path not in ('', '/'):
            raise ValueError('Kev backend requires the local native endpoint')
        cache_relative = Path(config['cache_root'])
        if cache_relative.is_absolute() or cache_relative.parts[:2] != ('cache', 'kev_choice'):
            raise ValueError('Kev caches must stay under cache/kev_choice')
        for name, expected in config['artifact_sha256'].items():
            if file_sha(self.root/name) != expected:
                raise ValueError('Changed pinned Kev artifact: ' + name)
        provider = config['provider']
        if not config['expected_model_info']['run'].endswith('/'+provider['checkpoint_revision']):
            raise ValueError('Kev run path does not match its pinned checkpoint revision')
        source = json.loads((self.root/'vendor/kev-native-2074cc4/SOURCE_MANIFEST.json').read_text())
        if source['commit'] != provider['server_commit']:
            raise ValueError('Kev server source revision mismatch')
        manifest = json.loads((self.root/'models/Kev-4B/download_manifest.json').read_text())
        versions = {(f['model'], f['revision']) for f in manifest['files']}
        if (not manifest['complete'] or versions != {
            (provider['checkpoint'], provider['checkpoint_revision']),
            (config['expected_model_info']['base'], provider['base_revision'])}):
            raise ValueError('Kev downloaded weights do not match pinned model revisions')
        self.fingerprint = identity_fingerprint(config)
        self.cache_root = (self.root/cache_relative).resolve()
        if not self.cache_root.is_relative_to(self.root/'cache/kev_choice'):
            raise ValueError('Kev cache path escapes its provider directory')
        self.directory = self.cache_root/self.fingerprint
        self.budget = budget or NativeChoiceBudget(self.root, config)
        self.client, self.replay_only = client, replay_only
        self.probe = probe or self._probe
        self.cache_hits = self.api_calls = 0
        self.references = []
        if not replay_only:
            self.check_identity()
        identity = self.directory/'identity.json'
        expected = dict(version=VERSION, fingerprint=self.fingerprint, provider=config['provider'],
                        expected_model_info=config['expected_model_info'])
        if identity.exists():
            if json.loads(identity.read_text()) != expected:
                raise ValueError('Kev cache identity manifest mismatch')
        elif replay_only:
            raise FileNotFoundError('No isolated Kev cache for this model identity')
        else:
            atomic(identity, expected)

    def _probe(self):
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(self.config['base_url']+'/v1/models', timeout=10) as response:
            return json.load(response)

    def check_identity(self):
        return check_model_info(self.probe(), self.config)

    def fits(self, state, questions):
        return self.budget.measure(state, questions)['fits']

    def cache_path(self, state, questions):
        payload = dict(state=state, questions=questions)
        return self.directory/ordered_digest(questions)/(ordered_digest(payload)+'.json')

    def _read(self, path, payload):
        record = json.loads(path.read_text())
        checksum = record.pop('record_sha256', None)
        if checksum != digest(record):
            raise ValueError('Kev cache record checksum mismatch')
        if record.get('version') != VERSION or record.get('identity_fingerprint') != self.fingerprint:
            raise ValueError('Foreign model/provider in Kev cache')
        if (record.get('payload_sha256') != ordered_digest(payload) or
                ordered_digest(record.get('payload')) != ordered_digest(payload)):
            raise ValueError('Kev cache payload mismatch')
        response = record['response']
        if record.get('response_sha256') != digest(response):
            raise ValueError('Changed raw Kev response')
        return validate_response(response, payload['questions'], self.config['model'])

    def ask(self, state, questions, phase):
        if phase != 'choice_whole_pool' or list(questions) != ['order'] or len(questions['order']['criteria']) != 193:
            raise ValueError('Expected one unchanged whole193 Choice request')
        measured = self.budget.measure(state, questions)
        if not measured['fits']:
            raise ValueError('Native Kev context exceeded; no truncation or grouping permitted')
        payload = dict(state=state, questions=questions)
        path = self.cache_path(state, questions)
        if not self.replay_only:
            self.check_identity()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.with_suffix('.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if path.exists():
                answers = self._read(path, payload)
                self.cache_hits += 1
                self.references.append(dict(cache_key=path.stem, cached=True))
                return answers
            if self.replay_only:
                raise FileNotFoundError('Missing verified Kev cache record')
            if self.client is None:
                from typesafe_sdk import TypeSafeClient, RetryPolicy
                self.client = TypeSafeClient(api_key='local', base_url=self.config['base_url'],
                    model=self.config['model'], timeout=self.config['timeout_seconds'], retry=RetryPolicy(max_retries=0))
            attempt = self.directory/'attempts'/(uuid.uuid4().hex+'.json')
            event = dict(payload_sha256=ordered_digest(payload), identity_fingerprint=self.fingerprint,
                         phase=phase, started_unix=time.time(), status='started')
            atomic(attempt, event)
            try:
                # Serialize full-card calls across this provider's project clients.
                with (self.cache_root/'inference.lock').open('a') as single:
                    fcntl.flock(single, fcntl.LOCK_EX)
                    self.check_identity()
                    from typesafe_sdk import Choice
                    typed = {key: Choice(**{k:v for k,v in value.items() if k != 'type'}) for key,value in questions.items()}
                    started = time.monotonic()
                    self.api_calls += 1
                    response = self.client.system_one(state=state, questions=typed).model_dump(mode='json')
                    seconds = time.monotonic()-started
                    self.check_identity()
                if response.get('truncated') is True:
                    raise ValueError('Kev unexpectedly truncated the request')
                answers = validate_response(response, questions, self.config['model'])
                dpp_distribution(answers['order']['probabilities'])
                record = dict(version=VERSION, identity_fingerprint=self.fingerprint,
                    payload_sha256=ordered_digest(payload), payload=payload, response=response,
                    response_sha256=digest(response), context=measured, seconds=seconds)
                record['record_sha256'] = digest(record)
                atomic(path, record)
                event.update(status='passed', seconds=seconds, cache_path=str(path.relative_to(self.root)))
                atomic(attempt, event)
                self.references.append(dict(cache_key=path.stem, cached=False))
                return answers
            except Exception as error:
                event.update(status='failed', error=type(error).__name__+': '+str(error))
                atomic(attempt, event)
                raise

    def stats(self):
        return dict(api_calls=self.api_calls, cache_hits=self.cache_hits,
                    identity_fingerprint=self.fingerprint, replay_only=self.replay_only)
