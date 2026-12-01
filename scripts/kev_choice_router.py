"""Local Kev Choice -> frozen floor-DPP -> Kernel Tw=.75; separate provider identity."""
import argparse
import json
from pathlib import Path
import math
import numpy as np

from kev_local_backend import KevChoiceBackend, atomic, digest, dpp_distribution, file_sha
from jev_specific_choice import ask_choice, load_choice_cards
from parameter_dpp_quality_floor import select
from choice_kernel_weights import compute
from kernel_weight_temperature import coefficients

ROOT = Path(__file__).resolve().parents[1]
VERSION = 'kev-choice-dpp-kernel-tw075-v1'
CONFIG = ROOT/'configs/kev_local_choice_v1.json'


class KevRouter:
    def __init__(self, root=ROOT, config=None, *, replay_only=False):
        self.root = Path(root)
        self.profile = json.loads((self.root/'configs/kev_choice_dpp_kernel_tw075_v1.json').read_text())
        reference = self.profile['reference_method_profile']
        if (self.profile['version'] != VERSION or file_sha(self.root/reference['path']) != reference['sha256'] or
                self.profile['selection'] != dict(rho=16.,eta=1.,beta=.95) or
                self.profile['weights'] != dict(source='kernel_only',temperature=.75)):
            raise ValueError('Changed Kev method or referenced frozen algorithm')
        self.config = config or json.loads((self.root/self.profile['provider_config']).read_text())
        self.cards, self.metadata, self.sources = load_choice_cards(self.root)
        question = json.loads((self.root/'reports/jev_frozen_kernel075_full20_v3/question.json').read_text())
        from jev_semantic_router import choice_question
        if choice_question(self.cards) != question:
            raise ValueError('Whole193 expert descriptions changed from the reviewed Choice schema')
        self.backend = KevChoiceBackend(self.root, self.config, replay_only=replay_only)
        self.kernel = np.load(self.root/'reports/parameter_dpp_v1/parameter_kernel.npy')
        self.registry = json.loads((self.root/'reports/parameter_dpp_v1/adapter_registry.json').read_text())
        self.expert_ids = [row['expert_id'] for row in self.registry]
        if set(self.expert_ids) != set(self.cards):
            raise ValueError('Kev cards and parameter kernel registry differ')
        for index, row in enumerate(self.registry):
            if self.metadata['local_indices'][row['expert_id']] != index:
                raise ValueError('Parameter kernel and generation adapter index order differ')
        self.input_hashes = {name:file_sha(self.root/name) for name in [
            'reports/parameter_dpp_v1/parameter_kernel.npy',
            'reports/parameter_dpp_v1/adapter_registry.json',
            'reports/jev_frozen_kernel075_full20_v3/question.json',
            'configs/jev_choice_dpp_kernel_tw075_v1.json']}

    def route(self, request):
        if not isinstance(request, str) or not request.strip():
            raise ValueError('A nonempty request string is required')
        choice = ask_choice(self.backend, request, self.cards)
        normalized, conversion = dpp_distribution(choice['probabilities'])
        selected = select(normalized, self.kernel, self.expert_ids, beta=.95)
        mixture = compute(normalized, self.kernel, self.expert_ids, selected['indices'], 'kernel')
        mixture['weights'] = coefficients(mixture['conditional_novelty'], mixture['weights'], .75)
        # Independent selected-kernel Schur-complement check, including singleton sets.
        ix = mixture['indices']
        sub = self.kernel[np.ix_(ix, ix)]
        novelty = []
        for j in range(len(ix)):
            others = [i for i in range(len(ix)) if i != j]
            value = sub[j,j] if not others else sub[j,j] - sub[j,others] @ np.linalg.solve(sub[np.ix_(others,others)], sub[others,j])
            novelty.append(float(value))
        values = np.asarray(novelty)/(1+np.asarray(novelty))
        logs = np.log(values)/.75
        weights = np.exp(logs-logs.max()); weights /= weights.sum()
        if not np.allclose(weights, mixture['weights'], atol=1e-12, rtol=1e-11):
            raise ValueError('Independent Kernel weight audit failed')
        if not math.isclose(sum(mixture['weights']), 1., abs_tol=1e-12) or min(mixture['weights']) <= 0:
            raise ValueError('Invalid native mixture coefficients')
        mixture.update(method_version=VERSION, weight_temperature=.75,
                       selection_logdet=selected['logdet'], choice_backend='kev-native',
                       weighting='softmax(log(nu/(1+nu))/.75)')
        return dict(method_version=VERSION, request_sha256=digest(request),
            provider_identity=self.backend.fingerprint, raw_choice=choice,
            dpp_probabilities=normalized, probability_conversion=conversion,
            mixture=mixture, independent_weight_error=float(np.max(np.abs(weights-mixture['weights']))),
            input_sha256=self.input_hashes, cache_reference=self.backend.references[-1],
            backend_stats=self.backend.stats())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--request-file', type=Path, required=True, help='UTF-8 plain text; no answers or task metadata')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--replay-only', action='store_true')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('Choose a new Kev output file; existing results are not overwritten')
    router = KevRouter(replay_only=args.replay_only)
    decision = router.route(args.request_file.read_text())
    atomic(args.output, decision)
    print(json.dumps(dict(output=str(args.output), k=decision['mixture']['k'],
        raw_sum=decision['probability_conversion']['raw_sum'], stats=router.backend.stats())))


if __name__ == '__main__':
    main()
