"""Conservative, request-only requirements with exact character-span evidence.

This is a local syntax extractor, not a task classifier or an answer generator.
Unrecognized requirements remain unknown; the scorer still sees the full request.
"""
import re

from jev_semantic_router import digest

VERSION = 'jev-shared-request-contract-v1'
FIELDS = ('core_operation', 'required_subskills', 'input_fields', 'grounding',
          'output_representation', 'allowed_labels', 'verbosity',
          'explanation_policy', 'verbatim_policy')
# Only an initial instruction region is parsed for hard requirements. Text after
# the first content marker remains data, even if it contains imperative prose.
CONTENT_MARKER = re.compile(
    r'^\s*(?:Passage|Context|Article|Text|Review|Title|Question|Q|Input|Problem|'
    r'Sentence|Premise|Hypothesis|List|Choices|Options|Answer|A|'
    r'文章|材料|上下文|问题|输入|评论|标题|选项|答案)\s*[:：]', re.I | re.M)
OPERATION = re.compile(
    r'^(?:given\b[^\n]*?,\s*)?(?:please\s+)?(?:read|answer|classify|evaluate|sort|identify|determine|'
    r'select|choose|extract|summarize|translate|solve|compare|infer|decide|'
    r'distinguish|verify|check|assess|predict|generate|write|complete|follow|'
    r'阅读|回答|判断|分类|排序|提取|总结|翻译|选择)', re.I)
OUTPUT = re.compile(
    r'^(?:please\s+)?(?:reply|respond|return|output|give\s+(?:a\s+)?'
    r'(?:short|brief|concise)\s+answer|只输出|仅输出|请输出|输出|仅回复|只回复)', re.I)
PATTERNS = {
    'grounding': r'\b(?:using\s+(?:only\s+)?(?:the\s+)?(?:given\s+)?(?:passage|context|text)|'
                 r'(?:use|based on|from)\s+(?:only\s+)?(?:information\s+from\s+)?'
                 r'(?:the\s+)?(?:given\s+)?(?:passage|context|text))\b|根据(?:给定)?(?:文章|材料|上下文)|仅依据',
    'verbosity': r'\b(?:short|brief|concise)\s+answer\b|\b(?:at most|no more than|exactly)\s+\d+\s+(?:words?|sentences?)\b|简短(?:回答|答案)|不超过\d+字',
    'explanation_policy': r'\b(?:without\s+(?:an?\s+)?explanation|do not explain|no explanation|include an explanation|explain your answer)\b|不要解释|无需解释|不附解释|解释原因',
    'verbatim_policy': r'\b(?:verbatim|exact (?:span|substring)|copy (?:the )?(?:answer|text|span) exactly|do not paraphrase)\b|逐字(?:摘录|提取|复制)|不要改写',
}


def _span(request, start, end):
    return dict(start=start, end=end, text=request[start:end])


def _entry(request, matches, status='explicit'):
    spans = [_span(request, start, end) for start, end in matches]
    return dict(value=[s['text'] for s in spans] if spans else None,
                status=status if spans else 'unknown', evidence=spans)


def extract_request_contract(request):
    if not isinstance(request, str) or not request.strip():
        raise ValueError('Expected a nonempty original request')
    markers = list(CONTENT_MARKER.finditer(request))
    end = markers[0].start() if markers else len(request)
    prefix = request[:end]
    fields = {name: dict(value=None, status='unknown', evidence=[]) for name in FIELDS}
    operations, outputs, clauses = [], [], []
    for match in re.finditer(r'[^\n.!?。！？]+[.!?。！？]?', prefix):
        start, stop = match.span()
        while start < stop and request[start].isspace(): start += 1
        while stop > start and request[stop-1].isspace(): stop -= 1
        text = request[start:stop]
        if text: clauses.append((start, stop))
        if OPERATION.search(text): operations.append((start, stop))
        if OUTPUT.search(text): outputs.append((start, stop))
    fields['core_operation'] = _entry(request, operations)
    fields['output_representation'] = _entry(request, outputs)
    # Headers identify declared input fields, not whether their contents are
    # correct, sufficient, or nonempty. Do not copy content into requirements.
    inputs = [(m.start(), m.end()) for m in markers
              if not re.match(r'\s*(?:Answer|A|答案)\s*[:：]', m.group(), re.I)]
    fields['input_fields'] = _entry(request, inputs)
    for name, pattern in PATTERNS.items():
        # Preserve the complete clause, including negations and qualifications.
        fields[name] = _entry(request, [(start, stop) for start, stop in clauses
                                       if re.search(pattern, request[start:stop], re.I)])
    labels = re.search(r'^\s*(?:Categories|Allowed labels|Labels|类别|可选标签)\s*[:：]\s*([^\n]+)', prefix, re.I | re.M)
    if labels:
        # Preserve spaces/case inside labels. A final sentence period is syntax;
        # if a label itself contains ambiguous punctuation leave the raw list.
        raw = labels.group(1).strip()
        tokens = [s.strip() for s in re.split(r'[,;，；]', raw.rstrip('.。'))]
        fields['allowed_labels'] = dict(value=tokens, status='explicit',
            evidence=[_span(request, labels.start(1), labels.end(1))])
    contract = dict(version=VERSION, request_sha256=digest(request),
                    instruction_region=dict(start=0, end=end), fields=fields,
                    extraction_scope='local explicit syntax only; unknown is not a conflict')
    validate_request_contract(request, contract)
    return contract


def validate_request_contract(request, contract):
    if contract.get('version') != VERSION or contract.get('request_sha256') != digest(request):
        raise ValueError('Contract belongs to a different request or schema')
    if set(contract.get('fields', {})) != set(FIELDS):
        raise ValueError('Unexpected contract fields')
    for entry in contract['fields'].values():
        if entry.get('status') not in ('explicit', 'inferred', 'unknown'):
            raise ValueError('Unknown evidence status')
        evidence = entry.get('evidence')
        if not isinstance(evidence, list): raise ValueError('Expected evidence spans')
        if entry['status'] == 'unknown':
            if evidence or entry.get('value') is not None:
                raise ValueError('Unknown fields must not invent requirements')
        elif not evidence or entry.get('value') is None:
            raise ValueError('Known fields require original-request evidence')
        for span in evidence:
            start, end = span.get('start'), span.get('end')
            if (type(start) is not int or type(end) is not int
                    or not 0 <= start < end <= len(request)
                    or span.get('text') != request[start:end]):
                raise ValueError('Invalid original-request evidence span')
