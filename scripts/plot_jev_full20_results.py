"""Publication table from audited full20 results; never reruns inference/scoring."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'reports/jev_frozen_kernel075_full20_v3'
METHODS = ['base', 'loraretriever', 'logo_norm', 'logo_entropy', 'jev_frozen_choice_dpp_kernel075']
LABELS = ['Base', 'LoRA-\nRetriever', 'LoGo\n(Norm)', 'LoGo\n(Entropy)', 'DiverMix\n(Ours)']
GROUPS = [
    ('BBH', [
        ('bbh.boolean_expressions', 'Boolean Expressions'),
        ('bbh.causal_judgement', 'Causal Judgement'),
        ('bbh.formal_fallacies', 'Formal Fallacies'),
        ('bbh.logical_deduction_three_objects', 'Logical Deduction (3 objects)'),
        ('bbh.disambiguation_qa', 'Disambiguation QA'),
        ('bbh.navigate', 'Navigate'),
        ('bbh.web_of_lies', 'Web of Lies'),
        ('bbh.word_sorting', 'Word Sorting'),
    ]),
    ('Reading Comprehension', [
        ('adversarial_qa', 'Adversarial QA'), ('duorc', 'DuoRC'),
        ('quoref', 'Quoref'), ('dream', 'DREAM'), ('race', 'RACE'),
        ('quail', 'QuAIL'), ('ropes', 'ROPES'),
    ]),
    ('Closed-Book QA', [('web_questions', 'WebQuestions')]),
    ('Commonsense / Science QA', [('social_i_qa', 'Social IQA'), ('qasc', 'QASC')]),
    ('Text Classification', [('dbpedia_14', 'DBpedia-14'), ('amazon_polarity', 'Amazon Polarity')]),
]
SUBSET_LABELS = {
    'adversarial_qa.dbert': 'Adversarial QA / dbert',
    'adversarial_qa.dbidaf': 'Adversarial QA / dbidaf',
    'adversarial_qa.droberta': 'Adversarial QA / droberta',
    'duorc.SelfRC': 'DuoRC / SelfRC', 'duorc.ParaphraseRC': 'DuoRC / ParaphraseRC',
    'race.middle': 'RACE / Middle', 'race.high': 'RACE / High',
}


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def csv_write(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load():
    for name in ['completion_audit.json', 'independent_completion_audit.json', 'delivery_audit.json']:
        assert read(SOURCE / name)['passed'], name
    summary = read(SOURCE / 'summary.json')
    protocol = read(SOURCE / 'protocol.json')
    for name, digest in read(SOURCE / 'delivery_audit.json')['files'].items():
        assert sha(SOURCE / name) == digest, name
    with (SOURCE / 'comparison/family_scores.csv').open() as f:
        families = {r['family']: {m: float(r[m]) for m in METHODS} for r in csv.DictReader(f)}
    with (SOURCE / 'comparison/unit_scores.csv').open() as f:
        units = {}
        for r in csv.DictReader(f):
            units.setdefault(r['task'], dict(family=r['family'], n=int(r['n']), values={}))
            units[r['task']]['values'][r['method']] = float(r['em'])
    ordered = [f for _, fs in GROUPS for f, _ in fs]
    assert len(ordered) == len(set(ordered)) == len(families) == 20
    assert set(ordered) == set(families) and len(units) == 24
    assert sum(u['n'] for u in units.values()) == 55046
    for family, values in families.items():
        for m, value in values.items():
            assert math.isclose(value, summary['totals'][m]['families'][family], abs_tol=1e-14)
            subset = [u['values'][m] for u in units.values() if u['family'] == family]
            assert math.isclose(value, statistics.mean(subset), abs_tol=1e-14)
    for m in METHODS:
        assert math.isclose(statistics.mean(families[f][m] for f in ordered),
                            summary['totals'][m]['macro'], abs_tol=1e-14)
    return summary, protocol, families, units


def build_rows(summary, protocol, families, units, detailed=False):
    rows = []
    for group, members in GROUPS:
        rows.append(dict(kind='group', label=group))
        for family, label in members:
            tasks = [t for t in protocol['datasets'] if units[t]['family'] == family]
            if detailed:
                for task in tasks:
                    rows.append(dict(kind='task', group=group, family=family, task=task,
                                     label=SUBSET_LABELS.get(task, label), n=units[task]['n'],
                                     values=units[task]['values']))
            else:
                rows.append(dict(kind='task', group=group, family=family, task=family,
                                 label=label, n=sum(units[t]['n'] for t in tasks), values=families[family]))
        rows.append(dict(kind='average', group=group, label='Average (family macro)', n=None,
                         values={m: statistics.mean(families[f][m] for f, _ in members) for m in METHODS}))
    rows.append(dict(kind='group', label='Overall Summary'))
    for key, label, group in [('same_source', 'Same-source average (12 families)', 'same_source'),
                              ('bbh', 'BBH average (8 families)', 'bbh'),
                              ('macro', 'Overall average (20 families)', 'all')]:
        n = sum(u['n'] for u in units.values() if group == 'all' or
                (group == 'bbh') == u['family'].startswith('bbh.'))
        rows.append(dict(kind='overall', group=group, label=label, n=n,
                         values={m: summary['totals'][m][key] for m in METHODS}))
    return rows


def render(rows, path, detailed=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    matplotlib.rcParams.update({'font.family': 'DejaVu Serif', 'pdf.fonttype': 42,
                                'ps.fonttype': 42, 'svg.fonttype': 'none'})
    heights = [0.75 if r['kind'] == 'group' else 1.0 for r in rows]
    total = sum(heights)
    fig = plt.figure(figsize=(13.5, (total + 6.2) * .33), facecolor='white')
    ax = fig.add_axes([.025, .025, .95, .95])
    ax.set_xlim(0, 1)
    ax.set_ylim(-4.1, total + 3.0)
    ax.axis('off')
    xs = [0, .322, .382, .462, .5696, .6772, .7848, .8924, 1]
    blue, amber = '#e7effa', '#fff0d4'
    ax.text(0, total + 2.75, 'Detailed subset results' if detailed else 'Results by task category',
            fontsize=15, fontweight='bold', va='center')
    ax.text(1, total + 2.75, '55,046 requests  |  193 LoRA adapters', fontsize=9.2,
            ha='right', va='center', color='#444444')
    ax.plot([0, 1], [total + 2.18] * 2, color='#333333', lw=1)
    ax.text((xs[3] + 1) / 2, total + 1.73, 'Llama-3.1-8B', fontsize=12, ha='center', va='center')
    ax.plot([xs[3], 1], [total + 1.26] * 2, color='#444444', lw=.6)
    for i, label in enumerate(['Task', 'Metric', 'N'] + LABELS):
        if i in [5, 6, 7]:
            ax.add_patch(Rectangle((xs[i], total), xs[i+1] - xs[i], 1.22,
                                   facecolor=amber if i == 7 else blue, edgecolor='none'))
        ax.text(xs[i] + .008 if i == 0 else (xs[i] + xs[i+1]) / 2, total + .60, label,
                fontsize=10.3, ha='left' if i == 0 else 'center', va='center', linespacing=1.15)
    ax.plot([0, 1], [total] * 2, color='#333333', lw=.85)
    y = total
    underlines = []
    for row, height in zip(rows, heights):
        bottom = y - height
        if row['kind'] == 'group':
            ax.add_patch(Rectangle((0, bottom), 1, height, facecolor='#f0f1f3', edgecolor='none'))
            ax.plot([0, 1], [y] * 2, color='#777777', lw=.55)
            ax.text(.008, bottom + height / 2, row['label'], fontsize=10.4, fontweight='bold', va='center')
        else:
            average = row['kind'] in ['average', 'overall']
            if average:
                ax.plot([0, 1], [y] * 2, color='#a4a4a4', lw=.45)
            for col in [5, 6, 7]:
                ax.add_patch(Rectangle((xs[col], bottom), xs[col+1] - xs[col], height,
                                       facecolor=amber if col == 7 else blue, edgecolor='none'))
            cy = bottom + height / 2
            ax.text(.008, cy, row['label'], fontsize=10.1, va='center',
                    fontweight='bold' if row['kind'] == 'overall' else 'normal',
                    fontstyle='italic' if row['kind'] == 'average' else 'normal')
            ax.text((xs[1]+xs[2])/2, cy, 'EM', fontsize=10.1, ha='center', va='center')
            ax.text((xs[2]+xs[3])/2, cy, f"{row['n']:,}" if row['n'] is not None else '\u2014',
                    fontsize=9.6, ha='center', va='center')
            values = [row['values'][m] for m in METHODS]
            best = max(values)
            lower = [v for v in values if not math.isclose(v, best, abs_tol=1e-12, rel_tol=0)]
            second = max(lower) if lower else None
            for j, value in enumerate(values):
                col = j + 3
                is_best = math.isclose(value, best, abs_tol=1e-12, rel_tol=0)
                artist = ax.text((xs[col]+xs[col+1])/2, cy, f'{100*value:.2f}', fontsize=10.6,
                                 ha='center', va='center', fontweight='bold' if is_best else 'normal')
                if second is not None and math.isclose(value, second, abs_tol=1e-12, rel_tol=0):
                    underlines.append(artist)
        y = bottom
    ax.plot([0, 1], [y] * 2, color='#333333', lw=1)
    for x in [xs[3], xs[5], xs[7]]:
        ax.plot([x, x], [y, total + 1.22], color='#a0a0a0', lw=.45)
    notes = [
        'Scores: normalized exact match (EM, %); higher is better. Bold = best; underline = second-best distinct score (ties included).',
        'Averages: equal subset means within each family, then equal family means; N denotes the number of evaluated requests.',
        'DiverMix: Choice + quality-floor Parameter DPP + Kernel weighting (Tw = 0.75). LoGo columns are blue; DiverMix is amber.',
        'Baselines reuse completed old16 + new4 records. Single seed; contains historical development requests and task-selection bias.',
    ]
    for i, note in enumerate(notes):
        ax.text(0, -0.65 - .70 * i, note, fontsize=8.25, va='center', color='#333333')
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for artist in underlines:
        box = artist.get_window_extent(renderer)
        (x0, yy), (x1, _) = ax.transData.inverted().transform([(box.x0, box.y0 - 1.3), (box.x1, box.y0 - 1.3)])
        ax.plot([x0, x1], [yy, yy], color='black', lw=.55)
    # Ensure even the longer subset labels stay inside the Task column.
    boundary = ax.transData.transform((xs[1] - .005, 0))[0]
    for artist in ax.texts:
        if artist.get_position()[0] == .008 and artist.get_text() not in [g for g, _ in GROUPS] + ['Overall Summary']:
            assert artist.get_window_extent(renderer).x1 < boundary, artist.get_text()
    for ext in ['png', 'pdf', 'svg']:
        fig.savefig(path.with_suffix('.' + ext), dpi=300, facecolor='white')
    plt.close(fig)


def export_data(rows, path):
    records = []
    for r in rows:
        if r['kind'] == 'group':
            continue
        record = dict(row_type=r['kind'], task_group=r['group'], task=r.get('task', ''),
                      task_family=r.get('family', ''), label=r['label'], metric='EM', n=r['n'])
        record.update({m + '_em_percent': 100 * r['values'][m] for m in METHODS})
        records.append(record)
    csv_write(path, records)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'result')
    out = parser.parse_args().output_dir
    out.mkdir(parents=True, exist_ok=True)
    summary, protocol, families, units = load()
    main_rows = build_rows(summary, protocol, families, units)
    unit_rows = build_rows(summary, protocol, families, units, detailed=True)
    render(main_rows, out / 'jev_full20_task_metrics')
    render(unit_rows, out / 'jev_full20_subset_metrics', detailed=True)
    export_data(main_rows, out / 'jev_full20_task_metrics.csv')
    export_data(unit_rows, out / 'jev_full20_subset_metrics.csv')
    sources = ['summary.json', 'protocol.json', 'comparison/family_scores.csv',
               'comparison/unit_scores.csv', 'completion_audit.json', 'independent_completion_audit.json',
               'delivery_audit.json']
    audit = dict(passed=True, requests=55046, families=20, execution_subsets=24, methods=METHODS,
                 method_display_names=dict(zip(METHODS, [label.replace('\n', ' ') for label in LABELS])),
                 plotted_task_rows=sum(r['kind'] == 'task' for r in main_rows),
                 plotted_subset_rows=sum(r['kind'] == 'task' for r in unit_rows),
                 metric='normalized first-line EM; QA uses original first reference',
                 aggregation='equal subset means within each family; equal families within each category/summary',
                 display_groups='presentation taxonomy; does not change original same_source / bbh groups',
                 source_sha256={str((SOURCE/n).relative_to(ROOT)): sha(SOURCE/n) for n in sources},
                 generator_sha256=sha(Path(__file__)), visual_review_pending=True,
                 files={p.name: sha(p) for p in sorted(out.glob('jev_full20*'))
                        if p.is_file() and p.name != 'jev_full20_plot_audit.json'})
    (out / 'jev_full20_plot_audit.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({k: audit[k] for k in ['passed', 'requests', 'families', 'execution_subsets', 'plotted_task_rows', 'plotted_subset_rows']}))


if __name__ == '__main__':
    main()
