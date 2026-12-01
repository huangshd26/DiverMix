"""Close delivery after actual PNG and rendered-PDF visual inspection."""
import argparse
import hashlib
import json
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/jev_frozen_kernel075_full20_v3'
REVIEW = OUT / 'final_review_20261112'
METHOD = 'jev_frozen_choice_dpp_kernel075'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--visuals-reviewed', action='store_true', required=True)
    parser.parse_args()
    delivery = read(OUT / 'delivery_audit.json')
    for n, h in delivery['files'].items():
        assert sha(OUT / n) == h, n
    for n in ['choice_audit.json', 'routing_audit.json', 'completion_audit.json',
              'independent_completion_audit.json', 'resource_audit.json']:
        assert read(OUT / n)['passed'], n
    assert read(OUT / 'controller_status.json')['stage'] == 'complete'
    assert read(OUT / METHOD / 'status.json')['total_completed'] == 55046
    assert delivery['records'] == 275230 and delivery['resource_audit_passed']
    summary = read(OUT / 'summary.json')
    review = dict(passed=True, checked_unix=time.time(),
                  inspection='PNG and independently rendered PDF visually inspected; all five rows, values, headers and bounds legible',
                  png_sha256=sha(OUT / 'comparison/result_table.png'),
                  pdf_sha256=sha(OUT / 'comparison/result_table.pdf'),
                  rendered_pdf_png_sha256=sha(REVIEW / 'result_table_pdf.png'),
                  values_checked_against='summary.json')
    save(REVIEW / 'visual_review.json', review)
    labels = ['base', 'loraretriever', 'logo_norm', 'logo_entropy', METHOD]
    rows = ['## 全量结果解读与20家族明细', '',
            '55,046条生成全部完成，275,230条五方法记录通过重解码/重评分；新方法独立复核及基线哈希复核通过。PNG与PDF渲染均已实际目视检查。', '',
            'Jev宏平均59.19%，较最强基线LoRARetriever高3.01个百分点；同源12家族高3.56个百分点，BBH8项高2.18个百分点。相对LoRARetriever的20家族为14升、2平、4降。', '',
            '优势并不均匀：ROPES贡献较大（+28.02个百分点），Word Sorting（+13.33）和Navigate（+7.33）也提升；Boolean Expressions下降9.33个百分点。排除ROPES后的19家族宏平均差为+1.69个百分点，此为事后描述，不是新增预注册评测。', '',
            '|任务家族|Base|LoRARetriever|LoGo Norm|LoGo Entropy|Jev|Jev−Retriever（pp）|',
            '|---|---:|---:|---:|---:|---:|---:|']
    for family in summary['totals'][METHOD]['families']:
        values = [100 * summary['totals'][m]['families'][family] for m in labels]
        rows.append('|' + family + '|' + '|'.join(f'{v:.2f}%' for v in values) + f'|{values[-1]-values[1]:+.2f}|')
    rows += ['', '本次全量比较衡量冻结完整方案，不能单独归因于DPP或Kernel动态权重；全量缺少同Choice/DPP的等权消融。历史1200开发请求和任务选择偏差、单seed、跨轮old16+new4基线来源等限制仍适用。', '',
             '## 模型访问恢复补充', '',
             'Choice途中曾遭遇403地区权限错误并按规则停止；沿原端点、原模型、原代理的单条原失败请求复测成功后，用户明确授权恢复全量。没有修改模型/供应商/代理/TLS；过去403具体根因未确定。诊断和恢复授权见access_recheck_20261110。', '']
    section = '\n'.join(rows)
    for n in ['comparison/report.md', 'final_report.md']:
        p = OUT / n
        if '## 全量结果解读与20家族明细' not in p.read_text():
            p.write_text(p.read_text() + '\n\n' + section)
    (ROOT / 'docs/jev_frozen_full20_v3_experiment.md').write_bytes((OUT / 'final_report.md').read_bytes())
    resource = read(OUT / 'resource_audit.json')
    resource['visual_review_pending'] = False
    resource['visual_review'] = 'final_review_20261112/visual_review.json'
    save(OUT / 'resource_audit.json', resource)
    status = read(OUT / 'controller_status.json')
    status['chart_visual_review_pending'] = False
    status['visual_review_completed_unix'] = review['checked_unix']
    save(OUT / 'controller_status.json', status)
    delivery['chart_visual_review_pending'] = False
    for n in ['comparison/report.md', 'final_report.md', 'resource_audit.json',
              'final_review_20261112/visual_review.json', 'final_review_20261112/result_table_pdf.png',
              'access_recheck_20261110/result.json', 'access_recheck_20261110/report.md',
              'access_recheck_20261110/resume_authorization.json']:
        delivery['files'][n] = sha(OUT / n)
    delivery['finalizer_source_sha256'] = sha(Path(__file__))
    save(OUT / 'delivery_audit.json', delivery)
    for n, h in read(OUT / 'delivery_audit.json')['files'].items():
        assert sha(OUT / n) == h, n
    assert sha(ROOT / 'docs/jev_frozen_full20_v3_experiment.md') == sha(OUT / 'final_report.md')
    print('DELIVERY_COMPLETE: 55046 generated, 275230 compared, independent/resource/hash/visual checks passed')


if __name__ == '__main__':
    main()
