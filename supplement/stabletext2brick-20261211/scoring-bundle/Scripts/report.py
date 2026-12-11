"""Coverage-aware, all-1575 and matched-prompt comparison; no composite metric or imputed scores."""
import argparse, collections, csv, html, json, statistics
from pathlib import Path
from common import ROOT, dump, rows

METRICS = ('pinv', 'vqa', 'pe', 'siglip2')
SYSTEMS = ('BrickForma', 'BrickGPT', 'BrickNet')


def paired_scores(table, systems):
    matched = collections.defaultdict(dict)
    for row in table:
        if row['system'] in systems:
            cohort = matched[row['prompt_id']]
            if row['system'] in cohort:
                raise ValueError(f'Duplicate paired record: {row["prompt_id"]} {row["system"]}')
            cohort[row['system']] = row
    paired = {}
    for metric in METRICS:
        eligible = [
            v for v in matched.values()
            if set(v) == set(systems)
            and len({r['caption'] for r in v.values()}) == 1
            and all(v[s][metric] is not None for s in systems)
        ]
        baseline = systems[0]
        paired[metric] = dict(
            common_prompts=len(eligible),
            means={s: statistics.mean(v[s][metric] for v in eligible) if eligible else None for s in systems},
            differences={
                s + '_minus_' + baseline: (
                    statistics.mean(v[s][metric] - v[baseline][metric] for v in eligible) if eligible else None
                )
                for s in systems[1:]
            },
        )
    return paired


def make(manifest, out):
    inputs = rows(manifest)
    scores = {name: {r['sample_id']: r for r in rows(out / (name + '.jsonl'))} for name in ['structure', 'vqa', 'pe', 'siglip2']}
    table = []
    for row in inputs:
        sid = row['sample_id']
        struct = scores['structure'].get(sid, {})
        value = {
            k: row.get(k)
            for k in [
                'sample_id', 'system', 'model_id', 'variant', 'generation_status', 'passed_pipeline',
                'category', 'level', 'batch', 'prompt_id', 'primary', 'part_count', 'caption',
            ]
        }
        value.update(
            pinv=struct.get('pinv'),
            invalid_placements=struct.get('invalid_placements'),
            structure_status=struct.get('status', 'missing'),
        )
        for metric in ['vqa', 'pe', 'siglip2']:
            value[metric] = scores[metric].get(sid, {}).get('max_score')
        table.append(value)

    def aggregate(seq):
        result = {'records': len(seq)}
        for metric in METRICS:
            valid = [r[metric] for r in seq if r[metric] is not None]
            result[metric] = {
                'n': len(valid),
                'missing': len(seq) - len(valid),
                'mean': statistics.mean(valid) if valid else None,
            }
        valid = [r for r in seq if r['pinv'] is not None]
        denom = sum(r['part_count'] for r in valid)
        result['pinv_micro'] = (sum(r['invalid_placements'] for r in valid) / denom) if valid and denom else None
        return result

    primary_rows = [r for r in table if r['primary']]
    primary = {system: aggregate([r for r in primary_rows if r['system'] == system]) for system in SYSTEMS}
    audit_path = ROOT / 'Data/input_audit.json'
    audit = json.loads(audit_path.read_text(encoding='utf-8')) if audit_path.is_file() else {}

    # Per-system x level (all scoreable models)
    sys_level_groups = collections.defaultdict(list)
    for r in primary_rows:
        sys_level_groups[(r['system'], r['level'])].append(r)
    by_system_level = [
        dict(system=s, level=l, **aggregate(sys_level_groups[(s, l)]))
        for s in SYSTEMS for l in sorted({r['level'] for r in primary_rows})
        if sys_level_groups[(s, l)]
    ]

    # Per-system x variant (passed vs failed/rejected/truncated)
    sys_var_groups = collections.defaultdict(list)
    for r in primary_rows:
        sys_var_groups[(r['system'], r['variant'])].append(r)
    by_system_variant = [
        dict(system=s, variant=v, **aggregate(seq))
        for (s, v), seq in sorted(sys_var_groups.items())
    ]

    # Fine-grained category x level x variant
    grouped = collections.defaultdict(list)
    for row in table:
        grouped[(row['system'], row['variant'], row['primary'], row['category'], row['level'])].append(row)
    by_group = [
        dict(system=k[0], variant=k[1], primary=k[2], category=k[3], level=k[4], **aggregate(v))
        for k, v in sorted(grouped.items())
    ]

    paired = paired_scores(primary_rows, SYSTEMS)
    paired_levels = {
        l: paired_scores([r for r in primary_rows if r['level'] == l], SYSTEMS)
        for l in sorted({r['level'] for r in primary_rows})
    }

    coverage = rows(ROOT / 'Data/prompt_coverage.jsonl')
    coverage_summary = {}
    if coverage:
        for entry in coverage:
            coverage_summary.setdefault(entry['system'], collections.Counter())[entry['input_status']] += 1
        coverage_summary = {s: dict(c) for s, c in coverage_summary.items()}

    summary = dict(
        samples=len(table),
        expected_tasks=len(coverage) if coverage else len(table),
        primary=primary,
        paired=paired,
        paired_by_level=paired_levels,
        by_system_level=by_system_level,
        by_system_variant=by_system_variant,
        by_category_level=by_group,
        source_input_coverage=coverage_summary,
        protocol=dict(
            structure='pinv_file_order, original BrickNet 0.1.0 inset collision kernel; original generation order not verified; no fixed-edge exemptions',
            image_scores='Eight fixed views, max per model then arithmetic mean; no best-of-N sample selection',
            rendering='Shared actual inset part surfaces, orthographic CPU rasterizer, 512px, 25-degree elevation, 45-degree azimuth steps, uniform yellow',
            color='Uniform display color; no claim of generated-color accuracy',
            original_paper_reproduction=False,
            old_run_scores_mixed=False,
            primary=audit.get('primary_policy', 'All 525 prompts x 3 systems regardless of pass/fail'),
        ),
    )

    report = out / 'report'
    report.mkdir(parents=True, exist_ok=True)
    dump(report / 'summary.json', summary)

    def write_csv(path, values):
        if not values:
            return
        with path.open('w', encoding='utf-8-sig', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(values[0]))
            w.writeheader()
            w.writerows(values)

    def flatten(values, labels):
        for value in values:
            entry = {k: value[k] for k in [*labels, 'records', 'pinv_micro']}
            for metric in METRICS:
                entry[metric] = value[metric]['mean']
                entry[metric + '_n'] = value[metric]['n']
                entry[metric + '_missing'] = value[metric]['missing']
            yield entry

    write_csv(report / 'scores.csv', table)
    write_csv(report / 'by_system_level.csv', list(flatten(by_system_level, ['system', 'level'])))
    write_csv(report / 'by_system_variant.csv', list(flatten(by_system_variant, ['system', 'variant'])))
    write_csv(report / 'by_category_level.csv', list(flatten(by_group, ['system', 'variant', 'primary', 'category', 'level'])))
    level_rows = [
        dict(level=l, metric=m, common_prompts=v['common_prompts'], **v['means'])
        for l, values in paired_levels.items()
        for m, v in values.items()
    ]
    write_csv(report / 'paired_by_level.csv', level_rows)

    if coverage:
        scores_by_id = {r['sample_id']: r for r in table}
        covered = []
        for entry in coverage:
            result = scores_by_id.get(entry['sample_id'], {})
            covered.append({
                **entry,
                'selected_for_run': bool(result),
                'structure_status': result.get('structure_status', 'unscoreable' if not entry.get('scoreable') else 'not_in_run'),
                **{m: result.get(m) for m in METRICS},
            })
        write_csv(report / 'coverage_and_scores.csv', covered)

    def fmt_val(metric_dict):
        return ('NA' if metric_dict['mean'] is None else f'{metric_dict["mean"]:.6f}') + f' (n={metric_dict["n"]})'

    def show_rows(row_list, label_cols):
        headers = [*label_cols, 'records', 'pinv_macro', 'pinv_micro', 'vqa', 'pe', 'siglip2']
        body = ''
        for val in row_list:
            micro = 'NA' if val['pinv_micro'] is None else f'{val["pinv_micro"]:.6f}'
            cells = (
                [str(val[c]) for c in label_cols]
                + [str(val['records']), fmt_val(val['pinv']), micro]
                + [fmt_val(val[m]) for m in ('vqa', 'pe', 'siglip2')]
            )
            body += '<tr>' + ''.join('<td>' + html.escape(c) + '</td>' for c in cells) + '</tr>'
        return '<table><tr>' + ''.join('<th>' + html.escape(h) + '</th>' for h in headers) + '</tr>' + body + '</table>'

    overall_list = [dict(system=s, **primary[s]) for s in SYSTEMS]
    sections = (
        '<h2>All-525 Overall Scores (Scoreable Models Regardless of Pass/Fail)</h2>'
        + show_rows(overall_list, ['system'])
        + '<h2>By System &amp; Level (L1–L5)</h2>'
        + show_rows(by_system_level, ['system', 'level'])
        + '<h2>By System &amp; Variant (Passed vs Fallback/Failed)</h2>'
        + show_rows(by_system_variant, ['system', 'variant'])
        + '<h2>Same-Prompt Three-Way Paired Results</h2><pre>' + html.escape(json.dumps(paired, indent=2)) + '</pre>'
        + '<h2>Source Input Coverage (All 1,575 Tasks)</h2><pre>' + html.escape(json.dumps(coverage_summary, indent=2, ensure_ascii=False)) + '</pre>'
        + '<h2>Protocol and Limitations</h2><pre>' + html.escape(json.dumps(summary['protocol'], indent=2, ensure_ascii=False)) + '</pre>'
    )
    page = (
        '<!doctype html><meta charset="utf-8"><title>BrickForma / BrickGPT / BrickNet All-1575 Comparison</title>'
        '<style>body{font:15px system-ui;max-width:1280px;margin:28px auto;padding:0 20px;background:#f6f7fa;color:#152535}'
        'table{border-collapse:collapse;width:100%;background:white;margin-bottom:20px}td,th{padding:10px 12px;border:1px solid #dce2e8;text-align:left}'
        'th{background:#eef2f6}pre{white-space:pre-wrap;background:white;padding:16px;border-radius:10px;border:1px solid #dce2e8}</style>'
        '<h1>StableText2Brick 525 × 3 (All-1575) Four-Score Evaluation</h1>'
        '<p>NA denotes unscoreable or not-yet-run items (no scores imputed). P_inv is lower-better; VQAScore, PE, and SigLIP2 are higher-better.</p>'
        + sections
        + '<p>CSVs: scores.csv (scored rows), coverage_and_scores.csv (all 1,575 tasks), by_system_level.csv, by_system_variant.csv, paired_by_level.csv, by_category_level.csv.</p>'
    )
    (report / 'report.html').write_text(page, encoding='utf-8', newline='\n')
    print('REPORT ' + str(report / 'report.html'), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    make(a.manifest, a.out)
