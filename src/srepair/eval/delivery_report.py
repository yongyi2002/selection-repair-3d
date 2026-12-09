"""Build an English, offline C delivery report from completed development audits.

This renderer never trains, selects thresholds, or opens test object arrays.
An optional complete E6 analysis comes from scripts/analyze_c_e6_comparison.py.
The older optional summary input remains supported for historical reports.
"""
from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
import html
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import shutil

import numpy as np

from .predictions import file_sha256


METHODS = ('raw', 'smooth16', 'pointsam_mask', 'repair_main')
LABELS = {'raw': 'Raw prompt', 'smooth16': '16-neighbor smoothing',
          'pointsam_mask': 'Point-SAM', 'repair_main': 'Main repair (DINO)'}
COLORS = {'raw': '#8a98a6', 'smooth16': '#536b9a', 'pointsam_mask': '#b7793e', 'repair_main': '#137e76'}
PROTOCOLS = {'text': 'Text · same-name part set', 'click': 'Click · single part instance'}
E6_ARMS = {'b_dino': 'Real + DINO', 'a_no_dino': 'Real, no DINO', 'sim': 'Simulated, no DINO'}
E6_BACKBONES = {'small': 'B small network', 'pointnet2': 'PointNet++'}


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def pct(value, digits=2):
    return '—' if value is None else f'{100 * value:.{digits}f}'


def ci(bounds):
    return f'[{pct(bounds[0])}, {pct(bounds[1])}]'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_e6_analysis(value):
    """Check the complete analysis contract, not a replacement for artifact audit."""
    require(value.get('status') == 'complete_development_comparison'
            and value.get('e6_completed_full_runs') == value.get('b_reference_runs') == 18,
            'E6 analysis requires all 18/18 audited runs and 18 B references')
    require(value.get('formal_groups') == 12 and value.get('prespecified_contrasts') == 14
            and value.get('n_independent_objects') == 55 and value.get('seeds_per_group') == 3
            and value.get('test_evaluated') is False, 'Invalid E6 development scope')
    bootstrap = value.get('bootstrap', {})
    require(bootstrap.get('num_resamples') == 5000 and bootstrap.get('alpha') == .05
            and bootstrap.get('seeds_averaged_first') is True
            and bootstrap.get('seed_uncertainty_in_ci') is False, 'Invalid E6 bootstrap contract')
    provenance = value.get('provenance', {})
    require(provenance.get('input_files_verified_in_supplied_audit') is True
            and provenance.get('metrics_recomputed_from_gt') is True
            and provenance.get('threshold_grids_independently_recomputed') == 36
            and provenance.get('independent_inference_performed') is False,
            'E6 requires independent GT/threshold recomputation, distinguished from inference')

    def number(v, lo=-1, hi=1):
        return isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v) and lo <= v <= hi

    def interval(v):
        return isinstance(v, list) and len(v) == 2 and all(number(n) for n in v) and v[0] <= v[1]

    groups = value.get('groups', {})
    require(set(groups) == set(PROTOCOLS), 'E6 needs both protocols')
    for protocol in PROTOCOLS:
        require(set(groups[protocol]) == set(E6_BACKBONES), 'E6 needs both backbones')
        for backbone in E6_BACKBONES:
            require(set(groups[protocol][backbone]) == set(E6_ARMS), 'E6 needs all three arms')
            for group in groups[protocol][backbone].values():
                require(group.get('n_seeds') == 3 and group.get('n_objects') == 55
                        and set(group.get('seed_scores', {})) == {'0', '1', '2'}, 'Incomplete E6 group')
                require(number(group['mean']['iou'], 0) and number(group['seed_std']['iou'], 0)
                        and interval(group['ci']['iou']), 'Invalid E6 group IoU statistics')
                scores = [group['seed_scores'][str(s)]['iou'] for s in range(3)]
                require(all(number(s, 0) for s in scores)
                        and np.isclose(np.mean(scores), group['mean']['iou'], atol=1e-12, rtol=0)
                        and np.isclose(np.std(scores, ddof=1), group['seed_std']['iou'], atol=1e-12, rtol=0),
                        'E6 group mean or seed SD differs from seed scores')
    expected = {(p, 'pointnet2/' + a, 'small/' + a) for p in PROTOCOLS for a in E6_ARMS}
    expected |= {(p, b + '/' + a, b + '/' + c) for p in PROTOCOLS for b in E6_BACKBONES
                 for a, c in [('b_dino', 'a_no_dino'), ('a_no_dino', 'sim')]}
    contrasts = value.get('comparisons', [])
    keys = [(r['protocol'], r['method'], r['baseline']) for r in contrasts]
    require(len(keys) == 14 and set(keys) == expected, 'Missing or duplicate E6 contrasts')
    for row in contrasts:
        stat = row['statistics']
        require(stat.get('n_objects') == 55 and stat.get('method_n_seeds') == stat.get('baseline_n_seeds') == 3
                and number(stat['mean']['iou']) and interval(stat['paired_ci']['iou'])
                and number(row['same_seed_delta_sd']['iou'], 0), 'Invalid E6 paired statistics')
        mb, ma = row['method'].split('/'); bb, ba = row['baseline'].split('/')
        method, baseline = groups[row['protocol']][mb][ma], groups[row['protocol']][bb][ba]
        require(np.isclose(stat['mean']['iou'], method['mean']['iou'] - baseline['mean']['iou'], atol=1e-12, rtol=0),
                'E6 contrast disagrees with its groups')
    runs = value.get('runs', [])
    expected_runs = {(p, b, a, s) for p in PROTOCOLS for b in E6_BACKBONES for a in E6_ARMS for s in range(3)}
    require(len(runs) == 36 and {(r['protocol'], r['backbone'], r['arm'], r['seed']) for r in runs} == expected_runs,
            'E6 run evidence must contain all 36 unique paired runs')
    for row in runs:
        expected_parameters = (15009 if row['arm'] == 'b_dino' else 11937) if row['backbone'] == 'small' else (178689 if row['arm'] == 'b_dino' else 172545)
        require(row.get('updates') == 4000 and row.get('parameters') == expected_parameters,
                'Unexpected E6 updates or model capacity')
        require(row['backbone'] != 'pointnet2' or row.get('device') == 'cpu',
                'This report contract expects the explicitly registered CPU E6 execution')
    return value


def e6_contrasts(value, backbone_only):
    return [r for r in value['comparisons'] if (r['method'].split('/')[0] != r['baseline'].split('/')[0]) == backbone_only]


def e6_plots(value, output, plt):
    """Two compact interval plots; no selected winner or clipped negative deltas."""
    paths = []
    for backbone_only, name, title in [(True, 'e6_backbone', 'PointNet++ minus corresponding B small network'),
                                       (False, 'e6_inputs', 'Within-backbone feature and prompt-source comparisons')]:
        rows = e6_contrasts(value, backbone_only)
        fig, ax = plt.subplots(figsize=(11, 4.3 if backbone_only else 5.2), constrained_layout=True)
        labels = []
        for index, row in enumerate(rows):
            mb, ma = row['method'].split('/'); _, ba = row['baseline'].split('/')
            label = E6_ARMS[ma] if backbone_only else E6_BACKBONES[mb] + ' · ' + ('DINO − no DINO' if ma == 'b_dino' else 'real − simulated')
            labels.append(row['protocol'].title() + ' · ' + label)
            stat = row['statistics']; low, high = np.array(stat['paired_ci']['iou']) * 100
            color = '#137e76' if row['protocol'] == 'text' else '#536b9a'
            ax.hlines(index, low, high, color=color, linewidth=2)
            ax.plot(stat['mean']['iou'] * 100, index, 'o', color=color)
        ax.set_yticks(range(len(rows)), labels); ax.invert_yaxis()
        ax.axvline(0, color='#8a98a6', linestyle='--', linewidth=1)
        ax.set_xlabel('Category-macro IoU difference (percentage points); paired-object 95% CI')
        ax.set_title(title, loc='left', weight='bold'); ax.grid(axis='x', alpha=.16)
        path = output / 'assets' / (name + '.png')
        fig.savefig(path); fig.savefig(path.with_suffix('.svg')); plt.close(fig); paths.append(path)
    return paths


def render_e6_analysis(doc, value, output, plt, execution_record=None):
    validate_e6_analysis(value)
    doc.heading('9. E6: completed backbone and input comparisons', anchor='e6')
    doc.paragraph('All 18 registered PointNet++ runs completed 4,000 updates from random initialization: two protocols × three arms × seeds 0, 1 and 2. The 18 corresponding B small-network runs are reused references, not newly retrained models. Separate 100-step timing jobs are excluded.', 'notice')
    doc.paragraph('Execution used the user’s own AWS account on c6i.xlarge CPU instances. Each paired backbone comparison shares audited training inputs, sample budgets, PCA and threshold rules, but the models are not parameter matched: 178,689 versus 15,009 parameters with DINO, and 172,545 versus 11,937 without DINO. These results do not isolate architecture from capacity, compute or numerical backend.')
    doc.paragraph('All values below are IoU percentages or percentage-point differences. Seeds are averaged within each object before 5,000 category-stratified paired-object bootstrap draws over 55 independent validation objects. The 95% intervals exclude training-seed uncertainty; three-seed sample SD is shown separately. Thresholds remain each run’s own seen-validation choice from 0.1–0.7; they are not recalibrated for this report.')
    rows = []
    for row in e6_contrasts(value, True):
        arm = row['method'].split('/')[1]; groups = value['groups'][row['protocol']]
        small, pn = groups['small'][arm], groups['pointnet2'][arm]
        rows.append([row['protocol'].title(), E6_ARMS[arm], pct(small['mean']['iou']) + ' ' + ci(small['ci']['iou']),
                     pct(pn['mean']['iou']) + ' ' + ci(pn['ci']['iou']),
                     pct(small['seed_std']['iou']) + ' / ' + pct(pn['seed_std']['iou']),
                     pct(row['statistics']['mean']['iou']), ci(row['statistics']['paired_ci']['iou']),
                     pct(row['same_seed_delta_sd']['iou'])])
    doc.table(['Protocol', 'Arm', 'B IoU % [object CI]', 'PN++ IoU % [object CI]', 'Seed SD pp (B / PN++)',
               'PN++ − B pp', 'Paired CI pp', 'Delta seed SD pp'], rows)
    paths = e6_plots(value, output, plt)
    doc.image(paths[0], 'Six prespecified backbone comparisons. Positive differences favor PointNet++; every registered arm is shown.', output)
    rows = []
    for row in e6_contrasts(value, False):
        backbone, arm = row['method'].split('/')
        rows.append([row['protocol'].title(), E6_BACKBONES[backbone], 'Real DINO − real no DINO' if arm == 'b_dino' else 'Real no DINO − simulated no DINO',
                     pct(row['statistics']['mean']['iou']), ci(row['statistics']['paired_ci']['iou']), pct(row['same_seed_delta_sd']['iou'])])
    doc.table(['Protocol', 'Backbone', 'Input contrast', 'Delta IoU pp', 'Paired CI pp', 'Delta seed SD pp'], rows)
    doc.image(paths[1], 'Eight prespecified input contrasts. Source comparisons hold DINO absent and evaluate both models on real validation prompts.', output)
    doc.paragraph('These are repeatedly inspected seen-validation results, not final-test or unseen-category evidence. The object intervals condition on six observed categories and selected thresholds; they neither correct selection optimism nor adjust for the 14 comparisons. A positive estimate is not, by itself, proof of general backbone superiority or downstream editing gains.', 'warning')
    doc.paragraph('The analysis rechecks artifact bindings, independently recomputes validation metrics from saved probabilities and ground truth, and verifies all 36 seven-threshold grids and target → object → category aggregation. It does not independently repeat training or rerun E6 checkpoint inference. The independent replay in Section 8 applies to B’s reference models. CPU execution does not establish GPU speed or hardware/precision equivalence. No final-test arrays were evaluated.')
    links = [('Complete E6 analysis and per-run evidence', 'evidence/e6_analysis.json'),
             ('Registered 18-run study', 'evidence/e6_execution_plan.json')]
    if execution_record:
        links.append(('Own-account execution record (authorization and budget estimates, not an invoice)', execution_record))
    if (output / 'evidence' / 'e6_interpretation.md').is_file():
        links.append(('Protocol-dependent findings and next team decisions', 'evidence/e6_interpretation.md'))
    doc.links(links)


def validate_offline(content, output):
    class Links(HTMLParser):
        def __init__(self):
            super().__init__()
            self.ids, self.links, self.images = [], [], []

        def handle_starttag(self, tag, attributes):
            attrs = dict(attributes)
            if 'id' in attrs:
                self.ids.append(attrs['id'])
            if tag == 'a':
                self.links.append(attrs.get('href', ''))
            if tag == 'img':
                self.images.append(attrs.get('src', ''))

    parser = Links()
    parser.feed(content)
    for link in parser.links:
        if link.startswith('#'):
            require(link[1:] in parser.ids, 'Broken section link: ' + link)
        else:
            require('://' not in link and not Path(link).is_absolute()
                    and (output / link).is_file(), 'Nonportable or broken file link: ' + link)
    require(all(p.startswith('data:image/png;base64,') for p in parser.images), 'Nonembedded figure')
    return {'html_parsed': True, 'relative_and_anchor_links_verified': len(parser.links),
            'embedded_figures': len(parser.images), 'external_asset_dependencies': 0,
            'browser_screenshot_verified': False,
            'note': 'Structural and offline dependency checks. Visual plot review is a separate check.'}


class Document:
    def __init__(self):
        self.html, self.md = [], []

    def heading(self, title, level=2, anchor=None):
        attr = f' id="{anchor}"' if anchor else ''
        self.html.append(f'<h{level}{attr}>{html.escape(title)}</h{level}>')
        self.md.append('#' * level + ' ' + title + '\n')

    def paragraph(self, text, style=None):
        attr = f' class="{style}"' if style else ''
        self.html.append(f'<p{attr}>{html.escape(text)}</p>')
        self.md.append(text + '\n')

    def table(self, headings, rows):
        self.html.append('<div class="table-wrap"><table><thead><tr>' + ''.join(
            f'<th>{html.escape(str(v))}</th>' for v in headings) + '</tr></thead><tbody>' + ''.join(
            '<tr>' + ''.join(f'<td>{html.escape(str(v))}</td>' for v in row) + '</tr>' for row in rows)
            + '</tbody></table></div>')
        self.md += ['| ' + ' | '.join(map(str, headings)) + ' |', '| ' + ' | '.join('---' for _ in headings) + ' |']
        self.md += ['| ' + ' | '.join(str(v).replace('|', '/') for v in row) + ' |' for row in rows]
        self.md.append('')

    def image(self, path, title, output):
        relative = path.relative_to(output).as_posix()
        encoded = base64.b64encode(path.read_bytes()).decode()
        self.html.append(f'<figure><img alt="{html.escape(title)}" src="data:image/png;base64,{encoded}"><figcaption>{html.escape(title)}</figcaption></figure>')
        self.md.append(f'![{title}]({relative})\n')

    def details(self, title):
        self.html.append(f'<details><summary>{html.escape(title)}</summary>')
        self.md.append('### ' + title + '\n')

    def end_details(self):
        self.html.append('</details>')

    def links(self, rows):
        self.html.append('<ul>' + ''.join(f'<li><a href="{html.escape(path)}">{html.escape(label)}</a></li>' for label, path in rows) + '</ul>')
        self.md += [f'- [{label}]({path})' for label, path in rows] + ['']


def plots(summary, output):
    os.environ.setdefault('MPLCONFIGDIR', str(output / '.matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'savefig.dpi': 170,
                         'axes.spines.top': False, 'axes.spines.right': False})
    assets = output / 'assets'
    assets.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
    for ax, protocol in zip(axes, PROTOCOLS):
        rows = summary['tables']['calibrated'][protocol]['segmentation']
        means = np.array([rows[m]['mean']['iou'] * 100 for m in METHODS])
        intervals = np.array([rows[m]['ci']['iou'] for m in METHODS]) * 100
        ax.bar(range(4), means, color=[COLORS[m] for m in METHODS], width=.65)
        ax.errorbar(range(4), means, yerr=np.vstack((means - intervals[:, 0], intervals[:, 1] - means)),
                    fmt='none', color='#26333e', capsize=4, linewidth=1.3)
        for i, value in enumerate(means):
            ax.text(i, intervals[i, 1] + 1.5, f'{value:.2f}', ha='center', weight='bold')
        ax.set_xticks(range(4), ['Raw', 'Smoothing', 'Point-SAM', 'Main repair'])
        ax.set_title(PROTOCOLS[protocol], loc='left', weight='bold')
        ax.set_ylim(0, 65); ax.set_ylabel('Category-macro IoU (%)')
        ax.grid(axis='y', alpha=.16); ax.set_axisbelow(True)
    fig.suptitle('E4 · Selected thresholds on seen validation', x=.02, ha='left', fontsize=15, weight='bold')
    fig.savefig(assets / 'e4_iou.png'); fig.savefig(assets / 'e4_iou.svg'); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), constrained_layout=True)
    operations = ('stretch/soft', 'stretch/hard', 'bend/soft', 'bend/hard')
    for ax, protocol in zip(axes, PROTOCOLS):
        rows = summary['tables']['calibrated'][protocol]['edits']
        for index, method in enumerate(METHODS):
            centers = np.arange(4) + (index - 1.5) * .18
            means = np.array([rows[op][method]['mean']['success'] for op in operations]) * 100
            intervals = np.array([rows[op][method]['ci']['success'] for op in operations]) * 100
            ax.errorbar(centers, means, yerr=np.vstack((means - intervals[:, 0], intervals[:, 1] - means)),
                        fmt='o', color=COLORS[method], markersize=5, capsize=2, label=LABELS[method])
        ax.set_xticks(range(4), ['Stretch\nsoft', 'Stretch\nhard', 'Bend\nsoft', 'Bend\nhard'])
        ax.set_title(PROTOCOLS[protocol], loc='left', weight='bold')
        ax.set_ylim(-.6, 14); ax.set_ylabel('Successful controlled edits (%)')
        ax.grid(axis='y', alpha=.16); ax.set_axisbelow(True)
    axes[0].legend(loc='upper left', frameon=False, fontsize=9)
    fig.suptitle('E5 · Better selection still rarely meets every edit criterion', x=.02, ha='left', fontsize=14, weight='bold')
    fig.savefig(assets / 'e5_success.png'); fig.savefig(assets / 'e5_success.svg'); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
    for ax, protocol in zip(axes, PROTOCOLS):
        rows = summary['tables']['calibrated'][protocol]['segmentation']
        cats = sorted(rows['raw']['categories'])
        values = np.array([[100 * (rows['repair_main']['categories'][c]['metrics']['iou'] - rows[m]['categories'][c]['metrics']['iou'])
                            for m in METHODS[:-1]] for c in cats])
        im = ax.imshow(values, cmap='BrBG', vmin=-30, vmax=30, aspect='auto')
        for i in range(len(cats)):
            for j in range(3):
                ax.text(j, i, f'{values[i,j]:+.1f}', ha='center', va='center',
                        color='white' if abs(values[i,j]) > 18 else '#182b35')
        ax.set_xticks(range(3), ['vs raw', 'vs smoothing', 'vs Point-SAM'])
        ax.set_yticks(range(len(cats)), [f"{c} (n={rows['raw']['categories'][c]['n_objects']})" for c in cats])
        ax.set_title(PROTOCOLS[protocol], loc='left', weight='bold')
    fig.colorbar(im, ax=axes, shrink=.75, label='Main minus baseline IoU (percentage points)')
    fig.suptitle('Category variation · a macro gain is not a gain in every category', x=.02, ha='left', fontsize=14, weight='bold')
    fig.savefig(assets / 'category_deltas.png'); fig.savefig(assets / 'category_deltas.svg'); plt.close(fig)
    return plt


def make_cases(summary, output, objects, plt):
    """First ID/target in each observed E5 outcome stratum, seed 0 only."""
    all_cases = []
    strata = [(True, True, 'Both pass'), (True, False, 'Main passes; Point-SAM fails'),
              (False, True, 'Point-SAM passes; main fails'), (False, False, 'Both fail')]
    for protocol in PROTOCOLS:
        run = next(r for r in summary['runs'] if r['condition'] == 'calibrated' and r['protocol'] == protocol and r['seed'] == 0)
        run_root = Path(run['output'])
        records = read(run_root / protocol / 'edit_records.json')
        seg = read(run_root / protocol / 'records.json')
        e = {m: {(r['object_id'], int(r['target_id'])): r for r in records[m + '/bend/hard']} for m in METHODS}
        s = {m: {(r['object_id'], int(r['target_id'])): r for r in seg[m]} for m in METHODS}
        for index, (main_ok, baseline_ok, title) in enumerate(strata):
            eligible = [key for key in sorted(e['repair_main'])
                        if e['repair_main'][key]['evaluation']['valid'] and e['pointsam_mask'][key]['evaluation']['valid']
                        and e['repair_main'][key]['evaluation']['success'] == main_ok
                        and e['pointsam_mask'][key]['evaluation']['success'] == baseline_ok]
            if not eligible:
                all_cases.append({'protocol': protocol, 'stratum': title, 'eligible_targets': 0, 'status': 'no_case'})
                continue
            oid, target_id = eligible[0]
            folder = objects / oid
            meta = read(folder / 'meta.json')
            require(meta['split'] == 'val' and meta['seen'] is True, 'Case outside seen validation')
            points = np.load(folder / 'points.npy', allow_pickle=False)
            gt_file = 'gt_mask_set.npy' if protocol == 'text' else 'gt_mask_instance.npy'
            target_key = 'set_targets' if protocol == 'text' else 'instance_targets'
            gt = np.load(folder / gt_file, allow_pickle=False)[target_id].astype(bool)
            masks, predicted_paths = {}, {}
            for m in METHODS:
                p = run_root / 'predictions' / m / protocol / (oid + '.npy')
                masks[m] = np.load(p, allow_pickle=False)[target_id] >= run['thresholds'][m]
                predicted_paths[m] = file_sha256(p)
            fig, axes = plt.subplots(1, 5, figsize=(15, 3.7), subplot_kw={'projection': '3d'})
            lo, hi = points.min(0), points.max(0)
            center, half = (lo + hi) / 2, np.ptp(points, axis=0).max() / 2
            for ax, method in zip(axes, ('gt', *METHODS)):
                colors = np.full(len(points), '#d6dde2', dtype='<U7')
                if method == 'gt':
                    colors[gt] = '#137e76'; label = 'Ground truth\nselection reference'
                else:
                    mask = masks[method]
                    colors[gt & mask] = '#137e76'
                    colors[~gt & mask] = '#d45c49'
                    colors[gt & ~mask] = '#d8a324'
                    evaluation = e[method][(oid, target_id)]['evaluation']
                    label = f"{LABELS[method]}\nIoU {pct(s[method][(oid,target_id)]['metrics']['iou'],1)}% · E5 {'PASS' if evaluation['success'] else 'FAIL'}"
                order = np.argsort(colors != '#d6dde2', kind='stable')
                ax.scatter(points[order,0], points[order,2], points[order,1], s=3.4, c=colors[order], alpha=.86, linewidths=0)
                ax.set_xlim(center[0]-half, center[0]+half); ax.set_ylim(center[2]-half, center[2]+half)
                ax.set_zlim(center[1]-half, center[1]+half); ax.set_box_aspect((1,1,1)); ax.set_axis_off()
                ax.view_init(20, 35); ax.set_title(label, fontsize=9)
            fig.suptitle(f"{protocol.upper()} · {title} · {meta['category']} · target {target_id}", x=.02, ha='left', fontsize=13, weight='bold')
            fig.subplots_adjust(left=.01, right=.99, top=.76, bottom=.02, wspace=0)
            path = output / 'assets' / f'case_{protocol}_{index}.png'
            fig.savefig(path); plt.close(fig)
            case = {'protocol': protocol, 'stratum': title, 'eligible_targets': len(eligible),
                    'status': 'rendered', 'object_id': oid, 'target_id': target_id, 'category': meta['category'],
                    'target': meta[target_key][target_id], 'seed': 0, 'operator': 'bend', 'mode': 'hard',
                    'selection_rule': 'Lexicographically first object ID, then numeric target index, in each valid observed (main, Point-SAM) E5 success stratum. Outcome-conditioned diagnostic examples; not a representative sample.',
                    'thresholds': run['thresholds'], 'image': path.relative_to(output).as_posix(),
                    'points_sha256': file_sha256(folder / 'points.npy'), 'gt_sha256': file_sha256(folder / gt_file),
                    'prediction_sha256': predicted_paths,
                    'methods': {m: {'segmentation': s[m][(oid,target_id)]['metrics'],
                                     'edit': e[m][(oid,target_id)]['evaluation']} for m in METHODS}}
            all_cases.append(case)
    write(output / 'evidence' / 'case_manifest.json', all_cases)
    return all_cases


def render(main_summary, replay_audit, objects, output, e6_summary=None, overwrite=False,
           execution_plan=None, execution_hold=None, execution_proposal=None,
           e6_analysis=None, execution_record=None):
    main_summary, replay_audit, objects, output = map(lambda x: Path(x).resolve(), (main_summary, replay_audit, objects, output))
    require(overwrite or not output.exists(), 'Output exists; pass --overwrite explicitly to regenerate this report')
    source, replay = read(main_summary), read(replay_audit)
    require(not (e6_summary and e6_analysis), 'Choose either legacy --e6-summary or complete --e6-analysis')
    require(not execution_record or e6_analysis, '--execution-record requires --e6-analysis')
    analysis = validate_e6_analysis(read(e6_analysis)) if e6_analysis else None
    e6 = read(e6_summary) if e6_summary else None
    if e6:
        require(e6.get('test_evaluated') is False and e6.get('status') in ('complete', 'partial', 'waiting'), 'Invalid E6 development summary')
    repo = Path(__file__).resolve().parents[3]
    registration = repo / 'outputs' / 'c_e6_click_text_registration_20261125'
    execution_plan = Path(execution_plan or registration / 'plan.json').resolve()
    plan = read(execution_plan)
    if analysis:
        execution_record = Path(execution_record or repo / 'docs' / 'c_e6_own_aws_execution_20261125.md').resolve()
        require(execution_record.is_file() and execution_record.suffix in ('.md', '.json', '.txt'), 'Execution record must be a local Markdown, text or JSON file')
        evidence_sources = [(execution_plan, 'e6_execution_plan.json'),
                            (Path(e6_analysis).resolve(), 'e6_analysis.json'),
                            (execution_record, 'e6_execution_record' + execution_record.suffix)]
        pretraining_audit = repo / 'docs' / 'c_pointsam_pretraining_audit_20261125.md'
        if pretraining_audit.is_file():
            evidence_sources.append((pretraining_audit, 'pointsam_pretraining_audit.md'))
        interpretation = repo / 'docs' / 'c_e6_results_20261125.md'
        if interpretation.is_file():
            evidence_sources.append((interpretation, 'e6_interpretation.md'))
        execution_state = analysis['status']
    else:
        execution_hold = Path(execution_hold or registration / 'execution_hold.json').resolve()
        execution_proposal = Path(execution_proposal or repo / 'docs' / 'c_e6_gpu_execution_proposal_20261125.md').resolve()
        hold = read(execution_hold)
        require(hold['plan_sha256'] == file_sha256(execution_plan), 'Execution hold binds a different plan')
        execution_state = hold['status']
        evidence_sources = [(execution_plan, 'e6_execution_plan.json'), (execution_hold, 'e6_execution_hold.json'),
                            (execution_proposal, 'e6_gpu_execution_proposal.md')]
    full_runs = [r for r in plan['runs'] if r['stage'] == 'development']
    require(len(full_runs) == 18 and all(r['config']['steps'] == 4000 for r in full_runs), 'Unexpected E6 registration')
    require({p: sum(r['config']['protocol'] == p for r in full_runs) for p in PROTOCOLS}
            == {'text': 9, 'click': 9}, 'E6 registration must cover both protocols')
    require(source['test_evaluated'] is False and replay['test_arrays_read'] is False, 'Development-only report required')
    require(read(main_summary.parent / 'status.json')['status'] == 'complete', 'Main comparison incomplete')
    require(replay['status'] == 'complete' and replay['replayed_runs'] == 18, 'Reference replay incomplete')
    output.mkdir(parents=True, exist_ok=True)
    (output / 'evidence').mkdir(exist_ok=True)
    for path, name in [(main_summary, 'main_summary.json'), (replay_audit, 'replay_audit.json')]:
        shutil.copy2(path, output / 'evidence' / name)
    shutil.copy2(replay_audit.parent / 'AUDIT.md', output / 'evidence' / 'replay_audit.md')
    for path, name in evidence_sources:
        shutil.copy2(path, output / 'evidence' / name)
    plt = plots(source, output)
    cases = make_cases(source, output, objects, plt)
    doc = Document()
    doc.heading('Selection repair: what the validation evidence supports', 1)
    doc.paragraph('C / Yunxiang · E4 selection, E5 controlled editing and reference replay' + (' · complete E6 architecture comparisons' if analysis else '') + ' · 25 November 2026', 'eyebrow')
    doc.paragraph('Development evidence only. These 55 seen-category objects were used repeatedly to choose methods, adapters and thresholds. No final-test semantic evaluation has been run. Three training seeds do not turn 55 objects into 165 independent objects.', 'notice')
    tables = source['tables']['calibrated']
    text, click = tables['text'], tables['click']
    best_edit = max((v['repair_main']['mean']['success'], p, k)
                    for p in PROTOCOLS for k, v in tables[p]['edits'].items())
    doc.heading('1. Readout', anchor='readout')
    doc.table(['Question', 'Observed answer', 'Interpretation'], [
        ['Does the main model help text selection?', f"{pct(text['segmentation']['repair_main']['mean']['iou'])}% IoU; {pct(text['paired_segmentation']['smooth16']['mean']['iou'])} pp above smoothing", 'A positive development result, conditional on selected thresholds.'],
        ['Does it beat Point-SAM for clicks?', f"Main {pct(click['segmentation']['repair_main']['mean']['iou'])}% vs Point-SAM {pct(click['segmentation']['pointsam_mask']['mean']['iou'])}%", 'No observed superiority; the paired interval includes zero.'],
        ['Are subsequent edits reliable?', f"Best calibrated-table main success {pct(best_edit[0])}% ({best_edit[1]}, {best_edit[2]})", 'No. Most edits still fail at least one fixed criterion.'],
        ['Can the supplied small-network outputs be reproduced?', f"{replay['exact_equal_arrays']}/{replay['replayed_arrays']} arrays exactly equal", 'Independent inference is verified; training was not independently repeated.'],
        ['Is backbone robustness established?', 'E6: 18/18 full runs; six paired backbone comparisons' if analysis else 'E6: ' + (e6['status'] if e6 else 'data scope cleared; execution paused pending resource and budget approval'),
         'Complete development comparisons; no final-test or parameter-matched claim.' if analysis else ('See the supplied audited comparisons below.' if e6 and e6.get('comparisons') else 'No PointNet++ conclusion or invented scores.')]])
    doc.image(output / 'assets' / 'e4_iou.png', 'Category-macro IoU with 95% object bootstrap intervals. These intervals condition on selected development settings.', output)

    doc.heading('2. Task, model and comparison contract', anchor='contract')
    doc.paragraph('The task is selection repair on a single 3D object: recover the target part set (text protocol) or target instance (click protocol) from geometry, a noisy lifted prompt and visibility features. It is not temporal tracking, human-to-dog motion transfer or a general 3D generator.')
    doc.table(['Component', 'Actual configuration'], [
        ['Data', '290 seen training objects; 55 seen validation objects; 2,048 points per object. Final-test arrays are excluded here.'],
        ['Main model', 'Small PointNet-style repair network; direct head; DINO features projected to 64 PCA components; 15,009 trainable parameters.'],
        ['Training budget', '4,000 updates × batch 4; Adam, learning rate 0.001; BCE weight 1 + Dice weight 1; seeds 0, 1, 2.'],
        ['Raw / smoothing', 'Original lifted probabilities; 16-neighbor visible-only mean with self included.'],
        ['Point-SAM click', 'Same exact positive click xyz and count. Raw click mask is not supplied to Point-SAM.'],
        ['Point-SAM text', 'Raw text probabilities → visible-mask handling → logits → dense mask prompt; no sparse clicks.'],
        ['Input-budget interpretation', 'Same originating user-prompt budget, different input representations and external pretraining. This is a system comparison, not a network-only ablation.']])
    doc.paragraph('Point-SAM text mask versus top-4-point adaptation was selected previously on seen validation. Unknown text points become negative mask evidence because the official mask encoder has no separate visibility channel. Candidate masks are selected only by the model’s predicted quality, never per-target GT IoU. Ground truth was not read by Point-SAM inference; the simulated click construction itself is GT-assisted.')

    doc.heading('3. Thresholds and statistical unit', anchor='thresholds')
    threshold_rows = []
    for run in source['runs']:
        if run['condition'] == 'calibrated':
            threshold_rows.append([run['protocol'], run['seed'], *[run['thresholds'][m] for m in METHODS]])
    doc.table(['Protocol', 'Model seed', 'Raw', 'Smoothing', 'Point-SAM', 'Main repair'], threshold_rows)
    doc.paragraph('All methods use the same candidate grid {0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7}. The objective is category-macro IoU on seen validation. The exact B Python key is (IoU, −abs(threshold−0.5), −threshold); floating-point arithmetic governs exact ties. B’s frozen selected threshold is retained for each seed. A common 0.5 is reported separately, not substituted for the selected thresholds.')
    doc.paragraph('Aggregation is target → object mean → category mean → equal mean of six categories. The 95% percentile intervals use 5,000 within-category object bootstrap resamples, seed 20261125. Model seeds are averaged per object before resampling; training-seed SD is reported separately. Pairwise intervals resample the same objects in both arms. These intervals do not include threshold/model-selection uncertainty and cannot repair validation selection bias.')

    doc.heading('4. E4: selection accuracy and category variation', anchor='e4')
    for protocol in PROTOCOLS:
        t = tables[protocol]
        doc.heading(PROTOCOLS[protocol], 3)
        n = t['segmentation']['raw']
        doc.paragraph(f"{n['n_objects']} independent objects; {n['n_targets']} targets. Values below are percentages; seed SD is in percentage points.")
        doc.table(['Method', 'IoU', '95% object CI', 'Seed SD', 'Precision', 'Recall', 'Background FPR', 'Empty'], [
            [LABELS[m], pct(v['mean']['iou']), ci(v['ci']['iou']), pct(v['seed_std']['iou']),
             pct(v['mean']['precision']), pct(v['mean']['recall']), pct(v['mean']['background_fpr']), pct(v['mean']['empty_selection'])]
            for m, v in t['segmentation'].items()])
        doc.table(['Main minus baseline', 'IoU difference (pp)', 'Paired object 95% CI (pp)'], [
            [LABELS[m], pct(v['mean']['iou']), ci(v['paired_ci']['iou'])] for m, v in t['paired_segmentation'].items()])
        main = t['segmentation']['repair_main']
        doc.paragraph('Main-model seed IoU: ' + '; '.join(f"seed {seed}: {pct(v['iou'])}%" for seed, v in main['seed_scores'].items()) + '.')
    doc.image(output / 'assets' / 'category_deltas.png', 'Main minus baseline by category, at each method’s selected threshold. Category gains are uneven; the five Mug objects deserve particular caution.', output)
    contributions = []
    for protocol in PROTOCOLS:
        rows = tables[protocol]['segmentation']
        mug_delta = (rows['repair_main']['categories']['Mug']['metrics']['iou']
                     - rows['smooth16']['categories']['Mug']['metrics']['iou'])
        contribution = mug_delta / len(rows['raw']['categories'])
        full_delta = tables[protocol]['paired_segmentation']['smooth16']['mean']['iou']
        contributions.append(f'{protocol}: {pct(contribution)} of {pct(full_delta)} percentage points')
    doc.paragraph('The improvement over smoothing is concentrated in Mug: its contribution to the equal-category macro difference is '
                  + '; '.join(contributions) + '. This is a decomposition of the existing main metric, not a new benchmark with categories removed. '
                  'It limits a claim of broad, category-independent gains; Lamp is a counterexample in both protocols.', 'warning')
    doc.details('Complete category means')
    for protocol in PROTOCOLS:
        rows = tables[protocol]['segmentation']
        doc.heading(PROTOCOLS[protocol], 3)
        doc.table(['Category', 'Objects', 'Raw IoU (%)', 'Smooth IoU (%)', 'Point-SAM IoU (%)', 'Main IoU (%)'], [
            [c, rows['raw']['categories'][c]['n_objects'], *[pct(rows[m]['categories'][c]['metrics']['iou']) for m in METHODS]]
            for c in sorted(rows['raw']['categories'])])
    doc.end_details()
    doc.details('Supplementary common-threshold 0.5 comparison')
    doc.paragraph('This exposes sensitivity to threshold policy. It is not the primary equal-search-budget table. Soft E5 weights do not depend on this threshold policy and are exactly unchanged.')
    for protocol in PROTOCOLS:
        t = source['tables']['fixed_0_5'][protocol]
        doc.heading(PROTOCOLS[protocol], 3)
        doc.table(['Method', 'IoU (%)', '95% CI', 'Seed SD (pp)', 'Precision (%)', 'Recall (%)'], [
            [LABELS[m], pct(v['mean']['iou']), ci(v['ci']['iou']), pct(v['seed_std']['iou']), pct(v['mean']['precision']), pct(v['mean']['recall'])]
            for m, v in t['segmentation'].items()])
        doc.table(['Main minus baseline', 'IoU difference (pp)', 'Paired CI (pp)'], [
            [LABELS[m], pct(v['mean']['iou']), ci(v['paired_ci']['iou'])] for m, v in t['paired_segmentation'].items()])
        doc.table(['Hard E5 at common 0.5', 'Raw success %', 'Smooth success %', 'Point-SAM success %', 'Main success %', 'Main object CI'], [
            [op, *[pct(t['edits'][op + '/hard'][m]['mean']['success']) for m in METHODS],
             ci(t['edits'][op + '/hard']['repair_main']['ci']['success'])] for op in ('stretch', 'bend')])
    doc.end_details()

    doc.heading('5. E5: controlled editing, including failures', anchor='e5')
    controls = source['unique_gt_controls']
    doc.paragraph(f"Ground-truth selection controls pass {controls['passed']}/{controls['checks']} unique target/operator checks. They verify the implementation and metric reference, not the reliability of predicted selections. These checks still come from the same 55 independent objects.")
    doc.paragraph('All methods use the same fixed point cloud, Y-up frame and geometry-only pivot at the object bounding-box bottom. Stretch is 1.2× along Y; bend is 20° about Z over the object’s Y extent. Soft weights use the original probabilities; hard weights use each method’s selected threshold. Success requires all three: completion in [0.8,1.2], target displacement NRMSE ≤0.5 and background RMS ≤0.002 × object height. No threshold has been relaxed after viewing outcomes.')
    doc.paragraph('These are controlled, selection-weighted point displacements. They do not test mesh connectivity, topology, collisions, contact or natural deformation. Low overall success must be reported alongside improvements; soft scores are not assumed to be calibrated probabilities.', 'warning')
    doc.image(output / 'assets' / 'e5_success.png', 'E5 success means satisfying every criterion simultaneously. Hard and soft modes are separate results; intervals use objects, not points or edit instances.', output)
    for protocol in PROTOCOLS:
        doc.details(PROTOCOLS[protocol] + ' · complete E5 results and paired success differences')
        t = tables[protocol]
        for op, methods in t['edits'].items():
            doc.heading(op.replace('/', ' / '), 3)
            doc.table(['Method', 'Success %', '95% CI', 'Seed SD pp', 'Completion', 'Target NRMSE', 'BG RMS / H %', 'Empty %', 'Fail completion %', 'Fail target %', 'Fail BG %'], [
                [LABELS[m], pct(v['mean']['success']), ci(v['ci']['success']), pct(v['seed_std']['success']),
                 f"{v['mean']['completion']:.3f}", f"{v['mean']['target_nrmse']:.3f}", pct(v['mean']['non_target_rms_over_height'],3),
                 pct(v['mean']['empty_selection']), pct(v['mean']['failed_completion']), pct(v['mean']['failed_target_nrmse']), pct(v['mean']['failed_non_target_rms'])]
                for m, v in methods.items()])
            doc.table(['Main minus baseline', 'Success difference (pp)', 'Paired object CI (pp)'], [
                [LABELS[m], pct(v['mean']['success']), ci(v['paired_ci']['success'])] for m, v in t['paired_edits'][op].items()])
        doc.end_details()
    invalid = sum(v for t in tables.values() for op in t['invalid_edit_records'].values() for method in op.values() for v in method.values())
    doc.paragraph(f'Invalid/degenerate edit records across the calibrated run records: {invalid}. Empty predictions remain failures. Failure-reason rates can overlap, so their sum is not an overall failure rate. All tables are category macro averages, not pooled target rates.')
    doc.paragraph('Timing of protocol decisions: the three success limits already occur in the prior specification, and the fixed 1.2× / 20° implementation was recorded on 25 November before the current main-model handoff. Baseline development results had already been viewed. This report does not retrospectively describe the work as a first preregistration made before any results.')

    doc.heading('6. Deterministic diagnostic cases: preserve wins and losses', anchor='cases')
    doc.paragraph('Use seed 0, calibrated thresholds and bend/hard only. For each protocol, take the first object ID and numeric target index in each observed outcome stratum: both methods pass, main only passes, Point-SAM only passes, neither passes. All nonempty strata are retained. This rule is reproducible but outcome-conditioned; the gallery is not a representative or preregistered sample. No mesh assets are used.')
    doc.paragraph('Green = true positive; red = false positive; gold = missed target; gray = true background. The GT column marks the target. PASS/FAIL refers to the fixed E5 bend test; displayed clouds show selection errors before editing.')
    for case in cases:
        if case['status'] != 'rendered':
            doc.paragraph(f"{case['protocol']} / {case['stratum']}: no eligible case.")
            continue
        doc.details(f"{case['protocol'].upper()} · {case['stratum']} ({case['eligible_targets']} eligible targets)")
        doc.image(output / case['image'], f"{case['category']} · {case['object_id']} · target {case['target_id']} · seed 0", output)
        doc.table(['Method', 'E5 result', 'Completion', 'Target NRMSE', 'BG RMS / H %'], [
            [LABELS[m], 'PASS' if v['edit']['success'] else 'FAIL', f"{v['edit']['completion']:.3f}",
             f"{v['edit']['target_nrmse']:.3f}", pct(v['edit']['non_target_rms_over_height'],3)] for m,v in case['methods'].items()])
        doc.end_details()

    doc.heading('7. Point-SAM: version, information and transfer limits', anchor='pointsam')
    doc.paragraph('The baseline uses public official pretrained weights and no project fine-tuning. Source commit: 25f4fd9675479f3c951e830771595855ff7ed466. Checkpoint SHA-256: bfe0aa4fee2d3c08251271e597954e6a2d26209d003c724d0ff049f578410ab2. The actual run has 311,042,348 parameters, 512 groups and 64 neighbors per group.')
    doc.paragraph('The reported run is the portable CPU adapter: PyTorch FPS and gather replace the original extensions, and ordinary LayerNorm replaces Apex fused LayerNorm. No numerical equivalence to the official CUDA path has been established. RGB is projected from existing rendered views; unknown RGB is neutral gray. RGB follows the official training/evaluation [−1,1] normalization, and point centering/scaling depends only on geometry.')
    doc.paragraph('External-pretraining overlap with PartNet/ShapeNet-derived objects cannot be excluded. “No project fine-tuning” must not be rewritten as “strictly unseen to Point-SAM.” The comparison also does not match training-data volume, parameter count, input representation or wall-clock cost. Point-SAM click and text must be described separately as above.')
    if analysis and (output / 'evidence' / 'pointsam_pretraining_audit.md').is_file():
        doc.paragraph('The primary-source audit confirms that the Point-SAM paper explicitly reports PartNet, PartNet-Mobility and ShapeNet-derived training data, among other sources. Some data are publicly available. However, the specific released checkpoint is not bound to an object-ID manifest sufficient to compare against our 55 validation assets. Dataset-family exposure is documented; exact object overlap is unknown. This establishes neither zero overlap nor confirmed contamination, and does not identify the cause of any performance difference.')
        doc.links([('Point-SAM pretraining audit with primary-source references', 'evidence/pointsam_pretraining_audit.md')])

    doc.heading('8. Reproducibility: original evidence and subsequent verification', anchor='replay')
    doc.paragraph('The E4/E5 job originally imported predictions-only artifacts. Its saved metadata remains unchanged. A later package supplied the missing checkpoints and PCA; this is a separate, additional verification record, not a retroactive rewrite of the original job.')
    doc.table(['Audit item', 'Verified result'], [
        ['Frozen B code', '19 source-file hashes match commit 79dfa29c3fe0a70264bc7b2e05655af07e53d8be'],
        ['Inputs', f"{replay['verified_unique_input_files']} unique train/val files verified by SHA-256; point and target orders checked"],
        ['Checkpoints / inference', f"18 strict loads; 55 seen-val objects each; {replay['exact_equal_arrays']}/{replay['replayed_arrays']} replayed arrays exactly equal"],
        ['Numerical differences', f"Maximum absolute probability error {replay['max_absolute_error']:g}; frozen-threshold point differences {replay['frozen_threshold_mask_differences']}"],
        ['Earlier main predictions', f"All {replay['previous_main_dino_arrays_identical']} DINO prediction arrays match the previous main handoff byte-for-byte"],
        ['PCA', 'All six artifacts share SHA-256 4cb6a3d6a7aacaf9e517ca3962c02b0c6c1fc7d52cbd25e43296aabaf402a913'],
        ['Claim boundary', 'Independent validation inference verified; training execution not independently repeated']])
    env = replay['environment']
    doc.paragraph(f"Replay environment: {env['platform']}; Python {env['python']}, PyTorch {env['torch']}, NumPy {env['numpy']}, SciPy {env['scipy']}; CPU. B’s source audits declare PyTorch 2.5.1 and NumPy 1.26.4. Exact agreement is an observed result for these saved models and inputs, not a blanket cross-platform guarantee.")

    if analysis:
        render_e6_analysis(doc, analysis, output, plt, 'evidence/e6_execution_record' + execution_record.suffix)
    else:
        doc.heading('9. E6 status and the next decision', anchor='e6')
        if e6_summary:
            shutil.copy2(e6_summary, output / 'evidence' / 'e6_summary.json')
            doc.paragraph('E6 status: ' + e6['status'] + '. ' + e6.get('note', ''))
            if e6.get('comparisons'):
                doc.table(['Protocol', 'Arm', 'Backbone', 'Seeds', 'Updates', 'Parameters', 'IoU %', 'Object CI', 'Seed SD pp', 'Delta vs small pp', 'Paired CI pp'], [
                    [r['protocol'], r['arm'], r['backbone'], ', '.join(map(str,r['seeds'])), r['steps'], r['parameters'],
                     pct(r['summary']['mean']['iou']), ci(r['summary']['ci']['iou']), pct(r['summary']['seed_std']['iou']),
                     pct(r['paired_vs_small']['mean']['iou']), ci(r['paired_vs_small']['paired_ci']['iou'])] for r in e6['comparisons']])
        else:
            require(hold.get('training_executed') is False and hold.get('gpu_measurement_performed') is False,
                    'Execution record has changed; review status before rendering the no-results report')
            doc.paragraph('EXECUTION PAUSED — DATA SCOPE CONFIRMED. Xinyi has confirmed full V2 prompts plus simulator v2.1; no V3 has been approved. The data-scope gate is cleared for both text and click. All 18 PointNet++ training runs are registered: 3 arms × 3 seeds × 2 protocols, each 4,000 steps. Registration is not permission to run.', 'notice')
            doc.table(['Execution item', 'Current recorded state'], [
                ['Data scope', 'Full V2 + simulator v2.1 confirmed; no approved V3; text and click both admitted'],
                ['Registered full runs', '9 text + 9 click = 18 fresh 4,000-step PointNet++ runs'],
                ['GPU timing', 'Separate 100-step benchmark registered; no actual-GPU measurement performed'],
                ['Borrowed-resource access', 'Owner borrowing permission and a dedicated usage window not yet approved'],
                ['Spending and time budget', 'Not yet approved; all new chargeable training remains paused'],
                ['E6 results', 'None. No new E6 training scores or completed-run claims are reported']])
            doc.paragraph('The 18 replayed checkpoints in Section 8 are B’s small-network references, not new E6 training. A local engineering execution check is not an actual-GPU timing measurement and does not establish completion time for the registered study. The proposed borrowing/time/spend allowance is an unapproved proposal, not authorization or a promise that all 18 runs fit.')
        doc.paragraph('After explicit resource and budget approval, first inspect the borrowed host read-only and establish the owner’s dedicated window. Then run the separate registered GPU timing job and admit only complete full runs that fit the measured remaining allowance. Preserve the frozen updates, examples, PCA artifact, feature scaling, threshold grid and validation targets. Do not shorten training or silently change methods to fit time. Record device/precision differences, actual cost/time and unfinished run IDs. Final-test evaluation requires its separate authorization and protocol freeze; development intervals and reference replay do not substitute for it.')
        doc.links([('Recorded borrowed-GPU execution proposal — pending approval', 'evidence/e6_gpu_execution_proposal.md'),
                   ('Registered 18-run study plus separate timing job', 'evidence/e6_execution_plan.json'),
                   ('Current user pause and outstanding approvals', 'evidence/e6_execution_hold.json')])
        schema = {'status': 'waiting', 'test_evaluated': False,
                  'note': 'Data scope confirmed for full V2 + simulator v2.1, both protocols. Eighteen full runs registered; borrowing and budget approval pending; no E6 results. Supply actual audited values only when available.',
                  'execution_status': execution_state, 'comparisons': [],
                  'comparison_fields': {'protocol': 'text|click', 'arm': 'dino|no_dino|sim', 'backbone': 'pointnet2',
                                        'seeds': 'actual completed seed IDs', 'steps': 'actual updates per seed',
                                        'parameters': 'actual parameter count', 'summary': 'stats.summarize_runs output',
                                        'paired_vs_small': 'stats.paired_comparison output'}}
        write(output / 'e6_summary_contract.json', schema)

    doc.heading('10. Portable evidence bundle', anchor='evidence')
    doc.paragraph('The HTML embeds every figure and requires no network access. Standalone PNG/SVG plots and relative Markdown links are included. The evidence files preserve provenance; absolute historical paths inside JSON are records, not external webpage dependencies.')
    doc.links([('Main E4/E5 statistics, all threshold policies and seeds', 'evidence/main_summary.json'),
               ('Independent replay audit (JSON)', 'evidence/replay_audit.json'),
               ('Independent replay audit (Markdown)', 'evidence/replay_audit.md'),
               ('Fixed diagnostic cases, outcome strata and input hashes', 'evidence/case_manifest.json'),
               ('Report source hashes and generation manifest', 'report_manifest.json'),
               ('Complete E6 analysis', 'evidence/e6_analysis.json') if analysis else ('Optional E6 summary input contract', 'e6_summary_contract.json'),
               ('Markdown report', 'REPORT.md')])
    css = """*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:#edf1f3;color:#20313b;font:15px/1.7 system-ui,-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif}header{background:#152e3a;color:#fff;padding:26px max(5vw,20px)}header strong{font-size:15px;letter-spacing:.09em;text-transform:uppercase}header span{color:#a9c3ca;margin-left:20px}nav{display:flex;gap:16px;flex-wrap:wrap;font-size:12px;margin-top:14px}nav a{color:#d1e7e7;text-decoration:none}main{max-width:1220px;margin:28px auto;background:white;padding:42px 48px;box-shadow:0 10px 40px #243c4510;border-top:5px solid #137e76}h1{font-size:clamp(27px,4vw,41px);line-height:1.15;max-width:920px;margin:0 0 12px;letter-spacing:-.03em}h2{font-size:25px;line-height:1.3;margin:48px 0 16px;padding-top:12px;border-top:1px solid #dce6e8;scroll-margin-top:20px}h3{font-size:18px;margin:24px 0 10px}p{max-width:1050px;margin:14px 0}.eyebrow{color:#617681;font-size:13px}.notice,.warning{padding:17px 20px;border-left:4px solid #137e76;background:#edf7f5;max-width:none}.warning{border-color:#b7793e;background:#faf4ea}.table-wrap{overflow-x:auto;margin:18px 0 24px;border:1px solid #e1e8ea;border-radius:5px}table{border-collapse:collapse;width:100%;font-size:12.5px;line-height:1.55}td,th{padding:10px 12px;text-align:left;border-bottom:1px solid #e4ebed;font-variant-numeric:tabular-nums}th{background:#f0f5f6;color:#26434e;font-weight:650;white-space:nowrap}tr:nth-child(even){background:#fafcfc}td:first-child{font-weight:550}figure{margin:24px 0 30px}img{width:100%;height:auto}figcaption{color:#637782;font-size:12px;line-height:1.55;margin-top:5px}details{border:1px solid #dbe6e8;border-radius:6px;margin:16px 0;padding:14px 18px}summary{cursor:pointer;font-weight:650;color:#24505d}a{color:#137e76;overflow-wrap:anywhere}footer{max-width:1220px;margin:20px auto 45px;color:#627580;font-size:12px;padding:0 25px}@media(max-width:700px){main{margin:0;padding:26px 18px}header span{display:block;margin:6px 0}h2{font-size:22px}td,th{padding:8px}table{font-size:11.5px}}@media print{body{background:white}header,nav{display:none}main{margin:0;padding:0;box-shadow:none}details{break-inside:avoid}details>*{display:block!important}figure{break-inside:avoid}h2{break-after:avoid}.table-wrap{overflow:visible}}"""
    nav = [('Readout','readout'),('Contract','contract'),('Thresholds','thresholds'),('E4','e4'),('E5','e5'),('Cases','cases'),('Point-SAM','pointsam'),('Replay','replay'),('E6','e6'),('Evidence','evidence')]
    content = '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Selection repair · audited C development report</title><style>' + css + '</style></head><body><header><strong>Selection repair</strong><span>C / Yunxiang · Audited development report</span><nav>' + ''.join(f'<a href="#{anchor}">{label}</a>' for label,anchor in nav) + '</nav></header><main>' + '\n'.join(doc.html) + '</main><footer>Offline report · all figures embedded · development evidence, not final-test claims</footer></body></html>'
    (output / 'REPORT.html').write_text(content)
    (output / 'REPORT.md').write_text('\n'.join(doc.md) + '\n')
    manifest = {'created_utc': datetime.now(timezone.utc).isoformat(), 'language': 'en',
                'test_arrays_read': False, 'network_required': False, 'case_selection_outcome_conditioned': True,
                'e6_status': e6['status'] if e6 else execution_state,
                'e6_data_scope': 'full V2 + simulator v2.1 confirmed; no approved V3',
                'e6_registered_full_runs': len(full_runs),
                'sources': {str(main_summary): file_sha256(main_summary), str(replay_audit): file_sha256(replay_audit),
                            **{str(path): file_sha256(path) for path, _ in evidence_sources},
                            str(Path(__file__).resolve()): file_sha256(Path(__file__))},
                'output_files': {str(p.relative_to(output)): file_sha256(p) for p in sorted(output.rglob('*'))
                                 if p.is_file() and p.name not in ('report_manifest.json', 'validation.json')
                                 and '.matplotlib' not in p.parts}}
    if e6_summary:
        manifest['sources'][str(Path(e6_summary).resolve())] = file_sha256(e6_summary)
    write(output / 'report_manifest.json', manifest)
    write(output / 'validation.json', validate_offline(content, output))
    return {'html': str(output / 'REPORT.html'), 'markdown': str(output / 'REPORT.md'), 'cases': len(cases), 'e6_status': manifest['e6_status']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('main-summary', 'replay-audit', 'objects', 'output'):
        parser.add_argument('--' + name, required=True, type=Path)
    parser.add_argument('--e6-summary', type=Path, help='Legacy E6 summary contract; mutually exclusive with --e6-analysis')
    parser.add_argument('--e6-analysis', type=Path, help='Complete 18-run analysis from analyze_c_e6_comparison.py')
    parser.add_argument('--execution-record', type=Path, help='Own-account execution record; only with --e6-analysis')
    parser.add_argument('--execution-plan', type=Path)
    parser.add_argument('--execution-hold', type=Path)
    parser.add_argument('--execution-proposal', type=Path)
    parser.add_argument('--overwrite', action='store_true')
    print(json.dumps(render(**vars(parser.parse_args())), indent=2))


if __name__ == '__main__':
    main()
