#!/usr/bin/env python3
"""Plot completed frozen downstream JSON, without reading GT/probabilities.

All plotted means and intervals are copied from the completed summaries.
No statistics, thresholds, bootstrap draws or significance labels are added.
Test JSON is opt-in and is used only after root confirms that batch complete.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
os.environ['MPLCONFIGDIR'] = str(TOOLS / '.matplotlib_cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
import numpy as np

TAG = 'freeze-2026-11-28'
COMMIT = '07b031e83a675adf337401a0747d82f27971b0bd'
PROTOCOLS = ('text', 'click')
GROUPS = ('seen', 'unseen')
METHODS = ('raw', 'smooth16', 'pointsam_mask', 'main')
LABELS = {'raw': 'Raw prompt', 'smooth16': 'Smooth16', 'pointsam_mask': 'Point-SAM', 'main': 'Main'}
COLORS = {'raw': '#8C969E', 'smooth16': '#0072B2', 'pointsam_mask': '#009E73', 'main': '#D55E00'}
MARKERS = {'raw': 'o', 'smooth16': 's', 'pointsam_mask': '^', 'main': 'D'}
TAUS = (.002, .005, .01, .02, .05)
CELLS = (('stretch', 'soft'), ('stretch', 'hard'), ('bend', 'soft'), ('bend', 'hard'))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_json(path):
    path = Path(path)
    require(path.suffix == '.json', 'Only completed JSON summaries may be read')
    return json.loads(path.read_text())


def load_completed(path, allow_complete_test=False):
    path = Path(path).resolve()
    require(allow_complete_test or 'test' not in path.parts, 'Test path requires explicit --allow-complete-test')
    source = read_json(path)
    require(source.get('complete') is True and source.get('mode') in ('synthetic', 'val', 'test'), 'Incomplete/unknown downstream batch')
    mode = source['mode']
    require(mode != 'test' or allow_complete_test, 'Do not open test summaries before root confirms completion')
    require(source['execution_tag'] == TAG and source['execution_commit'] == COMMIT and source['task_count'] == 12,
            'Summary differs from approved frozen execution')
    require(source['test_evaluated'] is (mode == 'test'), 'Batch scope marker differs')
    aggregate_path = path.parent / 'aggregate/summary.json'
    sensitivity_path = path.parent / 'sensitivity/summary.json'
    require(sha(aggregate_path) == source['aggregate_sha256'] and sha(sensitivity_path) == source['sensitivity_sha256'],
            'Completed summary artifact changed')
    aggregate, sensitivity = read_json(aggregate_path), read_json(sensitivity_path)
    require(aggregate['complete'] is True and sensitivity['complete'] is True, 'Statistics are incomplete')
    require(aggregate['final_test_evaluated'] is (mode == 'test') and sensitivity['final_test_evaluated'] is (mode == 'test'),
            'Statistics split markers differ')
    require(sensitivity['background_taus'] == list(TAUS) and sensitivity['best_tau_selected'] is False,
            'Registered five-tolerance analysis required')
    require(source['bootstrap_resamples'] == (20 if mode == 'synthetic' else 5000), 'Unexpected frozen interval settings')
    return source, aggregate, sensitivity, {
        str(path): sha(path), str(aggregate_path): sha(aggregate_path), str(sensitivity_path): sha(sensitivity_path)}


def style():
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.titlesize': 11,
        'axes.labelsize': 10, 'axes.spines.top': False, 'axes.spines.right': False,
        'axes.edgecolor': '#555555', 'axes.linewidth': .7, 'xtick.labelsize': 9,
        'ytick.labelsize': 9, 'figure.facecolor': 'white', 'axes.facecolor': 'white',
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.facecolor': 'white',
    })


def panel_title(protocol, group, n_objects=None, synthetic=False):
    prefix = 'Text' if protocol == 'text' else 'Click'
    group_text = ('Artificial ' if synthetic else '') + ('seen' if group == 'seen' else 'unseen') + ' categories'
    return prefix + ' | ' + group_text + (f' (n={n_objects})' if n_objects is not None else '')


def unavailable(ax, title):
    ax.set_title(title, loc='left', pad=11)
    ax.set_xticks([]); ax.set_yticks([])
    for spine in ax.spines.values(): spine.set_color('#D1D5D8')
    ax.text(.5, .57, 'N/A', transform=ax.transAxes, ha='center', va='center', fontsize=22, color='#879098')
    ax.text(.5, .39, 'Not included in this split', transform=ax.transAxes,
            ha='center', va='center', fontsize=10, color='#68727A')


def save(fig, output, name):
    fig.savefig(output / (name + '.png'), dpi=300)
    fig.savefig(output / (name + '.pdf'))
    plt.close(fig)


def plot_e4(source, aggregate, output):
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.5))
    fig.subplots_adjust(left=.08, right=.985, bottom=.14, top=.86, wspace=.22, hspace=.37)
    title = {'val': 'Selection repair: validation IoU', 'test': 'Selection repair: final test IoU',
             'synthetic': 'Selection repair: synthetic interface check'}[source['mode']]
    fig.suptitle(title, y=.975, fontsize=15, fontweight='semibold')
    fig.text(.5, .925, 'Equal category weights; four registered methods at their fixed output thresholds', ha='center', fontsize=10, color='#555B60')
    rows = []
    for r, protocol in enumerate(PROTOCOLS):
        for c, group in enumerate(GROUPS):
            ax = axes[r, c]; table = aggregate['tables'][protocol][group]
            if table is None:
                unavailable(ax, panel_title(protocol, group, synthetic=source['mode'] == 'synthetic')); continue
            stats = table['segmentation']; require(set(stats) == set(METHODS), 'Unexpected E4 method set')
            counts = {stats[m]['n_objects'] for m in METHODS}; require(len(counts) == 1, 'Methods use different object populations')
            ax.set_title(panel_title(protocol, group, counts.pop(), source['mode'] == 'synthetic'), loc='left', pad=11)
            ax.set_ylim(0, 100); ax.set_axisbelow(True); ax.grid(axis='y', color='#E5E8EA', linewidth=.7)
            ax.set_ylabel('Category-macro IoU (%)'); ax.set_xticks(range(4), ['Raw\nprompt', 'Smooth16', 'Point-SAM', 'Main'])
            for x, method in enumerate(METHODS):
                s = stats[method]; mean = float(s['mean']['iou']); low, high = map(float, s['ci']['iou'])
                require(np.isfinite([mean, low, high]).all() and low <= high, 'Invalid recorded E4 mean/CI')
                ax.bar(x, mean * 100, color=COLORS[method], width=.62, zorder=2)
                # Draw the saved interval directly, without assuming it contains the mean.
                ax.vlines(x, low * 100, high * 100, color='#222222', linewidth=1.15, zorder=4)
                ax.hlines([low * 100, high * 100], x - .09, x + .09, color='#222222', linewidth=1.15, zorder=4)
                ax.text(x, min(98.3, max(mean, high) * 100 + 1.7), f'{mean * 100:.1f}', ha='center', va='bottom', fontsize=9)
                rows.append({'protocol': protocol, 'group': group, 'method': method, 'mean': mean,
                             'ci_low': low, 'ci_high': high, 'n_objects': s['n_objects'], 'n_targets': s['n_targets'], 'n_seeds': s['n_seeds']})
    caption = '95% within-category object bootstrap intervals; registered seeds are averaged within each object.\nMain: three fixed seeds. Baselines: one deterministic run per protocol.'
    if source['mode'] == 'synthetic': caption += '\nArtificial groups and 20 resamples are for interface checks only.'
    fig.text(.08, .045 if source['mode'] != 'synthetic' else .025, caption, fontsize=8.7, color='#4D555B', linespacing=1.5)
    save(fig, output, 'e4_iou_' + source['mode'])
    return rows


def plot_e5(source, aggregate, sensitivity, output, operator, weight_mode):
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.9))
    fig.subplots_adjust(left=.08, right=.985, bottom=.16, top=.84, wspace=.22, hspace=.40)
    title = 'Editing success: ' + operator + ', ' + weight_mode + ' weights'
    if source['mode'] != 'test': title += ' (' + ('validation' if source['mode'] == 'val' else 'synthetic smoke') + ')'
    fig.suptitle(title, y=.978, fontsize=15, fontweight='semibold')
    handles = [Line2D([], [], color=COLORS[m], marker=MARKERS[m], markerfacecolor='white', markersize=4.5,
                      linewidth=1.7, label=LABELS[m]) for m in METHODS]
    handles.append(Line2D([], [], color='#555555', linestyle='--', linewidth=1.1, label='Original tolerance (0.002)'))
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, .935), ncol=5, frameon=False, fontsize=9)
    curves = [r for r in sensitivity['sensitivity'] if r['operator'] == operator and r['weight_mode'] == weight_mode
              and r['population'] == 'all_targets']
    for r, protocol in enumerate(PROTOCOLS):
        for c, group in enumerate(GROUPS):
            ax = axes[r, c]; available = aggregate['tables'][protocol][group]
            if available is None:
                require(not any(x['protocol'] == protocol and x['group'] == group for x in curves), 'N/A group has curve values')
                unavailable(ax, panel_title(protocol, group, synthetic=source['mode'] == 'synthetic')); continue
            n_objects = available['segmentation']['main']['n_objects']
            ax.set_title(panel_title(protocol, group, n_objects, source['mode'] == 'synthetic'), loc='left', pad=11)
            ax.set_xscale('log'); ax.set_xlim(.00165, .061); ax.set_ylim(0, 100)
            ax.set_xticks(TAUS, ['0.002', '0.005', '0.01', '0.02', '0.05'])
            ax.xaxis.set_minor_locator(NullLocator()); ax.set_axisbelow(True)
            ax.grid(axis='y', color='#E5E8EA', linewidth=.7)
            ax.set_xlabel('Background tolerance / object height'); ax.set_ylabel('All-target success rate (%)')
            ax.axvline(.002, color='#555555', linestyle='--', linewidth=1.1, zorder=1)
            for method in METHODS:
                rows = sorted([x for x in curves if (x['protocol'], x['group'], x['method']) == (protocol, group, method)], key=lambda x: x['tau'])
                require(len(rows) == 5 and [x['tau'] for x in rows] == list(TAUS), 'Missing/duplicate registered E5 tolerance')
                mean = np.array([x['mean'] for x in rows], float) * 100
                low = np.array([x['ci_low'] for x in rows], float) * 100
                high = np.array([x['ci_high'] for x in rows], float) * 100
                require(np.isfinite([mean, low, high]).all() and np.all(low <= high), 'Invalid saved E5 interval')
                ax.plot(TAUS, mean, color=COLORS[method], marker=MARKERS[method], markerfacecolor='white',
                        markersize=4.7, linewidth=1.8, zorder=3)
                ax.vlines(TAUS, low, high, color=COLORS[method], linewidth=.9, alpha=.78, zorder=2)
                ax.plot(TAUS, low, linestyle='none', marker='_', markersize=5, color=COLORS[method], alpha=.85)
                ax.plot(TAUS, high, linestyle='none', marker='_', markersize=5, color=COLORS[method], alpha=.85)
    caption = ('Equal category weights. All five registered tolerances are shown; the original criterion remains 0.002.\n'
               'Intervals are pointwise 95% object bootstrap intervals. All targets are included; invalid and empty selections count as failures.')
    if source['mode'] == 'synthetic': caption += '\nArtificial groups and 20 resamples are for interface checks only.'
    fig.text(.08, .047 if source['mode'] != 'synthetic' else .025, caption, fontsize=8.5, color='#4D555B', linespacing=1.5)
    save(fig, output, f'e5_{operator}_{weight_mode}_{source["mode"]}')
    return curves


def csv_rows(path, rows):
    require(rows, 'No mechanical extraction rows')
    columns = list(rows[0])
    require(all(set(r) == set(columns) for r in rows), 'CSV rows have inconsistent fields')
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns); writer.writeheader(); writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--downstream-summary', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--allow-complete-test', action='store_true')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    output = args.output.resolve(); require(output.is_relative_to(TOOLS), 'Write only under the assigned reporting_tools directory')
    require(not output.exists() or args.overwrite, 'Refusing to overwrite existing figures')
    source, aggregate, sensitivity, inputs = load_completed(args.downstream_summary, args.allow_complete_test)
    output.mkdir(parents=True, exist_ok=True); style()
    e4 = plot_e4(source, aggregate, output); e5 = []
    for operator, weight_mode in CELLS: e5.extend(plot_e5(source, aggregate, sensitivity, output, operator, weight_mode))
    csv_rows(output / 'e4_plot_values.csv', e4)
    csv_rows(output / 'e5_all_target_curve_values.csv', e5)
    csv_rows(output / 'continuous_metrics.csv', sensitivity['continuous'])
    report = {'schema': 'frozen_downstream_plot_artifacts_v1', 'mode': source['mode'], 'input_complete': True,
              'execution_tag': TAG, 'execution_commit': COMMIT, 'read_only_completed_JSON_inputs': inputs,
              'GT_or_probability_arrays_read': False, 'new_statistics_or_bootstrap': False,
              'threshold_selected': False, 'paired_superiority_annotations': False,
              'e5_population': 'all_targets', 'original_tolerance': .002, 'all_tolerances': list(TAUS),
              'e4_panels': 'text/click rows, seen/unseen columns; absent groups shown N/A',
              'e5_figures': ['stretch/soft', 'stretch/hard', 'bend/soft', 'bend/hard'],
              'intervals': 'saved pointwise object-bootstrap intervals; no simultaneous-band claim',
              'continuous_csv': 'exact mechanical copy of completed sensitivity continuous rows',
              'matplotlib': matplotlib.__version__, 'plot_script_sha256': sha(Path(__file__)),
              'artifacts': {p.name: sha(p) for p in sorted(output.iterdir()) if p.is_file() and p.name != 'ARTIFACTS.json'}}
    (output / 'ARTIFACTS.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'complete': True, 'mode': source['mode'], 'pngs': 5, 'pdfs': 5, 'output': str(output)}))


if __name__ == '__main__':
    main()
