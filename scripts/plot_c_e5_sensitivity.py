#!/usr/bin/env python3
"""Plot all E5 methods at every fixed post-hoc background tolerance."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path


METHODS = {
    'raw': ('Raw selection', '#6b7280', 'o'),
    'smooth16': ('Neighborhood smoothing', '#2978b5', 's'),
    'pointsam_mask': ('Point-SAM', '#9264b8', '^'),
    'repair_main': ('Small + DINO', '#db8627', 'D'),
    'repair_pointnet2': ('PointNet++ + DINO', '#16816a', 'P'),
}
TAUS = [.002, .005, .01, .02, .05]


def render(summary, output):
    summary, output = Path(summary), Path(output)
    output.mkdir(parents=True, exist_ok=False)
    os.environ.setdefault('MPLCONFIGDIR', str(output / '.mpl-cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullLocator, NullFormatter
    data = json.loads(summary.read_text())['sensitivity']
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42, 'savefig.facecolor': 'white'})
    fig, axes = plt.subplots(2, 4, figsize=(17.5, 8), sharex=True, sharey=True)
    panels = [('text', 'stretch'), ('text', 'bend'), ('click', 'stretch'), ('click', 'bend')]
    upper = min(100, max(20, 10 * math.ceil(max(r['ci_high'] for r in data) * 10)))
    for row, mode in enumerate(('hard', 'soft')):
        for col, (protocol, operator) in enumerate(panels):
            ax = axes[row, col]
            for method, (label, color, marker) in METHODS.items():
                points = sorted((r for r in data if r['protocol'] == protocol and
                                 r['operator'] == operator and r['weight_mode'] == mode and
                                 r['method'] == method), key=lambda r: r['tau'])
                assert [r['tau'] for r in points] == TAUS
                x = [r['tau'] * 100 for r in points]
                y = [r['mean'] * 100 for r in points]
                assert all(b >= a - 1e-12 for a, b in zip(y, y[1:]))
                ax.plot(x, y, color=color, marker=marker, markersize=4.5,
                        linewidth=1.8, label=label, zorder=3)
                ax.fill_between(x, [r['ci_low'] * 100 for r in points],
                                [r['ci_high'] * 100 for r in points], color=color,
                                alpha=.09, linewidth=0)
            ax.axvline(.2, color='#30343b', linestyle=':', linewidth=1.1, zorder=1)
            ax.set_xscale('log')
            ax.set_xticks([.2, .5, 1, 2, 5], ['0.2', '0.5', '1', '2', '5'])
            ax.xaxis.set_minor_locator(NullLocator())
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.set_xlim(.17, 5.7)
            ax.set_ylim(0, upper)
            ax.grid(axis='y', color='#e6e8ec', linewidth=.7)
            ax.set_title(f'{protocol.title()} / {operator} / {mode}', loc='left', fontsize=11)
            if col == 0:
                ax.set_ylabel('Successful edits (%)')
            if row == 1:
                ax.set_xlabel('Background tolerance (% height)')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(.5, .067),
               ncol=5, frameon=False, fontsize=10)
    fig.suptitle('E5 background-tolerance sensitivity — exploratory validation analysis',
                 x=.052, ha='left', fontsize=17, fontweight='bold')
    fig.text(.052, .922, 'All five specified tolerances retained; dotted line: original 0.2% criterion. '
             'Completion and target-error criteria remain fixed.', fontsize=10, color='#4b5563')
    fig.text(.052, .027, 'Shading: pointwise 95% category-stratified object bootstrap intervals, '
             '5,000 draws; training seeds averaged within object first.\n'
             '55 seen-validation objects. Added after inspecting results; no tolerance selected. '
             'Original prediction thresholds and strict success scores are unchanged.',
             fontsize=9, color='#4b5563', linespacing=1.5)
    fig.subplots_adjust(left=.052, right=.99, top=.87, bottom=.2, hspace=.3, wspace=.14)
    for suffix in ('png', 'pdf'):
        fig.savefig(output / ('background_tolerance_sensitivity.' + suffix), dpi=180)
    plt.close(fig)
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in output.iterdir() if p.is_file()}
    (output / 'plot_manifest.json').write_text(json.dumps({
        'summary_sha256': hashlib.sha256(summary.read_bytes()).hexdigest(),
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'matplotlib': matplotlib.__version__, 'taus': TAUS,
        'intervals': 'Pointwise, not simultaneous bands; unadjusted for multiple comparisons',
        'files_sha256': files}, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    render(**vars(parser.parse_args()))
