#!/usr/bin/env python3
"""Plot all three fixed-budget E7 data sizes after the complete nine-run audit."""
import argparse
import hashlib
import json
import os
from pathlib import Path


def render(summary, output):
    summary, output = Path(summary), Path(output)
    data = json.loads(summary.read_text())
    if not (data.get('schema') == 'c_e7_independent_audit_v1'
            and data.get('study_complete') is True
            and data.get('completed_full_runs') == 9
            and data.get('all_nine_checkpoints_replayed') is True
            and data.get('test_arrays_read') is False):
        raise ValueError('Require a complete nine-checkpoint E7 development audit')
    groups = data['groups']
    if (set(groups) != {'p025', 'p050', 'p100'}
            or any(g['n_seeds'] != 3 or g['n_objects'] != 55 for g in groups.values())):
        raise ValueError('Require all three fixed sizes, each with three seeds and 55 objects')
    output.mkdir(parents=True, exist_ok=False)
    os.environ.setdefault('MPLCONFIGDIR', str(output / '.mpl-cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42, 'savefig.facecolor': 'white'})
    subsets, sizes = ['p025', 'p050', 'p100'], [74, 145, 290]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), sharey=True)
    for ax, metrics in zip(axes, [('iou',), ('precision', 'recall')]):
        for metric, label, color in [('iou', 'IoU', '#16816a'),
                                      ('precision', 'Precision', '#2978b5'),
                                      ('recall', 'Recall', '#db8627')]:
            if metric not in metrics:
                continue
            values = [groups[s]['mean'][metric] * 100 for s in subsets]
            bounds = [groups[s]['ci'][metric] for s in subsets]
            ax.errorbar(sizes, values,
                        yerr=[[v - 100 * b[0] for v, b in zip(values, bounds)],
                              [100 * b[1] - v for v, b in zip(values, bounds)]],
                        marker='o', color=color, capsize=5, linewidth=2,
                        label=label + ' / mean + object CI', zorder=3)
            if metric == 'iou':
                for seed, marker in [('0', 's'), ('1', '^'), ('2', 'D')]:
                    ax.scatter(sizes, [100 * groups[s]['seed_scores'][seed]['iou'] for s in subsets],
                               color='#6b7280', marker=marker, s=22, alpha=.65,
                               label=f'Seed {seed}', zorder=4)
        ax.set_xticks(sizes, ['74\n25.5%', '145\n50%', '290\n100%'])
        ax.set_xlim(50, 315)
        ax.set_ylim(0, 100)
        ax.set_xlabel('Training objects / fraction of full training population')
        ax.grid(axis='y', color='#e6e8ec', linewidth=.8)
        ax.legend(frameon=False, loc='lower right', fontsize=8)
    axes[0].set_ylabel('Seen-validation category-macro score (%)')
    axes[0].set_title('Primary segmentation score', loc='left')
    axes[1].set_title('Precision and recall', loc='left')
    fig.suptitle('Supplementary E7 controls: three data sizes at 4,000 updates',
                 x=.07, ha='left', fontsize=15, fontweight='bold')
    fig.text(.07, .905, 'PointNet++ + DINO / real raw prompts / 4,000 updates per run / '
             'all nine models on the same new EC2 instance', fontsize=9, color='#4b5563')
    fig.text(.07, .025, 'Intervals: 5,000 category-stratified object bootstrap draws after averaging seeds within object; '
             '55 seen-validation objects.\nSubset-specific PCA/scaling; fixed update budget, not equal epochs. '
             'The later B 8,000-update batch is the current main/E7 candidate. Development evidence only.',
             fontsize=8, color='#4b5563', linespacing=1.5)
    fig.subplots_adjust(left=.07, right=.98, top=.82, bottom=.24, wspace=.15)
    for suffix in ('png', 'pdf'):
        fig.savefig(output / ('click_learning_curve.' + suffix), dpi=180)
    plt.close(fig)
    (output / 'plot_manifest.json').write_text(json.dumps({
        'summary_sha256': hashlib.sha256(summary.read_bytes()).hexdigest(),
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'matplotlib': matplotlib.__version__, 'training_objects': sizes,
        'all_three_data_sizes_reported': True}, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    render(**vars(parser.parse_args()))
