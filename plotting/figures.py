import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, LogLocator, NullFormatter, FuncFormatter

# =================
# Style Helpers
# =================
NAMES   = {'cnn': 'Tiny-CNN', 'features': 'ResNet18 + Log. Regression', 'finetune': 'ResNet18 Fine-Tuning',
           'retrieval': 'ResNet18 + Prototypes', 'meta_icl': 'ResNet18 + Meta-ICL'}
COLORS  = {'cnn': '#626B78', 'features': '#0072B2', 'finetune': '#D55E00',
           'retrieval': '#009E73', 'meta_icl': '#8B4BA5'}
MARKERS   = ('o', 's', '^', 'D', 'P')
INK, GRID = '#202A36', '#DCE2E9'
PHASE_COLORS = ('#365C86', '#E3AD58')
FAMILY_NAMES = {'recognition': 'Recognition', 'numerical': 'Numerical reasoning', 'spatial': 'Spatial relationships',
                'geometry': 'Geometry', 'texture': 'Textures', 'logic': 'Logical composition', 'sequence': 'Sequential patterns',
                'transformation': 'Transformations', 'anomaly': 'Anomaly detection', 'topology': 'Topology'}

def name(learner):         return NAMES.get(learner, learner.replace('_', ' ').title())
def color(learner, index): return COLORS.get(learner, plt.get_cmap('tab10')(index % 10))

def short_name(learner):
    return {'features': 'ResNet18\n+ Log. Regression', 'finetune': 'ResNet18\nFine-Tuning',
            'retrieval': 'ResNet18\n+ Prototypes', 'meta_icl': 'ResNet18\n+ Meta-ICL'}.get(learner, name(learner))

def set_style():
    """One shared style for every figure; no external fonts or TeX required."""
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 11, 'text.color': INK,
        'axes.labelsize': 11, 'axes.labelweight': 'bold', 'axes.labelcolor': INK,
        'axes.titlesize': 12, 'axes.titleweight': 'bold', 'axes.edgecolor': INK,
        'axes.linewidth': 1.15, 'axes.titlepad': 11, 'axes.axisbelow': True,
        'xtick.labelsize': 10, 'ytick.labelsize': 10, 'xtick.color': INK,
        'ytick.color': INK, 'xtick.direction': 'out', 'ytick.direction': 'out',
        'xtick.major.size': 4, 'ytick.major.size': 4,'xtick.major.width': 1, 
        'ytick.major.width': 1, 'legend.fontsize': 10, 'legend.frameon': False,
        'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white',
        'grid.color': GRID, 'grid.linewidth': .7, 'grid.linestyle': '-',
    })

def style_axis(ax, grid='y'):
    """Use a complete, lightweight frame and restrained major gridlines."""
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(INK)
        spine.set_linewidth(1.1)
    
    if grid:  ax.grid(True, axis=grid, which='major')
    ax.tick_params(top=False, right=False, pad=5)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontweight('medium')

def log_ticks(axis):
    """Label 1, 2 and 5 within each decade, using readable decimal ticks."""
    axis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5), numticks=12))
    axis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:g}'))
    axis.set_minor_locator(LogLocator(base=10, subs=(3, 4, 6, 7, 8, 9)))
    axis.set_minor_formatter(NullFormatter())

def panel_title(ax, letter, title): ax.set_title(f'({letter})  {title}', loc='left')

def learner_handles(learners, chance=False):
    handles = [Line2D([0], [0], color=color(l, i), marker=MARKERS[i % len(MARKERS)], 
                      linewidth=2.2, markersize=6.5, markeredgecolor='white',
                      markeredgewidth=.7, label=name(l)) for i, l in enumerate(learners)]
    if chance:
        handles.append(Line2D([0], [0], color=INK, linestyle='--', linewidth=1.3, label='Uniform chance'))
    return handles

def shared_legend(ax, learners, chance=False):
    """Dedicated legend row avoids obscuring confidence bands and data."""
    ax.set_axis_off()
    handles = learner_handles(learners, chance)
    ax.legend(handles=handles, loc='center', ncol=min(3, len(handles)), columnspacing=2.0, handlelength=2.3, handletextpad=.7, labelspacing=.65)

def heading(fig, grid, title, subtitle):
    fig.suptitle(title, fontsize=18, fontweight='bold', color=INK)
    ax = fig.add_subplot(grid[0, :])
    ax.set_axis_off()
    ax.text(.5, .5, subtitle, ha='center', va='center', fontsize=10, color='#566473')

# =================
# I/O
# =================
def read_csv(path):
    with path.open(newline='') as file:
        return list(csv.DictReader(file))

def scored_budgets(curves, config):
    """Skip empty budgets while keeping all learners paired at each plotted point."""
    counts = config.get('tasks_per_budget', {})
    budgets = []
    for n in config['budgets']:
        rows = [r for r in curves if int(r['budget']) == n]
        if not rows and int(counts.get(str(n), -1)) == 0:
            continue
        if sorted(r['learner'] for r in rows) != sorted(config['learners']):
            raise ValueError(f'Budget {n} requires one curve row per learner.')
        expected = int(counts.get(str(n), rows[0]['n_tasks']))
        if expected < 1 or any(int(r['n_tasks']) != expected for r in rows):
            raise ValueError(f'Inconsistent task counts at budget {n}.')
        if not np.allclose([float(r['chance']) for r in rows], float(rows[0]['chance'])):
            raise ValueError(f'Inconsistent chance levels at budget {n}.')
        budgets.append(n)
    if not budgets:
        raise ValueError('No scored budgets to plot.')
    return budgets

def save(fig, out, stem):
    fig.savefig(out / f'{stem}.png', dpi=600, bbox_inches='tight', pad_inches=.18)
    plt.close(fig)

# =================
# Plotting
# =================
def separate_first_ticks(ax):
    """Keep the first two labels distinct on wide budget ranges without moving either tick."""
    labels = ax.get_xticklabels()
    if len(labels) >= 2:
        first, second = [label.get_window_extent() for label in labels[:2]]
        if second.x0 - first.x1 < first.width / 2:
            labels[0].set_ha('right')

def plot_band(ax, budgets, selected, metric, learner, index, scale=1):
    mean, low, high = [scale*np.array([float(r[k]) for r in selected]) for k in (metric, f'{metric}_ci_low', f'{metric}_ci_high')]
    c = color(learner, index)
    ax.fill_between(budgets, low, high, color=c, alpha=.13, linewidth=0, zorder=2)
    ax.plot(budgets, mean, marker=MARKERS[index % len(MARKERS)], color=c, linewidth=2.2,
            markersize=6.5, markeredgecolor='white', markeredgewidth=.7, zorder=3)

def learning_curves(rows, config, out, *, show_ci=False, log_x=True):
    """Plot eligible-task means with optional confidence intervals."""
    budgets, learners = config['budgets'], config['learners']
    lookup = {(r['learner'], int(r['budget'])): r for r in rows}
    counts = [int(lookup[learners[0], n]['n_tasks']) for n in budgets]
    chance = np.array([100 * float(lookup[learners[0], n]['chance']) for n in budgets])
    legend_rows = int(np.ceil((len(learners) + 1) / 3))

    # Log spacing improves readability at smaller budgets.
    log_x = log_x and len(budgets) > 1
    varying = len(set(counts)) > 1
    tick_labels = [f'{n}\n({count})' if log_x and varying else str(n)
                   for n, count in zip(budgets, counts)]

    fig = plt.figure(figsize=(12, 5.2 + .33 * legend_rows), layout='constrained')
    grid = fig.add_gridspec(3, 2, height_ratios=[.10, 1, .10 * legend_rows])

    panels = [('accuracy', 'Test accuracy (%)', 'Generalization accuracy'),
              ('normalized_accuracy', 'Chance-normalized accuracy (%)',
               'Performance relative to chance')]

    for j, (metric, ylabel, title) in enumerate(panels):
        ax = fig.add_subplot(grid[1, j])

        for i, learner in enumerate(learners):
            selected = [lookup[learner, n] for n in budgets]

            if show_ci:
                plot_band(ax, budgets, selected, metric, learner, i, scale=100)
            else:
                means = [100 * float(r[metric]) for r in selected]
                ax.plot(budgets, means, marker=MARKERS[i % len(MARKERS)],
                        color=color(learner, i), linewidth=2.2, markersize=6.5,
                        markeredgecolor='white', markeredgewidth=.7, zorder=3)

        # Chance varies with the class composition of eligible tasks.
        baseline = dict(color=INK, linestyle='--', linewidth=1.3, alpha=.85, zorder=1)

        if j == 0 and not np.allclose(chance, chance[0]):
            ax.plot(budgets, chance, **baseline)
        else:
            ax.axhline(chance[0] if j == 0 else 0, **baseline)

        xlabel = 'Labelled examples per task'
        if log_x:
            ax.set_xscale('log')
            ax.minorticks_off()
            xlabel += ' (log scale)'

        ax.set_xticks(budgets, tick_labels)
        ax.set(xlabel=xlabel, ylabel=ylabel)

        # Adjust bounds to accommodate the observed performance.
        low, high = ax.dataLim.intervaly
        if j == 0:
            ax.set_ylim(min(30, low - 2), max(70, high + 3))
        else:
            ax.set_ylim(min(-5, low - 2), max(50, high + 3))

        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.margins(x=.04)
        style_axis(ax)

        if not log_x:
            separate_first_ticks(ax)

        panel_title(ax, 'ab'[j], title)

    coverage = f'{counts[0]} tasks'
    if varying:
        coverage = ('Eligible task counts in parentheses' if log_x
                    else 'Tasks per point  ' + ', '.join(map(str, counts)))

    runs = config['runs']
    subtitle = f"VCI-50  |  {runs} {'run' if runs == 1 else 'runs'} per task and budget  ·  {coverage}"

    if show_ci:
        subtitle += '  ·  Shading shows 95% task-bootstrap CIs'

    heading(fig, grid, 'Sample-efficient learning', subtitle)
    shared_legend(fig.add_subplot(grid[2, :]), learners, chance=True)
    save(fig, out, 'fig1_learning_curves')

def family_heatmap(rows, config, budget, out, normalized=False):
    learners = config['learners']
    families = list(dict.fromkeys(r['family'] for r in rows))
    rows     = [r for r in rows if int(r['budget']) == budget]
    
    lookup = {(r['family'], r['learner']): r for r in rows}
    metric = 'normalized_accuracy' if normalized else 'accuracy'
    values = np.full((len(families), len(learners)), np.nan)
    chance = np.full(len(families), np.nan)
    counts = [0] * len(families)
    for i, family in enumerate(families):
        group = [lookup[family, l] for l in learners if (family, l) in lookup]
        if not group:
            continue
        if len(group) != len(learners) or len({r['n_tasks'] for r in group}) != 1:
            raise ValueError(f'Inconsistent {family} results at budget {budget}.')
        counts[i] = int(group[0]['n_tasks'])
        chance[i] = 100*float(group[0]['chance'])
        values[i] = [100*float(r[metric]) for r in group]
    expected = config.get('tasks_per_budget', {}).get(str(budget), sum(counts))
    if not sum(counts) or sum(counts) != int(expected):
        raise ValueError(f'Family counts do not match the scored tasks at budget {budget}.')
    
    fig, ax = plt.subplots(figsize=(max(8.7, 1.55*len(learners)+3.5), 6.7), layout='constrained')
    if normalized:
        # Zero is chance; keep the diverging scale centered exactly at zero.
        norm  = TwoSlopeNorm(vmin=min(-100, np.nanmin(values)), vcenter=0, vmax=100)
        cmap  = LinearSegmentedColormap.from_list('nacc', ['#A94C37', '#FAFAF9', '#245E87'])
        image = ax.imshow(values, cmap=cmap, norm=norm, aspect='auto')
    else:
        cmap = LinearSegmentedColormap.from_list('acc', ['#F3F7FA', '#A8C6DA', '#427EA8', '#163B60'])
        image = ax.imshow(values, cmap=cmap, vmin=0, vmax=100, aspect='auto')
    
    for i, row in enumerate(values):
        for j, value in enumerate(row):
            if not counts[i]:
                ax.text(j, i, '—', ha='center', va='center', fontsize=11, fontweight='medium', color=INK)
                continue
            rgba       = image.cmap(image.norm(value))
            brightness = .2126*rgba[0]+.7152*rgba[1]+.0722*rgba[2]
            ax.text(j, i, f'{value:.1f}', ha='center', va='center', fontsize=11, fontweight='medium', color='white' if brightness < .53 else INK)
    
    labels = [FAMILY_NAMES.get(f, f.replace('_', ' ').title()) for f in families]
    if not normalized:
        labels = [f'{f} ({c:.0f}%)' if np.isfinite(c) else f for f, c in zip(labels, chance)]
    
    ax.set_xticks(range(len(learners)), [short_name(l) for l in learners], fontweight='bold')
    ax.set_yticks(range(len(families)), labels)
    ax.set_xticks(np.arange(len(learners)+1)-.5, minor=True)
    ax.set_yticks(np.arange(len(families)+1)-.5, minor=True)
    ax.grid(which='minor', color='white', linewidth=1.4)
    ax.tick_params(which='both', length=0, pad=8)
    ax.set(xlabel='Learning approach', ylabel='Visual family' if normalized else 'Visual family (uniform chance)')
    
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1.0)
        spine.set_color(INK)
    
    fig.suptitle('Performance across visual capabilities', fontsize=18, fontweight='bold')
    coverage = f"{counts[0]} {'task' if counts[0] == 1 else 'tasks'} per family"
    if 0 in counts:
        coverage = f'{sum(counts)} tasks across {np.count_nonzero(counts)} families  ·  Dashes indicate no eligible tasks'
    elif len(set(counts)) > 1:
        coverage = f'{min(counts)}–{max(counts)} tasks per family ({sum(counts)} total)'
    ax.set_title(f'VCI-50  |  {budget} labelled examples per task  ·  {coverage}', fontsize=11, fontweight='normal', color='#566473', pad=12)
    cbar = fig.colorbar(image, ax=ax, shrink=.94, pad=.025, aspect=26)
    cbar.set_label('Chance-normalized accuracy (%)' if normalized else 'Test accuracy (%)', fontweight='bold')
    cbar.outline.set_linewidth(1)
    cbar.ax.tick_params(labelsize=10)
    save(fig, out, 'fig2_family_heatmap')

def efficiency(rows, curves, task_rows, config, out):
    learners, budgets = config['learners'], config['budgets']
    lookup            = {r['learner']: r for r in rows}
    curve_lookup      = {(r['learner'], int(r['budget'])): r for r in curves}
    task_lookup       = {(r['learner'], r['task_id']): float(r['total_s']) for r in task_rows}
    
    tasks     = sorted({r['task_id'] for r in task_rows})
    reference = 'cnn' if 'cnn' in learners else learners[0]
    costs     = {l: np.array([task_lookup[l, t] for t in tasks]) for l in learners}
   
    if any(not np.isfinite(v).all() or (v <= 0).any() for v in costs.values()):
        raise ValueError('Relative log-cost requires positive finite task-solving times.')
    rng   = np.random.default_rng(config['bootstrap_seed'])
    draws = rng.integers(len(tasks), size=(config['bootstrap'], len(tasks)))
    
    reference_draws = costs[reference][draws].mean(axis=1)
    legend_rows     = int(np.ceil(len(learners)/3))
    
    fig  = plt.figure(figsize=(max(16.2, 1.25*len(learners)+10.5), 5.3+.33*legend_rows), layout='constrained')
    grid = fig.add_gridspec(3, 3, height_ratios=[.10, 1, .10*legend_rows], width_ratios=[1, 1.15, 1])
    ax, timing, scaling = [fig.add_subplot(grid[1, i]) for i in range(3)]

    # (a) Preserve the paired bootstrap of the relative mean task-solving cost.
    for i, learner in enumerate(learners):
        r = lookup[learner]
        x = costs[learner].mean() / costs[reference].mean()
        lo, hi   = np.quantile(costs[learner][draws].mean(axis=1) / reference_draws, [.025, .975])
        y        = 100*float(r['aulc'])
        ylo, yhi = 100*float(r['aulc_ci_low']), 100*float(r['aulc_ci_high'])
        ax.errorbar(x, y, xerr=[[max(0, x-lo)], [max(0, hi-x)]],
                    yerr=[[max(0, y-ylo)], [max(0, yhi-y)]], color=color(learner, i),
                    marker=MARKERS[i % len(MARKERS)], markersize=8, linestyle='none',
                    capsize=3.5, elinewidth=1.5, markeredgecolor='white', markeredgewidth=.7, zorder=3)
    
    ax.axvline(1, linestyle='--', color='#707C89', linewidth=1.2)
    ax.set(xscale='log', xlabel=f'Relative task-solving cost (× {name(reference)})', ylabel='AULC (%)', ylim=(0, 100))
    
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.margins(x=.15)
    log_ticks(ax.xaxis)
    style_axis(ax, grid='both')
    panel_title(ax, 'a', 'Sample efficiency vs. cost')

    # (b) Phase colors are fixed across all learners; bars retain a zero baseline.
    x          = np.arange(len(learners))
    adaptation = np.array([float(lookup[l]['adaptation_s']) for l in learners])
    inference  = np.array([float(lookup[l]['inference_s']) for l in learners])
    timing.bar(x, adaptation, width=.66, color=PHASE_COLORS[0], edgecolor='white', linewidth=.7, label='Adaptation', zorder=3)
    timing.bar(x, inference, bottom=adaptation, width=.66, color=PHASE_COLORS[1], edgecolor='white', linewidth=.7, label='Inference (10 queries)', zorder=3)
    
    totals  = adaptation+inference
    maximum = max(totals.max(), 1e-12)
    for i, total in enumerate(totals):
        timing.text(i, total+.018*maximum, f'{total:.3g}', ha='center', va='bottom', fontsize=9, fontweight='bold', color=INK)
    
    timing.set_xticks(x, [short_name(l) for l in learners], fontsize=9)
    timing.set(xlabel='Learning approach', ylabel='Mean task-solving time (s)', ylim=(0, 1.38*maximum))
    timing.yaxis.set_major_locator(MaxNLocator(nbins=5))
    timing.legend(loc='upper left', fontsize=9, frameon=False, handlelength=1.3)
    style_axis(timing)
    panel_title(timing, 'b', 'Adaptation and inference')

    # (c) Keep uncertainty bands and use log scaling only for positive intervals.
    use_log = all(float(r['adaptation_s_ci_low']) > 0 for r in curves)
    for i, learner in enumerate(learners):
        selected = [curve_lookup[learner, n] for n in budgets]
        plot_band(scaling, budgets, selected, 'adaptation_s', learner, i)
    scaling.set(xlabel='Labelled examples per task', ylabel='Mean adaptation time (s)', xticks=budgets)
    
    if use_log:
        scaling.set_yscale('log')
        log_ticks(scaling.yaxis)
    else:
        scaling.set_ylim(bottom=0)
        scaling.yaxis.set_major_locator(MaxNLocator(nbins=5))
    
    scaling.margins(x=.04)
    style_axis(scaling)
    separate_first_ticks(scaling)
    panel_title(scaling, 'c', 'Test-time adaptation scaling')
    coverage = f'{min(budgets)}-{max(budgets)} labelled examples'
    if any(int(r['n_tasks']) != config.get('n_tasks', 50) for r in curves):
        coverage = f'(a–b) {len(tasks)} tasks, each over its available budgets  ·  (c) {coverage}'
    heading(fig, grid, 'Sample efficiency and computational cost',
            f"VCI-50  |  {coverage}  ·  Error bars and bands: 95% task-bootstrap CI")
    shared_legend(fig.add_subplot(grid[2, :]), learners)
    save(fig, out, 'fig3_efficiency')

def make_figures(analysis, out, budget=None, normalized=False):
    config = json.loads((analysis/'analysis_config.json').read_text())
    curves = read_csv(analysis/'learning_curve.csv')
    config['budgets'] = scored_budgets(curves, config)
    budget = max(config['budgets']) if budget is None else budget
    
    if budget not in config['budgets']:     raise ValueError(f'Budget {budget} is not in the scored experiment.')
    if out.exists() and any(out.iterdir()): raise ValueError(f'{out} is not empty; choose a fresh figure directory.')
    
    out.mkdir(parents=True, exist_ok=True)
    set_style()
    learning_curves(curves, config, out)
    family_heatmap(read_csv(analysis/'per_family.csv'), config, budget, out, normalized)
    
    if config['aulc_available']:
        efficiency(read_csv(analysis/'learner_summary.csv'), curves, read_csv(analysis/'task_aulc.csv'), config, out)
    else:
        print('Figure 3 omitted because no task has two scored budgets.')
    if 'icl' in config['learners']:
        print('ICL latency includes remote context processing and transport; compare as system-level latency, not matched-hardware compute.')
    
    print(f'Figures saved to {out}')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analysis', type=Path, default=Path('analysis/test'))
    parser.add_argument('--out', type=Path, default=None)
    parser.add_argument('--budget', type=int, default=None, help='Heatmap budget; default is largest evaluated budget.')
    parser.add_argument('--normalized-heatmap', action='store_true')
    args = parser.parse_args()
    make_figures(args.analysis, args.out or args.analysis/'figures', args.budget, args.normalized_heatmap)

if __name__ == '__main__':
    main()