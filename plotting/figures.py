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
NAMES = {'cnn': 'Tiny-CNN', 'features': 'ResNet18 + Log. Regression', 'finetune': 'ResNet18 Fine-Tuning',
         'retrieval': 'ResNet18 + Prototypes', 'meta_icl': 'ResNet18 + Meta-ICL', 'cue_average': 'Cue Average'}
COLORS       = {'cnn': '#626B78', 'features': '#0072B2', 'finetune': '#D55E00', 
                'retrieval': '#009E73', 'meta_icl': '#8B4BA5', 'cue_average': '#AD7B05'}
MARKERS      = {'cnn': 'o', 'features': 's', 'finetune': '^', 'retrieval': 'D', 'meta_icl': 'P', 'cue_average': 'v'}
INK, GRID    = '#202A36', '#DCE2E9'
PHASE_COLORS = ('#365C86', '#E3AD58')
FAMILY_NAMES = {'recognition': 'Recognition', 'numerical': 'Numerical reasoning', 'spatial': 'Spatial relationships',
                'geometry': 'Geometry', 'texture': 'Textures', 'logic': 'Logical composition', 'sequence': 'Sequential patterns',
                'transformation': 'Transformations', 'anomaly': 'Anomaly detection', 'topology': 'Topology'}

def name(learner):         return NAMES.get(learner, learner.replace('_', ' ').title())
def color(learner, index): return COLORS.get(learner, plt.get_cmap('tab10')(index % 10))

def short_name(learner):
    return {'features': 'ResNet18\n+ Log. Regression', 'finetune': 'ResNet18\nFine-Tuning',
            'retrieval': 'ResNet18\n+ Prototypes', 'meta_icl': 'ResNet18\n+ Meta-ICL',
            'cue_average': 'Cue\nAverage'}.get(learner, name(learner))

def line_style(learner, index):
    # Keep symbols and colours consistent when showing a subset of methods.
    marker = MARKERS.get(learner, ('o', 's', '^', 'D', 'P', 'X')[index % 6])
    return dict(color=color(learner, index), marker=marker, linewidth=2.2,
                linestyle='--' if learner == 'cue_selection' else '-',
                markersize=10 if marker == '*' else 6.5, markeredgecolor='white', markeredgewidth=.7)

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
    handles = [Line2D([0], [0], label=name(l), **line_style(l, i)) for i, l in enumerate(learners)]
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
    ax.plot(budgets, mean, zorder=3, **line_style(learner, index))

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
                ax.plot(budgets, means, zorder=3, **line_style(learner, i))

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

def task_means(rows, config):
    """Average scored budgets within each task, then give every task equal weight."""
    learners, budgets = config['learners'], config['budgets']
    scores = {learner: {} for learner in learners}
    for row in rows:
        learner, budget = row['learner'], int(row['budget'])
        if learner not in scores or budget not in budgets:
            continue
        key = (row['task_id'], budget)
        if key in scores[learner]:
            raise ValueError(f'Duplicate score for {learner}, {key}.')
        scores[learner][key] = (float(row['accuracy']), float(row['adaptation_s']), float(row['inference_s']))

    # Each learner must face the same tasks at the same budgets.
    keys = scores[learners[0]].keys()
    if not keys or any(values.keys() != keys for values in scores.values()):
        raise ValueError('Learners must have matching task and budget pairs in per_task.csv.')
    by_task = {}
    for task, budget in keys:
        by_task.setdefault(task, []).append((task, budget))

    for budget in budgets:
        expected = config.get('tasks_per_budget', {}).get(str(budget))
        if expected is not None and sum(b == budget for _, b in keys) != int(expected):
            raise ValueError(f'Inconsistent task counts at budget {budget}.')

    means = []
    for learner in learners:
        task_values = [np.mean([scores[learner][key] for key in group], axis=0) for group in by_task.values()]
        means.append(np.mean(task_values, axis=0))
    return np.array(means), len(by_task)

def efficiency(task_rows, curves, config, out):
    learners, budgets = config['learners'], config['budgets']
    curve_lookup      = {(r['learner'], int(r['budget'])): r for r in curves}
    means, n_tasks    = task_means(task_rows, config)
    
    accuracy              = 100 * means[:, 0]
    adaptation, inference = 1000 * means[:, 1:].T

    legend_rows = int(np.ceil(len(learners) / 3))
    fig         = plt.figure(figsize=(max(13.8, 1.3 * len(learners) + 7.5), 5.3 + .33 * legend_rows), layout='constrained')
    grid        = fig.add_gridspec(3, 2, height_ratios=[.10, 1, .10 * legend_rows], width_ratios=[1.18, 1])
    timing, scaling = [fig.add_subplot(grid[1, i]) for i in range(2)]

    # (a) Bar height is total time in milliseconds. Labels show mean test accuracy.
    x    = np.arange(len(learners))
    bars = dict(width=.64, edgecolor='white', linewidth=.7, zorder=3)
    timing.bar(x, adaptation, color=PHASE_COLORS[0], label='Adaptation', **bars)
    timing.bar(x, inference, bottom=adaptation, color=PHASE_COLORS[1], label='Inference (10 queries)', **bars)

    totals = adaptation + inference
    for i, total in enumerate(totals):
        timing.annotate(f'{accuracy[i]:.1f}%', (i, total), xytext=(0, 5), textcoords='offset points',
                        ha='center', va='bottom', fontsize=11, fontweight='bold', color=INK)

    timing.set_xticks(x, [short_name(l) for l in learners], fontsize=9)
    timing.set(xlabel='Learning approach', ylabel='Mean time per task (ms)', ylim=(0, 1.28 * max(totals.max(), 1e-12)))
    timing.yaxis.set_major_locator(MaxNLocator(nbins=6))
    timing.legend(loc='upper center', ncol=2, fontsize=10, frameon=False, handlelength=1.4)
    style_axis(timing)
    panel_title(timing, 'a', 'Time per task and test accuracy')

    # (b) Keep uncertainty bands and use log scaling only for positive intervals.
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
    panel_title(scaling, 'b', 'Test-time adaptation scaling')
    heading(fig, grid, 'Sample efficiency and computational cost',
            f'VCI-50  |  (a) {n_tasks} equally weighted tasks  ·  Percentages show mean test accuracy  ·  '
            '(b) Shading shows 95% task-bootstrap CIs')
    shared_legend(fig.add_subplot(grid[2, :]), learners)
    save(fig, out, 'fig3_efficiency')
    
def cue_average_curve(rows, config, out):
    """Compare three learners on the same tasks at every label budget."""
    methods = ('retrieval', 'finetune', 'cue_average')
    budgets = (5, 10, 15, 20)

    if not set(methods) <= set(config['learners']) or not set(budgets) <= set(config['budgets']):
        return

    # Each row already averages the runs for one learner, task and budget.
    by_task = {}
    for row in rows:
        method, n = row['learner'], int(row['budget'])
        if method in methods and n in budgets:
            by_task.setdefault(row['task_id'], {})[method, n] = 100 * float(row['accuracy'])

    # Keep only tasks evaluated under every condition.
    matched = [t for t in by_task.values() if len(t) == len(methods) * len(budgets)]

    if not matched:
        raise ValueError('No tasks are shared by all three learners at all four budgets.')

    fig, ax = plt.subplots(figsize=(12, 6.75))
    fig.subplots_adjust(left=.10, right=.68, bottom=.15, top=.77)

    fig.text(.05, .90, 'Does averaging visual cues improve accuracy?',
             fontsize=23, weight='bold')

    fig.text(.05, .83, f"The same {len(matched)} tasks at every budget  ·  "
             f"{config['runs']} runs per task and budget", fontsize=14, color='#435671')

    for i, method in enumerate(methods):
        means = [np.mean([t[method, n] for t in matched]) for n in budgets]

        style = line_style(method, i)
        style.update(linewidth=3.5 if method == 'cue_average' else 2.5, markersize=9)

        ax.plot(budgets, means, **style)

        # Label each curve directly instead of using a separate legend.
        ax.annotate(f'{means[-1]:.1f}%   {name(method)}', (budgets[-1], means[-1]),
                    xytext=(16, 0), textcoords='offset points', va='center',
                    color=style['color'], fontsize=12, weight='bold')

    ax.set_xticks(budgets)
    ax.set_xlabel('Labelled examples per task', fontsize=14, labelpad=10)
    ax.set_ylabel('Mean test accuracy (%)', fontsize=14, labelpad=10)

    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    ax.margins(x=.03, y=.13)
    ax.grid(axis='y')
    ax.tick_params(length=0, pad=8, labelsize=12)

    ax.spines[['top', 'left', 'right']].set_visible(False)
    ax.spines['bottom'].set_color(GRID)

    save(fig, out, 'fig4_cue_average')

def make_figures(analysis, out, budget=None, normalized=False, learners=None):
    config = json.loads((analysis/'analysis_config.json').read_text())
    if learners is not None:
        missing = [key for key in learners if key not in config['learners']]
        if missing:
            raise ValueError(f"Unscored learners: {', '.join(missing)}. Include them when running metrics.py.")
        if not learners or len(set(learners)) != len(learners):
            raise ValueError('Provide a nonempty list of unique learner names.')
        config['learners'] = list(learners)

    def selected_rows(filename):
        return [r for r in read_csv(analysis / filename) if r['learner'] in config['learners']]

    curves = selected_rows('learning_curve.csv')
    config['budgets'] = scored_budgets(curves, config)
    budget = max(config['budgets']) if budget is None else budget
    
    if budget not in config['budgets']:     raise ValueError(f'Budget {budget} is not in the scored experiment.')
    if out.exists() and any(out.iterdir()): raise ValueError(f'{out} is not empty; choose a fresh figure directory.')
    
    out.mkdir(parents=True, exist_ok=True)
    set_style()
    learning_curves(curves, config, out)
    family_heatmap(selected_rows('per_family.csv'), config, budget, out, normalized)
    efficiency(selected_rows('per_task.csv'), curves, config, out)
    cue_average_curve(selected_rows('per_task.csv'), config, out)

    print(f'Figures saved to {out}')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analysis', type=Path, default=Path('analysis/test'))
    parser.add_argument('--out', type=Path, default=None)
    parser.add_argument('--budget', type=int, default=None, help='Heatmap budget; default is largest evaluated budget.')
    parser.add_argument('--learners', nargs='+', help='Show only these scored learners, in this order.')
    parser.add_argument('--normalized-heatmap', action='store_true')
    args = parser.parse_args()
    make_figures(args.analysis, args.out or args.analysis/'figures', args.budget, args.normalized_heatmap, args.learners)

if __name__ == '__main__':
    main()