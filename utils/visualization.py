'''
Visualization utilities for Order Learning experiments.

Provides functions for visualizing:
- Unmasking order during generation
- Training curves (MDM loss, Policy loss, baselines)
- Swap probability distributions
- Order comparison bar charts
- Attention patterns

All visualizations are publication-ready with customizable styles.
'''

import os
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import numpy as np

# Matplotlib is optional for headless environments
try:
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from matplotlib.colors import LinearSegmentedColormap
    import matplotlib.gridspec as gridspec
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


# Publication-ready style settings
PAPER_STYLE = {
    'font.size': 12,
    'axes.labelsize': 12,
    'axes.titlesize': 14,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.titlesize': 16,
    'axes.grid': True,
    'grid.alpha': 0.3,
    'axes.spines.top': False,
    'axes.spines.right': False,
}

# Color schemes
COLORS = {
    'learned': '#2ecc71',  # Green
    'l2r': '#3498db',      # Blue
    'r2l': '#9b59b6',      # Purple
    'random': '#95a5a6',   # Gray
    'oracle': '#f1c40f',   # Yellow
}


def set_paper_style():
    '''Apply publication-ready style to matplotlib.'''
    if HAS_MATPLOTLIB:
        plt.rcParams.update(PAPER_STYLE)


def visualize_unmasking_order(
    sequence: List[str],
    order: List[int],
    prompt_length: int,
    save_path: Optional[str] = None,
    title: str = 'Unmasking Order'
) -> Optional[Any]:
    '''
    Visualize the order in which tokens are unmasked.

    Args:
        sequence: List of tokens (strings).
        order: List of position indices in unmasking order.
        prompt_length: Length of the prompt (not unmasked).
        save_path: Path to save the figure.
        title: Title for the plot.

    Returns:
        Matplotlib figure if available, else None.
    '''
    if not HAS_MATPLOTLIB:
        print("Matplotlib not available, skipping visualization")
        return None

    seq_len = len(sequence)

    # Create order mapping
    order_map = {pos: i + 1 for i, pos in enumerate(order)}

    fig, ax = plt.subplots(figsize=(max(12, seq_len * 0.5), 3))

    # Color map: prompt (gray), answer positions colored by order
    colors = []
    texts = []

    for i, token in enumerate(sequence):
        if i < prompt_length:
            colors.append('lightgray')
            texts.append(token)
        elif i in order_map:
            # Normalize order to [0, 1] for colormap
            norm_order = order_map[i] / len(order)
            colors.append(plt.cm.viridis(norm_order))
            texts.append(f"{token}\n({order_map[i]})")
        else:
            colors.append('white')
            texts.append(token)

    # Draw boxes
    for i, (color, text) in enumerate(zip(colors, texts)):
        rect = mpatches.FancyBboxPatch(
            (i, 0), 0.9, 1,
            boxstyle="round,pad=0.05",
            facecolor=color,
            edgecolor='black',
            linewidth=1
        )
        ax.add_patch(rect)
        ax.text(i + 0.45, 0.5, text, ha='center', va='center', fontsize=8)

    ax.set_xlim(-0.5, seq_len + 0.5)
    ax.set_ylim(-0.5, 1.5)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title(title)

    # Add colorbar
    sm = plt.cm.ScalarMappable(cmap=plt.cm.viridis, norm=plt.Normalize(1, len(order)))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, orientation='horizontal', pad=0.1, aspect=30)
    cbar.set_label('Unmasking Order (1 = first)')

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved visualization to {save_path}")

    return fig


def plot_training_curves(
    metrics: Dict[str, List[float]],
    save_path: Optional[str] = None,
    title: str = 'Training Curves'
) -> Optional[Any]:
    '''
    Plot training curves for multiple metrics.

    Args:
        metrics: Dictionary mapping metric names to lists of values.
        save_path: Path to save the figure.
        title: Title for the plot.

    Returns:
        Matplotlib figure if available, else None.
    '''
    if not HAS_MATPLOTLIB:
        print("Matplotlib not available, skipping visualization")
        return None

    num_metrics = len(metrics)
    if num_metrics == 0:
        return None

    fig, axes = plt.subplots(1, num_metrics, figsize=(5 * num_metrics, 4))

    if num_metrics == 1:
        axes = [axes]

    for ax, (name, values) in zip(axes, metrics.items()):
        ax.plot(values, linewidth=1.5)
        ax.set_xlabel('Step')
        ax.set_ylabel(name)
        ax.set_title(name)
        ax.grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=14)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved training curves to {save_path}")

    return fig


def visualize_attention(
    attention_weights: torch.Tensor,
    tokens: Optional[List[str]] = None,
    save_path: Optional[str] = None,
    title: str = 'Attention Weights'
) -> Optional[Any]:
    '''
    Visualize attention weights as a heatmap.

    Args:
        attention_weights: Attention weights of shape (seq_len, seq_len).
        tokens: Optional list of token strings for labels.
        save_path: Path to save the figure.
        title: Title for the plot.

    Returns:
        Matplotlib figure if available, else None.
    '''
    if not HAS_MATPLOTLIB:
        print("Matplotlib not available, skipping visualization")
        return None

    if isinstance(attention_weights, torch.Tensor):
        attention_weights = attention_weights.detach().cpu().numpy()

    seq_len = attention_weights.shape[0]

    fig, ax = plt.subplots(figsize=(8, 8))

    im = ax.imshow(attention_weights, cmap='viridis', aspect='auto')

    if tokens is not None and len(tokens) <= 32:
        ax.set_xticks(range(seq_len))
        ax.set_yticks(range(seq_len))
        ax.set_xticklabels(tokens, rotation=45, ha='right', fontsize=8)
        ax.set_yticklabels(tokens, fontsize=8)

    ax.set_xlabel('Key Position')
    ax.set_ylabel('Query Position')
    ax.set_title(title)

    plt.colorbar(im, ax=ax, label='Attention Weight')
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved attention visualization to {save_path}")

    return fig


def visualize_generation_process(
    generation_history: List[List[str]],
    save_path: Optional[str] = None,
    title: str = 'Generation Process'
) -> Optional[Any]:
    '''
    Visualize the step-by-step generation process.

    Args:
        generation_history: List of token sequences at each step.
        save_path: Path to save the figure.
        title: Title for the plot.

    Returns:
        Matplotlib figure if available, else None.
    '''
    if not HAS_MATPLOTLIB:
        print("Matplotlib not available, skipping visualization")
        return None

    num_steps = len(generation_history)
    seq_len = len(generation_history[0]) if generation_history else 0

    if num_steps == 0 or seq_len == 0:
        return None

    fig, ax = plt.subplots(figsize=(max(12, seq_len * 0.4), max(4, num_steps * 0.3)))

    # Create grid
    for step, tokens in enumerate(generation_history):
        y = num_steps - step - 1  # Flip so step 0 is at top

        for pos, token in enumerate(tokens):
            # Color based on whether token is masked
            if token == '[MASK]':
                color = 'lightgray'
                text_color = 'gray'
            else:
                color = 'lightblue'
                text_color = 'black'

            rect = mpatches.Rectangle(
                (pos, y), 0.9, 0.9,
                facecolor=color,
                edgecolor='black',
                linewidth=0.5
            )
            ax.add_patch(rect)
            ax.text(pos + 0.45, y + 0.45, token, ha='center', va='center',
                   fontsize=7, color=text_color)

    ax.set_xlim(-0.5, seq_len + 0.5)
    ax.set_ylim(-0.5, num_steps + 0.5)
    ax.set_xlabel('Position')
    ax.set_ylabel('Step')
    ax.set_yticks(range(num_steps))
    ax.set_yticklabels([f'Step {i}' for i in range(num_steps)][::-1])
    ax.set_title(title)

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved generation process to {save_path}")

    return fig


def create_html_visualization(
    sequence: List[str],
    order: List[int],
    prompt_length: int,
    save_path: str
) -> str:
    '''
    Create an HTML visualization of the unmasking order.

    This works without matplotlib and can be viewed in any browser.

    Args:
        sequence: List of tokens.
        order: List of position indices in unmasking order.
        prompt_length: Length of the prompt.
        save_path: Path to save the HTML file.

    Returns:
        Path to saved HTML file.
    '''
    order_map = {pos: i + 1 for i, pos in enumerate(order)}
    max_order = len(order)

    html_content = '''
<!DOCTYPE html>
<html>
<head>
    <style>
        .container { display: flex; flex-wrap: wrap; gap: 5px; padding: 20px; font-family: monospace; }
        .token { padding: 10px; border: 1px solid black; border-radius: 5px; text-align: center; min-width: 40px; }
        .prompt { background-color: #d3d3d3; }
        .order-label { font-size: 10px; color: #666; }
        h2 { font-family: sans-serif; }
    </style>
</head>
<body>
    <h2>Unmasking Order Visualization</h2>
    <div class="container">
'''

    for i, token in enumerate(sequence):
        if i < prompt_length:
            html_content += f'<div class="token prompt">{token}</div>\n'
        elif i in order_map:
            # Calculate color based on order
            hue = (order_map[i] - 1) / max_order * 120  # Green to red
            html_content += f'''<div class="token" style="background-color: hsl({hue}, 70%, 70%);">
                {token}<br><span class="order-label">#{order_map[i]}</span>
            </div>\n'''
        else:
            html_content += f'<div class="token">{token}</div>\n'

    html_content += '''
    </div>
    <p style="font-family: sans-serif;">
        Gray = prompt tokens, Colored = answer tokens (numbered by unmasking order)
    </p>
</body>
</html>
'''

    os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
    with open(save_path, 'w') as f:
        f.write(html_content)

    print(f"Saved HTML visualization to {save_path}")
    return save_path


# ============================================================================
# New Visualization Functions for Order Learning
# ============================================================================

def plot_swap_distribution(
    policy,
    position_names: Optional[Dict[int, str]] = None,
    save_path: Optional[str] = None,
    title: str = 'Swap Probability Distribution',
    cmap: str = 'Blues',
    figsize: Tuple[int, int] = (8, 6)
) -> Optional[Any]:
    '''
    Plot swap probability distribution as a heatmap.

    Args:
        policy: SingleSwapPolicy with get_swap_distribution_matrix method.
        position_names: Optional dict mapping position indices to names.
        save_path: Path to save the figure.
        title: Title for the plot.
        cmap: Colormap name.
        figsize: Figure size.

    Returns:
        Matplotlib figure if available.
    '''
    if not HAS_MATPLOTLIB:
        print("Matplotlib not available, skipping visualization")
        return None

    set_paper_style()

    # Get swap distribution matrix
    if hasattr(policy, 'get_swap_distribution_matrix'):
        matrix = policy.get_swap_distribution_matrix().detach().cpu().numpy()
    else:
        print("Policy does not have get_swap_distribution_matrix method")
        return None

    seq_len = matrix.shape[0]

    fig, ax = plt.subplots(figsize=figsize)

    # Plot heatmap
    im = ax.imshow(matrix, cmap=cmap, aspect='equal', vmin=0)

    # Add colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Swap Probability')

    # Set labels
    if position_names:
        labels = [position_names.get(i, str(i)) for i in range(seq_len)]
    else:
        labels = [f'Pos {i}' for i in range(seq_len)]

    ax.set_xticks(range(seq_len))
    ax.set_yticks(range(seq_len))
    ax.set_xticklabels(labels, rotation=45, ha='right')
    ax.set_yticklabels(labels)

    ax.set_xlabel('Position j')
    ax.set_ylabel('Position i')
    ax.set_title(title)

    # Annotate cells with values
    for i in range(seq_len):
        for j in range(seq_len):
            if matrix[i, j] > 0.001:  # Only annotate non-zero
                text_color = 'white' if matrix[i, j] > 0.5 * matrix.max() else 'black'
                ax.text(j, i, f'{matrix[i, j]:.2f}', ha='center', va='center',
                       color=text_color, fontsize=8)

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved swap distribution to {save_path}")

    return fig


def plot_order_comparison(
    comparison_results: Dict[str, Dict[str, float]],
    metric: str = 'mean_loss',
    save_path: Optional[str] = None,
    title: str = 'Order Strategy Comparison',
    figsize: Tuple[int, int] = (10, 6)
) -> Optional[Any]:
    '''
    Plot bar chart comparing different order strategies.

    Args:
        comparison_results: Dict from OrderEvaluator.compare_orders().
        metric: Metric to plot ('mean_loss' or 'mean_accuracy').
        save_path: Path to save the figure.
        title: Title for the plot.
        figsize: Figure size.

    Returns:
        Matplotlib figure if available.
    '''
    if not HAS_MATPLOTLIB:
        print("Matplotlib not available, skipping visualization")
        return None

    set_paper_style()

    # Filter to strategy results only
    strategies = ['learned', 'l2r', 'r2l', 'random', 'oracle']
    data = {k: v for k, v in comparison_results.items() if k in strategies and metric in v}

    if not data:
        print(f"No data found for metric: {metric}")
        return None

    fig, ax = plt.subplots(figsize=figsize)

    names = list(data.keys())
    values = [data[name][metric] for name in names]
    colors = [COLORS.get(name, '#333333') for name in names]

    bars = ax.bar(names, values, color=colors, edgecolor='black', linewidth=1)

    # Add value labels on bars
    for bar, value in zip(bars, values):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, height,
                f'{value:.4f}', ha='center', va='bottom', fontsize=10)

    # Highlight learned order
    if 'learned' in names:
        idx = names.index('learned')
        bars[idx].set_edgecolor('#27ae60')
        bars[idx].set_linewidth(3)

    ax.set_xlabel('Order Strategy')
    ax.set_ylabel(metric.replace('_', ' ').title())
    ax.set_title(title)

    # Add improvement annotation if available
    if 'improvement_vs_l2r' in comparison_results:
        improvement = comparison_results['improvement_vs_l2r']
        sign = '+' if improvement > 0 else ''
        ax.annotate(f'vs L2R: {sign}{improvement:.1f}%',
                   xy=(0.95, 0.95), xycoords='axes fraction',
                   ha='right', va='top', fontsize=10,
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved order comparison to {save_path}")

    return fig


def plot_training_history(
    history: Dict[str, List[float]],
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (14, 10)
) -> Optional[Any]:
    '''
    Plot comprehensive training history with multiple subplots.

    Args:
        history: Training history dict with keys like 'train_loss', 'val_loss',
                'policy_loss', 'temperature', 'val_accuracy'.
        save_path: Path to save the figure.
        figsize: Figure size.

    Returns:
        Matplotlib figure if available.
    '''
    if not HAS_MATPLOTLIB:
        print("Matplotlib not available, skipping visualization")
        return None

    set_paper_style()

    # Determine number of subplots based on available metrics
    available_metrics = [k for k, v in history.items() if v and isinstance(v[0], (int, float))]

    n_plots = min(4, len(available_metrics))
    if n_plots == 0:
        return None

    fig, axes = plt.subplots(2, 2, figsize=figsize)
    axes = axes.flatten()

    plot_configs = [
        ('train_loss', 'Training Loss', 'Loss', '#3498db'),
        ('val_loss', 'Validation Loss', 'Loss', '#e74c3c'),
        ('policy_loss', 'Policy Loss', 'Loss', '#2ecc71'),
        ('val_accuracy', 'Validation Accuracy', 'Accuracy', '#9b59b6'),
        ('temperature', 'Temperature Schedule', 'Temperature', '#f39c12'),
    ]

    plot_idx = 0
    for key, title, ylabel, color in plot_configs:
        if key in history and history[key] and plot_idx < 4:
            ax = axes[plot_idx]
            values = history[key]
            epochs = range(1, len(values) + 1)

            ax.plot(epochs, values, color=color, linewidth=2, marker='o', markersize=3)
            ax.set_xlabel('Epoch')
            ax.set_ylabel(ylabel)
            ax.set_title(title)
            ax.grid(True, alpha=0.3)

            plot_idx += 1

    # Hide unused subplots
    for idx in range(plot_idx, 4):
        axes[idx].set_visible(False)

    plt.suptitle('Training History', fontsize=16, y=1.02)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved training history to {save_path}")

    return fig


def plot_step_accuracies(
    step_accuracies: Dict[str, List[float]],
    position_names: Optional[List[str]] = None,
    save_path: Optional[str] = None,
    title: str = 'Per-Step Prediction Accuracy',
    figsize: Tuple[int, int] = (10, 6)
) -> Optional[Any]:
    '''
    Plot per-step prediction accuracy for different orders.

    Args:
        step_accuracies: Dict mapping order names to lists of step accuracies.
        position_names: Optional list of position names for x-axis.
        save_path: Path to save the figure.
        title: Title for the plot.
        figsize: Figure size.

    Returns:
        Matplotlib figure if available.
    '''
    if not HAS_MATPLOTLIB:
        print("Matplotlib not available, skipping visualization")
        return None

    set_paper_style()

    fig, ax = plt.subplots(figsize=figsize)

    for name, accuracies in step_accuracies.items():
        color = COLORS.get(name, '#333333')
        steps = range(1, len(accuracies) + 1)
        ax.plot(steps, accuracies, color=color, linewidth=2,
                marker='o', markersize=6, label=name.upper())

    ax.set_xlabel('Step')
    ax.set_ylabel('Accuracy')
    ax.set_title(title)
    ax.legend(loc='best')
    ax.set_ylim(0, 1)

    if position_names and len(position_names) == len(next(iter(step_accuracies.values()))):
        ax.set_xticks(range(1, len(position_names) + 1))
        ax.set_xticklabels(position_names)

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved step accuracies to {save_path}")

    return fig


def generate_latex_table(results: Dict[str, Any], caption: str = 'Order Comparison Results') -> str:
    '''
    Generate LaTeX table from evaluation results.

    Args:
        results: Evaluation results dictionary.
        caption: Table caption.

    Returns:
        LaTeX table string.
    '''
    strategies = ['learned', 'l2r', 'r2l', 'random', 'oracle']
    available = [s for s in strategies if s in results]

    if not available:
        return "% No results to display"

    latex = r'''
\begin{table}[h]
\centering
\caption{''' + caption + r'''}
\begin{tabular}{lcc}
\toprule
\textbf{Strategy} & \textbf{Mean Loss} & \textbf{Mean Accuracy} \\
\midrule
'''

    for strategy in available:
        data = results[strategy]
        loss = data.get('mean_loss', 0)
        acc = data.get('mean_accuracy', data.get('mean_step_acc', [0])[0] if 'mean_step_acc' in data else 0)

        # Bold the best (learned)
        if strategy == 'learned':
            latex += rf'\textbf{{{strategy.upper()}}} & \textbf{{{loss:.4f}}} & \textbf{{{acc:.4f}}} \\'
        else:
            latex += rf'{strategy.upper()} & {loss:.4f} & {acc:.4f} \\'
        latex += '\n'

    latex += r'''\bottomrule
\end{tabular}
\label{tab:order_comparison}
\end{table}
'''

    return latex


def generate_experiment_report(
    trainer,
    output_dir: str,
    include_figures: bool = True
) -> str:
    '''
    Generate a complete experiment report in Markdown format.

    Args:
        trainer: OrderLearningTrainer instance.
        output_dir: Directory to save report and figures.
        include_figures: Whether to generate and include figures.

    Returns:
        Path to the generated report.
    '''
    os.makedirs(output_dir, exist_ok=True)
    report_path = os.path.join(output_dir, 'experiment_report.md')

    # Gather information
    config = trainer.config
    history = trainer.history

    report = f'''# Order Learning Experiment Report

## Experiment Configuration

| Parameter | Value |
|-----------|-------|
| Training samples | {config.n_train} |
| Test samples | {config.n_test} |
| Total epochs | {config.total_epochs} |
| MDM warmup epochs | {config.mdm_warmup_epochs} |
| Hidden dimension | {config.hidden_dim} |
| Number of layers | {config.num_layers} |
| Batch size | {config.batch_size} |
| MDM learning rate | {config.mdm_lr} |
| Policy learning rate | {config.policy_lr} |

## Training Summary

- **Best validation accuracy**: {trainer.best_val_acc:.4f}
- **Final epoch**: {trainer.epoch + 1}
- **Answer length**: {trainer.answer_len}

## Learned Order Analysis

'''

    # Add analysis if available
    try:
        analysis = trainer.analyze_learned_order()
        report += f'''
- **Most likely swap**: {analysis['most_likely_swap']}
- **Semantic interpretation**: {analysis.get('most_likely_swap_semantic', 'N/A')}
- **Distribution entropy**: {analysis['distribution_entropy']:.4f}
- **Top 5 swaps**: {analysis['top_5_swaps'][:3]}

'''
        if 'description' in analysis:
            report += f'''
### Interpretation
{analysis.get('description', '')}

'''
    except Exception as e:
        report += f"\n*Analysis not available: {e}*\n\n"

    # Generate figures if requested
    if include_figures and HAS_MATPLOTLIB:
        report += "## Visualizations\n\n"

        # Training history
        if history:
            fig_path = os.path.join(output_dir, 'training_history.png')
            plot_training_history(history, save_path=fig_path)
            report += f"### Training History\n![Training History](training_history.png)\n\n"

        # Swap distribution
        try:
            fig_path = os.path.join(output_dir, 'swap_distribution.png')
            position_names = {i: f'digit_{i}' for i in range(trainer.answer_len)}
            plot_swap_distribution(trainer.policy, position_names, save_path=fig_path)
            report += f"### Swap Distribution\n![Swap Distribution](swap_distribution.png)\n\n"
        except Exception as e:
            report += f"*Swap distribution figure not available: {e}*\n\n"

    # Final metrics
    report += f'''
## Final Metrics

| Metric | Value |
|--------|-------|
| Best Validation Accuracy | {trainer.best_val_acc:.4f} |
| Final Training Loss | {history['train_loss'][-1] if history['train_loss'] else 'N/A':.4f} |
| Final Policy Loss | {history['policy_loss'][-1] if history['policy_loss'] else 'N/A':.4f} |

---
*Report generated automatically by Order Learning Pipeline*
'''

    # Write report
    with open(report_path, 'w') as f:
        f.write(report)

    print(f"Generated experiment report at {report_path}")
    return report_path


# ============================================================================
# Module Exports
# ============================================================================

__all__ = [
    # Original functions
    'visualize_unmasking_order',
    'plot_training_curves',
    'visualize_attention',
    'visualize_generation_process',
    'create_html_visualization',
    # New functions
    'plot_swap_distribution',
    'plot_order_comparison',
    'plot_training_history',
    'plot_step_accuracies',
    'generate_latex_table',
    'generate_experiment_report',
    # Utilities
    'set_paper_style',
    'HAS_MATPLOTLIB',
    'COLORS',
]


if __name__ == '__main__':
    # Test visualizations
    sequence = ['1', '2', '3', '+', '4', '5', '6', '=', '5', '7', '9']
    order = [10, 9, 8]  # Unmask positions 10, 9, 8 in that order
    prompt_length = 8

    # Test matplotlib visualization (if available)
    fig = visualize_unmasking_order(sequence, order, prompt_length,
                                    save_path='outputs/test_order.png')

    # Test HTML visualization (always works)
    html_path = create_html_visualization(sequence, order, prompt_length,
                                         save_path='outputs/test_order.html')

    # Test training curves
    metrics = {
        'loss': [1.0 - i * 0.05 for i in range(20)],
        'accuracy': [i * 0.05 for i in range(20)]
    }
    fig = plot_training_curves(metrics, save_path='outputs/test_curves.png')

    print("Visualization tests complete!")
