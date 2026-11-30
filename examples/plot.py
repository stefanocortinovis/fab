import shutil
from typing import Optional, Sequence, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from tqdm import tqdm

from fab.baselines.gaussian import (
    classical_gaussian_mean_ci,
    classical_gaussian_mean_pointestimate,
)
from fab.fab.gaussian import fab_gaussian_ci, fab_gaussian_pointestimate, optimal_w
from fab.models.gaussian import BayesianGaussianModel


def setup_plotting():
    """Use LaTeX when it can render text, otherwise use Matplotlib's renderer."""
    use_tex = all(shutil.which(tool) for tool in ("latex", "dvipng"))
    if use_tex:
        figure = Figure(figsize=(1, 1))
        figure.text(0, 0, r"$\mathbb{R}$", usetex=True)
        try:
            FigureCanvasAgg(figure).draw()
        except (RuntimeError, OSError):
            use_tex = False
    plt.rcParams["text.usetex"] = use_tex


def make_plots_ci(
    df: pd.DataFrame,
    axs: Optional[Sequence[plt.Axes]] = None,
    methods: Optional[Sequence[str]] = None,
    method_labels: Optional[Sequence[str]] = None,
    colors: Optional[Sequence[str]] = None,
    figsize: Optional[Tuple[float, float]] = None,
    x_column: str = "n",
    x_label: Optional[str] = None,
    y_columns: Sequence[str] = ("mse", "width", "coverage"),
    y_labels: Optional[Sequence[str]] = None,
    adjust_bottom: Optional[float] = None,
) -> Union[Sequence[plt.Axes], Tuple[plt.Figure, Sequence[plt.Axes]]]:
    xs = df[x_column].unique()
    xs = np.sort(xs[~np.isnan(xs)])

    if methods is None:
        methods = df.method.unique()

    if method_labels is None:
        method_labels = methods
    else:
        assert len(method_labels) == len(methods)

    if colors is None:
        colors = [f"C{i}" for i in range(len(methods))]
    else:
        assert len(colors) == len(methods)

    if x_label is None:
        x_label = x_column

    if y_labels is None:
        y_labels = y_columns

    if axs is None:
        if figsize is None:
            figsize = (3 * len(y_columns), 3.5)
        fig, axs = plt.subplots(nrows=1, ncols=len(y_columns), figsize=figsize)
    else:
        fig = None

    for i, y_column in enumerate(y_columns):
        for j, method in enumerate(methods):
            values = [
                df[(df[x_column] == x) & (df.method == method)][y_column].mean()
                for x in xs
            ]
            axs[i].plot(
                xs,
                values,
                label=method_labels[j],
                color=colors[j],
                linewidth=1,
                alpha=0.7,
            )

        axs[i].set_ylabel(y_labels[i], fontsize=8)
        axs[i].set_xlabel(x_label, fontsize=8)
        sns.despine(ax=axs[i], top=True, right=True)

    if fig is not None:
        h, l = axs[-1].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=len(methods), bbox_to_anchor=(0.5, 0))
        plt.tight_layout()
        fig.subplots_adjust(bottom=adjust_bottom)
        return fig, axs
    return axs


def make_plots(
    thetas: np.ndarray,
    ys: np.ndarray,
    models: Optional[Sequence[BayesianGaussianModel]] = None,
    *,
    alpha: float = 0.05,
    plot_classical: bool = True,
    s2: Optional[float] = None,
    show_progress: bool = False,
    axs: Optional[Sequence] = None,
    figsize: Optional[Tuple[float, float]] = None,
    model_labels: Optional[Sequence[str]] = None,
    colors: Optional[Sequence[str]] = None,
    bottom_adjustment: Optional[float] = None,
    zoomed_xlim: Optional[Sequence[Tuple[float, float]]] = None,
    zoomed_ylim: Optional[Sequence[Tuple[float, float]]] = None,
):
    if models is None:
        models = []

    if model_labels is None:
        model_labels = [f"model_{i + 1}" for i in range(len(models))]
    else:
        assert len(models) == len(model_labels)

    if colors is None:
        colors = [f"C{i + 1}" for i in range(len(models))]
    else:
        assert len(models) == len(colors)

    if axs is None:
        if figsize is None:
            figsize = (7.75, 6.0)
        fig, axs = plt.subplots(nrows=2, ncols=2, figsize=figsize)
        axs = axs.flatten()
    else:
        assert len(axs) == 4
        fig = None

    if show_progress:
        maybe_tqdm = lambda x: tqdm(x, desc="Plotting models")
    else:
        maybe_tqdm = lambda x: x

    if plot_classical:
        assert s2 is not None

        l, u = classical_gaussian_mean_ci(ys, s2, alpha=alpha)
        est = classical_gaussian_mean_pointestimate(ys)
        axs[0].plot(
            ys,
            l,
            color="C0",
            linestyle="--",
            alpha=0.7,
            zorder=-1,
        )
        axs[0].plot(
            ys,
            u,
            color="C0",
            linestyle="--",
            alpha=0.7,
            zorder=-1,
        )

        axs[1].plot(
            ys,
            est,
            color="C0",
            linestyle="--",
            alpha=0.7,
            zorder=-1,
        )

        axs[2].plot(
            ys,
            u - l,
            color="C0",
            linestyle="--",
            alpha=0.7,
            zorder=-1,
        )

        axs[3].axhline(
            0.5, color="C0", linestyle="--", alpha=0.7, zorder=-1, label="classical"
        )

    for i, model in maybe_tqdm(enumerate(models)):
        ws = optimal_w(model, thetas, alpha=alpha)
        l, u = zip(*[fab_gaussian_ci(model, y, alpha=alpha) for y in ys])
        l = np.array(l)
        u = np.array(u)
        est = fab_gaussian_pointestimate(model, ys)

        axs[0].plot(ys, l, color=colors[i], alpha=0.7)
        axs[0].plot(ys, u, color=colors[i], alpha=0.7)
        axs[1].plot(ys, est, colors[i], alpha=0.7)
        axs[2].plot(ys, u - l, color=colors[i], alpha=0.7)
        axs[3].plot(thetas, ws, color=colors[i], alpha=0.7, label=model_labels[i])

    axs[0].set_title(r"Confidence region $\mathcal{C}_\alpha(y)$")
    axs[1].set_title(r"Posterior mean $\mathbb{E}[\theta | y]$")
    axs[2].set_title(r"Volume of $\mathcal{C}_\alpha(y)$")
    axs[3].set_title(r"Weight function $w(\theta)$")

    axs[0].set_xlabel("$y$")
    axs[1].set_xlabel("$y$")
    axs[2].set_xlabel("$y$")
    axs[3].set_xlabel(r"$\theta$")

    axs[0].set_ylabel(r"$\mathcal{C}_\alpha(y)$")
    axs[1].set_ylabel(r"$\mathbb{E}[\theta | y]$")
    axs[2].set_ylabel(r"$\mathrm{vol}(\mathcal{C}_\alpha(y))$")
    axs[3].set_ylabel(r"$w(\theta)$")

    if fig is not None:
        h, l = axs[-1].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=len(h), bbox_to_anchor=(0.5, 0))
        plt.tight_layout()
        fig.subplots_adjust(bottom=bottom_adjustment)
        return fig, axs
    return axs


def scatter_3d_simplex(
    cr: np.ndarray,
    ests: Optional[Sequence[np.ndarray]] = None,
    ax: Optional[plt.Axes] = None,
    color: Optional[str] = None,
    est_markers: Optional[Sequence[str]] = None,
    est_labels: Optional[Sequence[str]] = None,
    est_colors: Optional[Sequence[str]] = None,
    edgecolor: Optional[str] = None,
    label: Optional[str] = None,
    figsize: Optional[Tuple[float, float]] = None,
) -> Union[plt.Axes, Tuple[plt.Figure, plt.Axes]]:
    if ax is None:
        if figsize is None:
            figsize = (5, 5)
        fig, axs = plt.subplots(figsize=figsize)
    else:
        fig = None

    cr_c = simplex_to_cartesian(cr)
    ax.scatter(
        cr_c[:, 0],
        cr_c[:, 1],
        color=color,
        alpha=0.6,
        edgecolors=edgecolor,
        s=0.1,
        label=label,
    )

    if ests is not None:
        if est_markers is None:
            est_markers = ["." for _ in range(len(ests))]
        if est_colors is None:
            est_colors = [f"C{i}" for i in range(len(ests))]
        if est_labels is None:
            est_labels = [None] * len(ests)

        assert len(ests) == len(est_markers)
        assert len(ests) == len(est_labels)

        for i, est in enumerate(ests):
            est_c = simplex_to_cartesian(est)
            ax.scatter(
                est_c[:, 0],
                est_c[:, 1],
                c=est_colors[i],
                marker=est_markers[i],
                label=est_labels[i],
            )

    triangle = np.array([[0, 0], [1, 0], [0.5, np.sqrt(3) / 2], [0, 0]])
    ax.plot(triangle[:, 0], triangle[:, 1], "k-")
    ax.axis("equal")
    ax.axis("off")

    if fig is not None:
        return fig, ax
    return ax


def simplex_to_cartesian(points):
    if points.shape[-1] != 3:
        raise ValueError("Input should be an Nx3 array for 3D simplex.")

    # Standard equilateral triangle projection
    X = points[..., 1] + 0.5 * points[..., 2]
    Y = (np.sqrt(3) / 2) * points[..., 2]

    return np.column_stack((X, Y))
