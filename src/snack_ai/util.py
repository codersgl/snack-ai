from typing import TYPE_CHECKING, Optional

import matplotlib.pyplot as plt
from IPython import display

if TYPE_CHECKING:
    from snack_ai.config import PlotConfig

plt.ion()


def plot(
    scores: list[float],
    mean_scores: list[float],
    config: Optional["PlotConfig"] = None,
):
    """Plot training progress.

    Args:
        scores: List of scores per game.
        mean_scores: List of mean scores.
        config: PlotConfig for customization.
    """
    if config is None:
        config = PlotConfig()

    if config.update_display:
        display.clear_output(wait=True)
        display.display(plt.gcf())

    plt.clf()
    plt.title(config.title)
    plt.xlabel(config.xlabel)
    plt.ylabel(config.ylabel)
    plt.plot(scores)
    plt.plot(mean_scores)
    plt.ylim(ymin=0)
    plt.text(len(scores) - 1, scores[-1], str(scores[-1]))
    plt.text(len(mean_scores) - 1, mean_scores[-1], str(mean_scores[-1]))
    plt.show(block=False)
    plt.pause(config.pause_time)


# Default config instance for backward compatibility
_default_config = None


def get_default_config() -> "PlotConfig":
    """Get or create default plot config."""
    global _default_config
    if _default_config is None:
        from snack_ai.config import PlotConfig

        _default_config = PlotConfig()
    return _default_config


def plot_default(scores: list[float], mean_scores: list[float]):
    """Plot with default config (backward compatible)."""
    plot(scores, mean_scores, get_default_config())
