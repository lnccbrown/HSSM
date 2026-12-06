"""HSSM design-system theme for the plots.

The shared values come from ``_design_tokens``, which HSSMSpine generates from
the design-system tokens (``tokens.json`` in hssm_design_system) and vendors
here; regenerate and sync it there rather than editing it. Plots sit on white
(``PAPER``) in every theme: the prediction is the dark top layer in
``PREDICTED`` and the observed data the light layer beneath it in ``OBSERVED``.
"""

from __future__ import annotations

import copy
import functools
import inspect
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, ParamSpec, TypeVar, cast

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.text import Text

from . import _design_tokens

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from matplotlib.typing import RcKeyType

P = ParamSpec("P")
R = TypeVar("R")

PAPER = _design_tokens.PAPER
INK = _design_tokens.PAPER_INK
MUTED = _design_tokens.MUTED
RULE = _design_tokens.RULE

PREDICTED = _design_tokens.PLOT_PREDICTED
OBSERVED = _design_tokens.PLOT_OBSERVED
LINE_WIDTH = _design_tokens.PLOT_LINE_WIDTH

# Opacity of the observed-data fill, the light layer under the prediction.
OBSERVED_FILL_ALPHA = 0.3

# A copy, so a caller changing it cannot change the vendored module's dict.
MPL_RC = cast("dict[RcKeyType, Any]", copy.deepcopy(_design_tokens.MPL_RC))


@contextmanager
def plot_style() -> Iterator[None]:
    """Apply the HSSM theme to the figures created inside the block.

    A style context, not a global change: figures made after the block keep
    the caller's style.
    """
    with mpl.rc_context(MPL_RC):
        yield


def pin_style(fig: Figure) -> None:
    """Fix the theme's font and tick colours on a figure made in `plot_style`.

    Matplotlib resolves the font family and creates tick labels when it draws,
    which in a notebook happens after the style context has ended. Call this
    inside the context, once the figure is drawn into.
    """
    font = FontProperties().get_name()
    for axes in fig.axes:
        # Later ticks copy their style from the first one, made here.
        axes.xaxis.get_major_ticks()
        axes.yaxis.get_major_ticks()
    for text in fig.findobj(Text):
        text.set_fontfamily(font)


def _figures(result: object) -> list[Figure]:
    """Return the figures behind a plotting function's return value."""
    if isinstance(result, (list, tuple)):
        return [fig for item in result for fig in _figures(item)]
    figure = getattr(result, "figure", None)  # an Axes or a seaborn grid
    return [figure] if isinstance(figure, Figure) else []


def themed(func: Callable[P, R]) -> Callable[P, R]:
    """Draw `func`'s figures in the HSSM theme.

    Figures the call creates get the full theme, which stays after the call.
    When the caller passes an `ax`, the call draws in the caller's style.
    """
    signature = inspect.signature(func)

    @functools.wraps(func)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        if _callers_ax(signature, args, kwargs) is not None:
            return func(*args, **kwargs)
        existing = set(plt.get_fignums())
        with plot_style():
            result = func(*args, **kwargs)
            new = {
                id(fig): fig for fig in _figures(result) if _made_after(fig, existing)
            }
            for fig in new.values():
                pin_style(fig)
        return result

    return wrapper


def _callers_ax(
    signature: inspect.Signature, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> Any:
    """Return the `ax` a call passes, by name, position or in `**kwargs`."""
    if "ax" in kwargs:
        return kwargs["ax"]
    try:
        bound = signature.bind_partial(*args, **kwargs).arguments
    except TypeError:
        return None
    return bound.get("ax")


def _made_after(fig: Figure, existing: set[int]) -> bool:
    """Whether pyplot made `fig` after it held the figures numbered `existing`."""
    number = getattr(fig, "number", None)  # set by pyplot only
    return number is not None and number not in existing
