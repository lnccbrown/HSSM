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


def themed(*facets: str) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Draw the decorated function's figures in the HSSM theme.

    Figures the call creates get the full theme, which stays after the call.
    It draws in the caller's style instead when it draws into the caller's
    figure: when it is passed an `ax`, or when none of the arguments named in
    `facets` is set and a pyplot figure is open, as the function then draws
    into `plt.gca()`.
    """

    def decorate(func: Callable[P, R]) -> Callable[P, R]:
        signature = inspect.signature(func)

        @functools.wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            if _draws_into_callers_figure(signature, args, kwargs, facets):
                return func(*args, **kwargs)
            return _themed_call(func, *args, **kwargs)

        return wrapper

    return decorate


def _themed_call(func: Callable[P, R], *args: P.args, **kwargs: P.kwargs) -> R:
    """Call `func` in the theme and pin the figures it makes."""
    existing = set(plt.get_fignums())
    with plot_style():
        result = func(*args, **kwargs)
        new = {id(fig): fig for fig in _figures(result) if _made_after(fig, existing)}
        for fig in new.values():
            pin_style(fig)
    return result


def _draws_into_callers_figure(
    signature: inspect.Signature,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    facets: tuple[str, ...],
) -> bool:
    """Whether a call draws into a figure the caller made (see `themed`)."""
    bound: dict[str, Any]
    try:
        bound = dict(signature.bind_partial(*args, **kwargs).arguments)
    except TypeError:
        bound = dict(kwargs)
    for name, parameter in signature.parameters.items():
        if parameter.kind is inspect.Parameter.VAR_KEYWORD:
            bound = {**bound.pop(name, {}), **bound}
    if bound.get("ax") is not None:
        return True
    unfaceted = bool(facets) and all(bound.get(name) is None for name in facets)
    return unfaceted and bool(plt.get_fignums())


def _made_after(fig: Figure, existing: set[int]) -> bool:
    """Whether pyplot made `fig` after it held the figures numbered `existing`."""
    number = getattr(fig, "number", None)  # set by pyplot only
    return number is not None and number not in existing
