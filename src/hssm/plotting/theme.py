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
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ParamSpec, TypeVar, cast

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib._pylab_helpers import Gcf
from matplotlib.colors import LinearSegmentedColormap, to_hex
from matplotlib.font_manager import FontProperties, fontManager
from matplotlib.text import Text

from . import _design_tokens

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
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

WAVE = _design_tokens.WAVE
# The wave from its darkest stop to plot-observed, the lightest that still
# reads as a line on white (3.2:1, at 1.5 pt or more).
LINE_WAVE = WAVE[: WAVE.index(OBSERVED) + 1]

# Font family names matplotlib reads from the ``font.<name>`` rc lists.
_GENERIC_FAMILIES = ("serif", "sans-serif", "cursive", "fantasy", "monospace")

# A copy, so a caller changing it cannot change the vendored module's dict.
MPL_RC = cast("dict[RcKeyType, Any]", copy.deepcopy(_design_tokens.MPL_RC))


@contextmanager
def plot_style() -> Iterator[None]:
    """Draw the figures created inside the block in the HSSM theme.

    Use it around plots HSSM does not theme itself, such as ArviZ's::

        with hssm.plotting.plot_style():
            azp.plot_trace_dist(idata)

    A style context, not a global change: figures made before or after the
    block keep the caller's style. The figures made inside it keep the theme
    when they are drawn later, as a notebook does after the cell.
    """
    enclosing = _MADE.get()
    made: list[Figure] = []
    token = _MADE.set(made)
    # Pyplot calls the hooks on each figure it makes, so a figure closed in the
    # block is pinned too.
    hooks = list(dict.fromkeys([*mpl.rcParams["figure.hooks"], _RECORD_HOOK]))
    try:
        with mpl.rc_context({**MPL_RC, "figure.hooks": hooks}):
            try:
                yield
            finally:
                # Also on an error, so a figure made before it keeps the theme.
                for fig in made:
                    pin_style(fig)
    finally:
        _MADE.reset(token)
        # An enclosing block pins them again at its end, for what is drawn
        # into them in between.
        if enclosing is not None:
            enclosing.extend(made)


# The figures pyplot made inside the innermost `plot_style` block.
_MADE: ContextVar[list[Figure] | None] = ContextVar("hssm_style_figures", default=None)


def _record_figure(fig: Figure) -> None:
    """Note a figure made in a `plot_style` block; a ``figure.hooks`` entry."""
    made = _MADE.get()
    if made is not None:
        made.append(fig)


_RECORD_HOOK = f"{__name__}:{_record_figure.__name__}"


def pin_style(fig: Figure) -> None:
    """Fix the theme's font and tick colours on a figure made in `plot_style`.

    Matplotlib resolves the font family and creates tick labels when it draws,
    which in a notebook happens after the style context has ended. Call this
    inside the context, once the figure is drawn into. Texts given a font
    family of their own keep it.
    """
    family = list(mpl.rcParams["font.family"])
    fonts = _installed_fonts(family)
    for axes in fig.axes:
        # Later ticks copy their style from the first one, made here.
        axes.xaxis.get_major_ticks()
        axes.yaxis.get_major_ticks()
    for text in fig.findobj(Text):
        if text.get_fontfamily() == family:
            text.set_fontfamily(fonts)


def _installed_fonts(family: list[str]) -> list[str]:
    """Return the installed fonts `family` names, in order.

    The whole list, so a glyph the first font lacks falls back to the next.
    """
    names = [
        font
        for name in family
        for font in (
            mpl.rcParams[cast("RcKeyType", f"font.{name}")]
            if name in _GENERIC_FAMILIES
            else [name]
        )
    ]
    installed = {font.name for font in fontManager.ttflist}
    fonts = [name for name in dict.fromkeys(names) if name in installed]
    return fonts or [FontProperties().get_name()]


@dataclass(frozen=True)
class _ThemedCall:
    """What a themed call needs to give a caller's figure back its style."""

    callers_rc: dict[RcKeyType, Any]
    existing: frozenset[Figure]


_CALL: ContextVar[_ThemedCall | None] = ContextVar("hssm_themed_call", default=None)


def themed(func: Callable[P, R]) -> Callable[P, R]:
    """Draw the decorated plot function's figures in the HSSM theme.

    Figures the call creates get the full theme, which stays after the call.
    Its renderers, decorated with `targets_axes`, draw in the caller's style
    when they draw into a figure that was open before the call.
    """

    @functools.wraps(func)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        existing = _pyplot_figures()
        callers_rc = {key: mpl.rcParams[key] for key in MPL_RC}
        token = _CALL.set(_ThemedCall(callers_rc, existing))
        try:
            with plot_style():
                return func(*args, **kwargs)
        finally:
            _CALL.reset(token)

    return wrapper


def targets_axes(func: Callable[P, R]) -> Callable[P, R]:
    """Draw into a caller's figure in the caller's style.

    For renderers that draw into their `ax` argument, else into `plt.gca()`.
    Inside a `themed` call, when those axes belong to a figure that was open
    before the call, the renderer draws with the caller's settings for every
    key the theme sets. Outside a themed call it changes nothing.
    """

    @functools.wraps(func)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        call = _CALL.get()
        if call is None:
            return func(*args, **kwargs)
        ax = kwargs.get("ax")
        if ax is None and plt.get_fignums():
            ax = current_axes()  # what the renderer will draw into
        figure = getattr(ax, "figure", None)
        if figure is None or _made_after(figure, call.existing):
            return func(*args, **kwargs)
        with mpl.rc_context(call.callers_rc):
            return func(*args, **kwargs)

    return wrapper


def current_axes() -> Axes:
    """Return `plt.gca()`, making axes in a caller's figure in the caller's style.

    Inside a `themed` call, axes added to a figure that was open before the
    call take the caller's settings, so a caller's empty figure gets the
    caller's background as well as the caller's text colors.
    """
    call = _CALL.get()
    if call is None or not plt.get_fignums():
        return plt.gca()
    if _made_after(plt.gcf(), call.existing):
        return plt.gca()
    with mpl.rc_context(call.callers_rc):
        return plt.gca()


def _pyplot_figures() -> frozenset[Figure]:
    """Return the figures pyplot holds open."""
    return frozenset(manager.canvas.figure for manager in Gcf.get_all_fig_managers())


def _made_after(fig: Figure, existing: frozenset[Figure]) -> bool:
    """Whether `fig` is a pyplot figure opened since pyplot held `existing`.

    Figures, not their numbers: a figure made under a closed one's number is new.
    """
    return fig not in existing and fig in _pyplot_figures()


def wave_colors(n: int, stops: Sequence[str] = WAVE) -> list[str]:
    """Return `n` colours spread evenly along `stops`, dark to light.

    For ordered categories, such as quantiles. Pass `LINE_WAVE` for lines.
    """
    if n == 1 or len(stops) == 1:
        return [stops[0]] * n
    cmap = LinearSegmentedColormap.from_list("hssm-wave", list(stops))
    return [to_hex(cmap(x)) for x in np.linspace(0, 1, n)]
