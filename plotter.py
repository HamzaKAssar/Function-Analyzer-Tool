"""
plotter.py
==========
All Matplotlib graph plotting logic lives here.
The PlotManager class owns a Figure and embeds it in a Tkinter canvas.
"""

import numpy as np
import matplotlib
matplotlib.use('TkAgg')   # use the Tkinter-compatible backend
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
import sympy as sp

from calculus_engine import safe_lambdify

# ── colour palette that matches the dark/light GUI theme ──────────────────
PALETTE = {
    'original':     '#4FC3F7',   # sky blue
    'derivative':   '#FF8A65',   # orange
    'integral':     '#A5D6A7',   # green
    'transformed':  '#CE93D8',   # purple
    'max':          '#F44336',   # red
    'min':          '#66BB6A',   # green
    'inflection':   '#FFF176',   # yellow
    'area_fill':    '#80DEEA',   # cyan (semi-transparent)
}

DARK_BG   = '#1E1E2E'
DARK_AX   = '#2A2A3E'
TEXT_COL  = '#CDD6F4'


class PlotManager:
    """
    Manages a single Matplotlib Figure embedded inside a Tkinter parent widget.
    Call the various plot_* methods to update the figure.
    """

    def __init__(self, parent_frame, dark_mode: bool = True):
        self.dark_mode = dark_mode
        self.fig, self.ax = plt.subplots(figsize=(8, 5))
        self._style_figure()

        # Embed figure in Tkinter
        self.canvas = FigureCanvasTkAgg(self.fig, master=parent_frame)
        self.canvas_widget = self.canvas.get_tk_widget()
        self.canvas_widget.pack(fill='both', expand=True)

        # Navigation toolbar (zoom, pan, save)
        self.toolbar = NavigationToolbar2Tk(self.canvas, parent_frame)
        self.toolbar.update()

    # ── private helpers ────────────────────────────────────────────────────

    def _style_figure(self):
        """Apply dark or light styling to the current figure/axes."""
        if self.dark_mode:
            self.fig.patch.set_facecolor(DARK_BG)
            self.ax.set_facecolor(DARK_AX)
            self.ax.tick_params(colors=TEXT_COL)
            self.ax.xaxis.label.set_color(TEXT_COL)
            self.ax.yaxis.label.set_color(TEXT_COL)
            self.ax.title.set_color(TEXT_COL)
            for spine in self.ax.spines.values():
                spine.set_edgecolor('#555577')
            self.ax.grid(color='#3A3A5E', linestyle='--', linewidth=0.6, alpha=0.7)
        else:
            self.fig.patch.set_facecolor('#F5F5F5')
            self.ax.set_facecolor('#FFFFFF')
            self.ax.grid(color='#CCCCCC', linestyle='--', linewidth=0.6)

    def _get_x_range(self, x_min=-10, x_max=10, points=800):
        return np.linspace(x_min, x_max, points)

    def clear(self):
        """Clear axes and re-style."""
        self.ax.cla()
        self._style_figure()
        self.canvas.draw()

    def _finish(self, title='', xlabel='x', ylabel='y'):
        """Add legend, labels, title and refresh canvas."""
        self.ax.set_xlabel(xlabel, fontsize=11)
        self.ax.set_ylabel(ylabel, fontsize=11)
        self.ax.set_title(title, fontsize=13, fontweight='bold',
                          color=TEXT_COL if self.dark_mode else '#222222')
        self.ax.axhline(0, color='#888899', linewidth=0.8)
        self.ax.axvline(0, color='#888899', linewidth=0.8)
        handles, labels = self.ax.get_legend_handles_labels()
        if handles:
            self.ax.legend(
                handles, labels,
                facecolor=DARK_AX if self.dark_mode else '#EEEEEE',
                edgecolor='#555577',
                labelcolor=TEXT_COL if self.dark_mode else '#333333',
                fontsize=9,
            )
        self.canvas.draw()

    def toggle_dark(self, dark: bool):
        self.dark_mode = dark
        self._style_figure()
        self.canvas.draw()

    def save_figure(self, path: str):
        """Save the current figure to a file (PNG/PDF/SVG etc.)."""
        self.fig.savefig(path, dpi=150, bbox_inches='tight',
                         facecolor=self.fig.get_facecolor())

    # ── public plot methods ────────────────────────────────────────────────

    def plot_function(self, expr, label='f(x)', x_min=-10, x_max=10,
                      color=None, clear_first=True, animate=False):
        """Plot a single SymPy expression."""
        if clear_first:
            self.clear()
        color = color or PALETTE['original']
        xs = self._get_x_range(x_min, x_max)
        ys, err = safe_lambdify(expr, xs)
        if err:
            raise ValueError(err)

        if animate:
            # Simple draw animation by plotting segment-by-segment
            line, = self.ax.plot([], [], color=color, linewidth=2, label=label)
            for i in range(10, len(xs) + 1, len(xs) // 40 + 1):
                line.set_data(xs[:i], ys[:i])
                self.canvas.draw()
                self.fig.canvas.flush_events()
        else:
            self.ax.plot(xs, ys, color=color, linewidth=2.2, label=label)

        sym_str = sp.latex(expr)
        self._finish(title=f'Graph of $f(x) = {sym_str}$')

    def plot_derivative(self, expr, deriv_expr, order=1, x_min=-10, x_max=10):
        """Plot original function and its nth derivative together."""
        self.clear()
        xs = self._get_x_range(x_min, x_max)

        ys, _ = safe_lambdify(expr, xs)
        self.ax.plot(xs, ys, color=PALETTE['original'], linewidth=2,
                     label="f(x) – Original", linestyle='--')

        yd, _ = safe_lambdify(deriv_expr, xs)
        ordinal = {1: "1st", 2: "2nd", 3: "3rd"}.get(order, f"{order}th")
        self.ax.plot(xs, yd, color=PALETTE['derivative'], linewidth=2.2,
                     label=f"f {''.join([chr(8242)]*min(order,3))} (x) – {ordinal} Derivative")

        self._finish(title=f'{ordinal} Derivative Analysis')

    def plot_extrema(self, expr, maxima, minima, saddle, x_min=-10, x_max=10):
        """Plot function with max/min/saddle points marked."""
        self.clear()
        xs = self._get_x_range(x_min, x_max)
        ys, _ = safe_lambdify(expr, xs)
        self.ax.plot(xs, ys, color=PALETTE['original'], linewidth=2.2, label='f(x)')

        for (cx, cy) in maxima:
            try:
                fx, fy = float(cx.evalf()), float(cy.evalf())
                self.ax.plot(fx, fy, 'v', color=PALETTE['max'],
                             markersize=11, zorder=5)
                self.ax.annotate(f'Max\n({fx:.3g}, {fy:.3g})',
                                 xy=(fx, fy), xytext=(fx + 0.4, fy + 0.4),
                                 color=PALETTE['max'], fontsize=8,
                                 arrowprops=dict(arrowstyle='->', color=PALETTE['max']))
            except Exception:
                pass

        for (cx, cy) in minima:
            try:
                fx, fy = float(cx.evalf()), float(cy.evalf())
                self.ax.plot(fx, fy, '^', color=PALETTE['min'],
                             markersize=11, zorder=5)
                self.ax.annotate(f'Min\n({fx:.3g}, {fy:.3g})',
                                 xy=(fx, fy), xytext=(fx + 0.4, fy - 0.6),
                                 color=PALETTE['min'], fontsize=8,
                                 arrowprops=dict(arrowstyle='->', color=PALETTE['min']))
            except Exception:
                pass

        # Legend patches
        patches = [mpatches.Patch(color=PALETTE['original'], label='f(x)')]
        if maxima:
            patches.append(mpatches.Patch(color=PALETTE['max'], label='Local Maximum'))
        if minima:
            patches.append(mpatches.Patch(color=PALETTE['min'], label='Local Minimum'))
        self.ax.legend(handles=patches,
                       facecolor=DARK_AX if self.dark_mode else '#EEE',
                       edgecolor='#555577',
                       labelcolor=TEXT_COL if self.dark_mode else '#333')
        self._finish(title='Critical Points – Max / Min Detection')

    def plot_integral(self, expr, a, b, x_min=-10, x_max=10):
        """Plot function with shaded area under the curve between a and b."""
        self.clear()
        xs = self._get_x_range(x_min, x_max)
        ys, _ = safe_lambdify(expr, xs)
        self.ax.plot(xs, ys, color=PALETTE['original'], linewidth=2.2, label='f(x)')

        # Shade area
        try:
            fa, fb = float(a.evalf()), float(b.evalf())
            xs_fill = np.linspace(fa, fb, 400)
            ys_fill, _ = safe_lambdify(expr, xs_fill)
            self.ax.fill_between(xs_fill, ys_fill, alpha=0.35,
                                 color=PALETTE['area_fill'], label=f'Area [{fa:.3g}, {fb:.3g}]')
            self.ax.axvline(fa, color=PALETTE['area_fill'], linestyle=':', linewidth=1.5)
            self.ax.axvline(fb, color=PALETTE['area_fill'], linestyle=':', linewidth=1.5)
        except Exception:
            pass

        self._finish(title='Definite Integral – Area Under the Curve')

    def plot_transformations(self, original_expr, transformed_expr,
                             trans_label='g(x)', x_min=-10, x_max=10):
        """Plot original and transformed functions side by side."""
        self.clear()
        xs = self._get_x_range(x_min, x_max)

        yo, _ = safe_lambdify(original_expr, xs)
        self.ax.plot(xs, yo, color=PALETTE['original'], linewidth=2,
                     linestyle='--', label='f(x) – Original')

        yt, _ = safe_lambdify(transformed_expr, xs)
        self.ax.plot(xs, yt, color=PALETTE['transformed'], linewidth=2.5,
                     label=f'g(x) – {trans_label}')

        self._finish(title='Function Transformation')

    def plot_concavity(self, expr, second_deriv_expr, inflection_pts, x_min=-10, x_max=10):
        """Plot function highlighting inflection points."""
        self.clear()
        xs = self._get_x_range(x_min, x_max)

        ys, _ = safe_lambdify(expr, xs)
        self.ax.plot(xs, ys, color=PALETTE['original'], linewidth=2.2, label='f(x)')

        y2, _ = safe_lambdify(second_deriv_expr, xs)
        self.ax.plot(xs, y2, color=PALETTE['derivative'], linewidth=1.5,
                     linestyle=':', label="f''(x)")

        for (ix, iy) in inflection_pts:
            try:
                fx, fy = float(ix.evalf()), float(iy.evalf())
                self.ax.plot(fx, fy, 'D', color=PALETTE['inflection'],
                             markersize=9, zorder=5)
                self.ax.annotate(f'Inflection\n({fx:.3g}, {fy:.3g})',
                                 xy=(fx, fy), xytext=(fx + 0.5, fy + 0.5),
                                 color=PALETTE['inflection'], fontsize=8,
                                 arrowprops=dict(arrowstyle='->', color=PALETTE['inflection']))
            except Exception:
                pass

        self._finish(title='Concavity & Inflection Points')
