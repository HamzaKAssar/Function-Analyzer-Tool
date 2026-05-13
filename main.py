"""
Advanced Function Analyzer Tool
================================
Main application entry point and GUI.
Author: Calculus Project
"""

import tkinter as tk
from tkinter import ttk, messagebox, filedialog, scrolledtext
import sympy as sp
import numpy as np

from calculus_engine import (
    parse_function, compute_limit, compute_derivative,
    compute_concavity, compute_extrema,
    compute_indefinite_integral, compute_definite_integral,
    apply_transformation
)
from plotter import PlotManager

# ── Theme colours ──────────────────────────────────────────────────────────
DARK = {
    'bg':       '#1E1E2E',
    'panel':    '#2A2A3E',
    'accent':   '#7C3AED',
    'btn_fg':   '#FFFFFF',
    'text':     '#CDD6F4',
    'entry_bg': '#313244',
    'border':   '#45475A',
}
LIGHT = {
    'bg':       '#F5F5F5',
    'panel':    '#FFFFFF',
    'accent':   '#6D28D9',
    'btn_fg':   '#FFFFFF',
    'text':     '#1E1B4B',
    'entry_bg': '#EDE9FE',
    'border':   '#C4B5FD',
}

BUTTON_COLORS = [
    '#7C3AED', '#2563EB', '#059669', '#D97706',
    '#DC2626', '#0891B2', '#7C3AED', '#BE185D', '#374151',
]


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Advanced Function Analyzer Tool")
        self.geometry("1300x800")
        self.minsize(1100, 700)
        self.dark_mode = True
        self.theme = DARK
        self._current_expr = None

        self._build_ui()
        self._apply_theme()

    # ── UI construction ────────────────────────────────────────────────────

    def _build_ui(self):
        # ── Top bar ──────────────────────────────────────────────────────
        self.top_bar = tk.Frame(self, height=56)
        self.top_bar.pack(fill='x', side='top')

        tk.Label(self.top_bar, text="📐  Advanced Function Analyzer",
                 font=("Segoe UI", 16, "bold")).pack(side='left', padx=18, pady=10)

        self.dark_btn = tk.Button(self.top_bar, text="☀ Light Mode",
                                  command=self._toggle_theme, relief='flat',
                                  padx=10, pady=4, cursor='hand2')
        self.dark_btn.pack(side='right', padx=12, pady=10)

        save_btn = tk.Button(self.top_bar, text="💾 Save Graph",
                             command=self._save_graph, relief='flat',
                             padx=10, pady=4, cursor='hand2',
                             bg='#059669', fg='white')
        save_btn.pack(side='right', padx=4, pady=10)

        export_btn = tk.Button(self.top_bar, text="📄 Export Results",
                               command=self._export_results, relief='flat',
                               padx=10, pady=4, cursor='hand2',
                               bg='#2563EB', fg='white')
        export_btn.pack(side='right', padx=4, pady=10)

        # ── Main paned window (left controls | centre graph | right output)
        pane = tk.PanedWindow(self, orient='horizontal', sashwidth=5)
        pane.pack(fill='both', expand=True)

        # Left panel
        self.left = tk.Frame(pane, width=230)
        pane.add(self.left, minsize=200)

        # Centre notebook (tabs)
        self.centre = tk.Frame(pane)
        pane.add(self.centre, minsize=500)

        # Right panel
        self.right = tk.Frame(pane, width=320)
        pane.add(self.right, minsize=260)

        self._build_left()
        self._build_centre()
        self._build_right()

    # ── LEFT panel ─────────────────────────────────────────────────────────

    def _build_left(self):
        p = self.left

        tk.Label(p, text="f(x) =", font=("Segoe UI", 11, "bold")).pack(pady=(14, 2))
        self.func_entry = tk.Entry(p, font=("Consolas", 12), width=22)
        self.func_entry.insert(0, "x**2 - 4")
        self.func_entry.pack(padx=10, pady=(0, 8))
        self.func_entry.bind("<Return>", lambda e: self._plot_original())

        # Example functions dropdown
        tk.Label(p, text="Quick examples:", font=("Segoe UI", 9)).pack()
        self.example_var = tk.StringVar(value="Choose…")
        examples = ["x**2 - 4", "sin(x)", "exp(x)", "log(x)", "x**3 - 3*x",
                    "1/(1+exp(-x))", "sin(x)/x", "x**4 - 8*x**2"]
        ex_menu = ttk.Combobox(p, textvariable=self.example_var,
                                values=examples, width=20, state='readonly')
        ex_menu.pack(padx=10, pady=(2, 10))
        ex_menu.bind("<<ComboboxSelected>>", self._load_example)

        # x-range
        range_frame = tk.LabelFrame(p, text="x Range", padx=6, pady=4)
        range_frame.pack(fill='x', padx=10, pady=4)
        rf = range_frame
        tk.Label(rf, text="x min:").grid(row=0, column=0, sticky='w')
        self.x_min = tk.Entry(rf, width=7)
        self.x_min.insert(0, "-10")
        self.x_min.grid(row=0, column=1)
        tk.Label(rf, text="x max:").grid(row=1, column=0, sticky='w')
        self.x_max = tk.Entry(rf, width=7)
        self.x_max.insert(0, "10")
        self.x_max.grid(row=1, column=1)

        # Buttons
        btn_labels = [
            ("📈 Plot Function",       self._plot_original),
            ("🔍 Compute Limit",       self._show_limit_dialog),
            ("f′  First Derivative",   self._first_derivative),
            ("f″  Second Derivative",  self._second_derivative),
            ("∂ⁿ  Higher Derivative",  self._show_nth_dialog),
            ("⭐ Max / Min Points",    self._extrema),
            ("↔ Transformations",     self._show_transform_tab),
            ("∫  Integration",        self._show_integral_dialog),
            ("🗑  Clear / Reset",      self._clear_all),
        ]

        btn_frame = tk.Frame(p)
        btn_frame.pack(fill='x', padx=8, pady=6)

        self.buttons = []
        for i, (label, cmd) in enumerate(btn_labels):
            b = tk.Button(btn_frame, text=label, command=cmd,
                          bg=BUTTON_COLORS[i % len(BUTTON_COLORS)],
                          fg='white', font=("Segoe UI", 9, "bold"),
                          relief='flat', padx=4, pady=6,
                          cursor='hand2', width=22)
            b.pack(fill='x', pady=2)
            b.bind("<Enter>", lambda e, btn=b: btn.config(relief='groove'))
            b.bind("<Leave>", lambda e, btn=b: btn.config(relief='flat'))
            self.buttons.append(b)

    # ── CENTRE notebook ────────────────────────────────────────────────────

    def _build_centre(self):
        self.notebook = ttk.Notebook(self.centre)
        self.notebook.pack(fill='both', expand=True)

        # Tab 1: Graph
        self.graph_tab = tk.Frame(self.notebook)
        self.notebook.add(self.graph_tab, text="  📊 Graph  ")
        self.plot_mgr = PlotManager(self.graph_tab, dark_mode=self.dark_mode)

        # Tab 2: Transformations
        self.trans_tab = tk.Frame(self.notebook)
        self.notebook.add(self.trans_tab, text="  ↔ Transformations  ")
        self._build_transform_tab()

    def _build_transform_tab(self):
        t = self.trans_tab
        ctrl = tk.Frame(t)
        ctrl.pack(fill='x', padx=10, pady=6)

        sliders_info = [
            ("Vertical Shift",     'v_shift',   -10, 10),
            ("Horizontal Shift",   'h_shift',   -10, 10),
            ("Vertical Scale",     'v_scale',     0,  5),
            ("Horizontal Scale",   'h_scale',   0.1,  5),
        ]
        self.slider_vars = {}
        for row, (label, key, lo, hi) in enumerate(sliders_info):
            tk.Label(ctrl, text=label, font=("Segoe UI", 9, "bold"), width=18,
                     anchor='w').grid(row=row, column=0, padx=4, pady=3, sticky='w')
            var = tk.DoubleVar(value=0 if 'shift' in key else 1)
            self.slider_vars[key] = var
            s = tk.Scale(ctrl, from_=lo, to=hi, resolution=0.1,
                         orient='horizontal', variable=var, length=260,
                         command=lambda _v, k=key: self._live_transform())
            s.grid(row=row, column=1, padx=4)
            val_lbl = tk.Label(ctrl, textvariable=var, width=5)
            val_lbl.grid(row=row, column=2)

        self.trans_plot_frame = tk.Frame(t)
        self.trans_plot_frame.pack(fill='both', expand=True)
        self.trans_plot_mgr = PlotManager(self.trans_plot_frame, dark_mode=self.dark_mode)

    # ── RIGHT panel (output) ───────────────────────────────────────────────

    def _build_right(self):
        tk.Label(self.right, text="📋  Results & Explanation",
                 font=("Segoe UI", 11, "bold")).pack(pady=(12, 4))

        self.output_box = scrolledtext.ScrolledText(
            self.right, wrap='word', font=("Consolas", 10),
            state='disabled', relief='flat', padx=8, pady=8)
        self.output_box.pack(fill='both', expand=True, padx=6, pady=(0, 8))

        # Tag colours
        self.output_box.tag_config('title',  font=("Segoe UI", 11, "bold"),  foreground='#A78BFA')
        self.output_box.tag_config('step',   font=("Consolas", 10),          foreground='#93C5FD')
        self.output_box.tag_config('result', font=("Consolas", 10, "bold"),  foreground='#6EE7B7')
        self.output_box.tag_config('error',  font=("Segoe UI", 10),          foreground='#F87171')
        self.output_box.tag_config('info',   font=("Segoe UI", 9, "italic"), foreground='#D1D5DB')

    # ── Theme ──────────────────────────────────────────────────────────────

    def _apply_theme(self):
        th = self.theme
        self.config(bg=th['bg'])
        for w in (self.top_bar, self.left, self.right, self.centre):
            w.config(bg=th['bg'])
        self.top_bar.config(bg=th['panel'])
        self.dark_btn.config(bg=th['accent'], fg=th['btn_fg'])
        self.func_entry.config(bg=th['entry_bg'], fg=th['text'],
                               insertbackground=th['text'])
        self.output_box.config(bg=th['panel'], fg=th['text'])

    def _toggle_theme(self):
        self.dark_mode = not self.dark_mode
        self.theme = DARK if self.dark_mode else LIGHT
        self.dark_btn.config(text="☀ Light Mode" if self.dark_mode else "🌙 Dark Mode")
        self._apply_theme()
        self.plot_mgr.toggle_dark(self.dark_mode)
        self.trans_plot_mgr.toggle_dark(self.dark_mode)

    # ── Output helpers ─────────────────────────────────────────────────────

    def _write(self, text, tag='step'):
        self.output_box.config(state='normal')
        self.output_box.insert('end', text + '\n', tag)
        self.output_box.see('end')
        self.output_box.config(state='disabled')

    def _clear_output(self):
        self.output_box.config(state='normal')
        self.output_box.delete('1.0', 'end')
        self.output_box.config(state='disabled')

    def _write_steps(self, title, steps, result_line=None):
        self._clear_output()
        self._write(f"\n{'─'*38}", 'info')
        self._write(f"  {title}", 'title')
        self._write(f"{'─'*38}\n", 'info')
        for s in steps:
            self._write(s, 'step')
        if result_line:
            self._write(f"\n✅  {result_line}", 'result')

    # ── Parse helper ───────────────────────────────────────────────────────

    def _get_expr(self):
        raw = self.func_entry.get().strip()
        if not raw:
            messagebox.showerror("Input Error", "Please enter a function first.")
            return None
        expr, err = parse_function(raw)
        if err:
            messagebox.showerror("Parse Error", err)
            return None
        self._current_expr = expr
        return expr

    def _get_range(self):
        try:
            return float(self.x_min.get()), float(self.x_max.get())
        except ValueError:
            return -10.0, 10.0

    # ── Button actions ─────────────────────────────────────────────────────

    def _load_example(self, _event=None):
        self.func_entry.delete(0, 'end')
        self.func_entry.insert(0, self.example_var.get())

    def _plot_original(self, animate=False):
        expr = self._get_expr()
        if expr is None:
            return
        xmin, xmax = self._get_range()
        try:
            self.plot_mgr.plot_function(expr, label='f(x)',
                                        x_min=xmin, x_max=xmax, animate=animate)
            self.notebook.select(0)
            self._write_steps(
                "Plot: f(x)",
                [f"f(x) = {expr}",
                 f"Domain displayed: [{xmin}, {xmax}]",
                 "Graph plotted successfully."],
            )
        except Exception as e:
            messagebox.showerror("Plot Error", str(e))

    def _first_derivative(self):
        expr = self._get_expr()
        if expr is None:
            return
        deriv, steps, err = compute_derivative(expr, 1)
        if err:
            messagebox.showerror("Derivative Error", err)
            return
        xmin, xmax = self._get_range()
        self.plot_mgr.plot_derivative(expr, deriv, order=1, x_min=xmin, x_max=xmax)
        self.notebook.select(0)
        self._write_steps("First Derivative f′(x)", steps,
                          result_line=f"f′(x) = {deriv}")

    def _second_derivative(self):
        expr = self._get_expr()
        if expr is None:
            return
        deriv, steps, err = compute_derivative(expr, 2)
        if err:
            messagebox.showerror("Derivative Error", err)
            return
        xmin, xmax = self._get_range()
        self.plot_mgr.plot_derivative(expr, deriv, order=2, x_min=xmin, x_max=xmax)
        self.notebook.select(0)
        res = compute_concavity(expr)
        all_steps = steps + [''] + res['steps']
        self._write_steps("Second Derivative & Concavity", all_steps,
                          result_line=f"f″(x) = {deriv}")

    def _show_nth_dialog(self):
        dlg = tk.Toplevel(self)
        dlg.title("Higher Order Derivative")
        dlg.geometry("320x140")
        dlg.config(bg=self.theme['bg'])
        dlg.grab_set()

        tk.Label(dlg, text="Derivative order (n):", bg=self.theme['bg'],
                 fg=self.theme['text'], font=("Segoe UI", 10)).pack(pady=10)
        n_entry = tk.Entry(dlg, font=("Consolas", 11), width=8)
        n_entry.insert(0, "3")
        n_entry.pack()

        def ok():
            try:
                n = int(n_entry.get())
                if n < 1:
                    raise ValueError
            except ValueError:
                messagebox.showerror("Input Error", "Enter a positive integer.")
                return
            dlg.destroy()
            expr = self._get_expr()
            if expr is None:
                return
            deriv, steps, err = compute_derivative(expr, n)
            if err:
                messagebox.showerror("Error", err)
                return
            xmin, xmax = self._get_range()
            self.plot_mgr.plot_derivative(expr, deriv, order=n,
                                          x_min=xmin, x_max=xmax)
            self.notebook.select(0)
            ordinal = {1:"1st",2:"2nd",3:"3rd"}.get(n,f"{n}th")
            self._write_steps(f"{ordinal} Derivative", steps,
                              result_line=f"f^({n})(x) = {deriv}")

        tk.Button(dlg, text="Compute", command=ok,
                  bg=BUTTON_COLORS[0], fg='white',
                  font=("Segoe UI", 10, "bold"), relief='flat',
                  padx=12, pady=4, cursor='hand2').pack(pady=10)

    def _extrema(self):
        expr = self._get_expr()
        if expr is None:
            return
        res = compute_extrema(expr)
        if res['error']:
            messagebox.showerror("Error", res['error'])
            return
        xmin, xmax = self._get_range()
        self.plot_mgr.plot_extrema(expr, res['maxima'], res['minima'],
                                   res['saddle'], x_min=xmin, x_max=xmax)
        self.notebook.select(0)
        self._write_steps("Max / Min Critical Points", res['steps'])

    def _show_limit_dialog(self):
        dlg = tk.Toplevel(self)
        dlg.title("Compute Limit")
        dlg.geometry("340x170")
        dlg.config(bg=self.theme['bg'])
        dlg.grab_set()

        tk.Label(dlg, text="Limit point (e.g. 0, oo, -oo):",
                 bg=self.theme['bg'], fg=self.theme['text'],
                 font=("Segoe UI", 10)).pack(pady=10)
        pt_entry = tk.Entry(dlg, font=("Consolas", 11), width=14)
        pt_entry.insert(0, "0")
        pt_entry.pack()

        def ok():
            pt = pt_entry.get().strip()
            dlg.destroy()
            expr = self._get_expr()
            if expr is None:
                return
            res = compute_limit(expr, pt)
            if res['error']:
                messagebox.showerror("Limit Error", res['error'])
                return
            self._write_steps(f"Limit as x → {pt}", res['steps'],
                              result_line=f"lim f(x) = {res['limit']}")
            # Also plot the function with a vertical marker
            xmin, xmax = self._get_range()
            self.plot_mgr.plot_function(expr, x_min=xmin, x_max=xmax)
            try:
                pv = float(sp.sympify(pt).evalf())
                self.plot_mgr.ax.axvline(pv, color='#F59E0B',
                                         linestyle='--', linewidth=1.5,
                                         label=f'x = {pt}')
                self.plot_mgr.canvas.draw()
            except Exception:
                pass
            self.notebook.select(0)

        tk.Button(dlg, text="Compute", command=ok,
                  bg=BUTTON_COLORS[1], fg='white',
                  font=("Segoe UI", 10, "bold"), relief='flat',
                  padx=12, pady=4, cursor='hand2').pack(pady=12)

    def _show_integral_dialog(self):
        dlg = tk.Toplevel(self)
        dlg.title("Integration")
        dlg.geometry("360x240")
        dlg.config(bg=self.theme['bg'])
        dlg.grab_set()

        tk.Label(dlg, text="Choose integration type:",
                 bg=self.theme['bg'], fg=self.theme['text'],
                 font=("Segoe UI", 10, "bold")).pack(pady=8)

        itype = tk.StringVar(value='indefinite')
        tk.Radiobutton(dlg, text="Indefinite  ∫f(x)dx",
                       variable=itype, value='indefinite',
                       bg=self.theme['bg'], fg=self.theme['text'],
                       selectcolor=self.theme['panel']).pack(anchor='w', padx=20)
        tk.Radiobutton(dlg, text="Definite  ∫ₐᵇ f(x)dx",
                       variable=itype, value='definite',
                       bg=self.theme['bg'], fg=self.theme['text'],
                       selectcolor=self.theme['panel']).pack(anchor='w', padx=20)

        bounds_frame = tk.Frame(dlg, bg=self.theme['bg'])
        bounds_frame.pack(pady=6)
        tk.Label(bounds_frame, text="a =", bg=self.theme['bg'],
                 fg=self.theme['text']).grid(row=0, column=0)
        a_entry = tk.Entry(bounds_frame, width=6)
        a_entry.insert(0, "0")
        a_entry.grid(row=0, column=1, padx=4)
        tk.Label(bounds_frame, text="b =", bg=self.theme['bg'],
                 fg=self.theme['text']).grid(row=0, column=2)
        b_entry = tk.Entry(bounds_frame, width=6)
        b_entry.insert(0, "3")
        b_entry.grid(row=0, column=3, padx=4)

        def ok():
            dlg.destroy()
            expr = self._get_expr()
            if expr is None:
                return
            xmin, xmax = self._get_range()
            if itype.get() == 'indefinite':
                anti, steps, err = compute_indefinite_integral(expr)
                if err:
                    messagebox.showerror("Integration Error", err)
                    return
                self._write_steps("Indefinite Integral", steps,
                                  result_line=f"∫f(x)dx = {anti} + C")
                self.plot_mgr.plot_function(expr, x_min=xmin, x_max=xmax)
                self.notebook.select(0)
            else:
                res = compute_definite_integral(expr, a_entry.get(), b_entry.get())
                if res['error']:
                    messagebox.showerror("Integration Error", res['error'])
                    return
                self._write_steps("Definite Integral", res['steps'],
                                  result_line=f"∫f(x)dx = {res['value']}")
                self.plot_mgr.plot_integral(expr, res['a'], res['b'],
                                            x_min=xmin, x_max=xmax)
                self.notebook.select(0)

        tk.Button(dlg, text="Compute", command=ok,
                  bg=BUTTON_COLORS[6], fg='white',
                  font=("Segoe UI", 10, "bold"), relief='flat',
                  padx=12, pady=4, cursor='hand2').pack(pady=10)

    def _show_transform_tab(self):
        """Switch to Transformations tab and refresh plot."""
        self.notebook.select(1)
        self._live_transform()

    def _live_transform(self, *_args):
        expr = self._get_expr()
        if expr is None:
            return
        vs = self.slider_vars['v_shift'].get()
        hs = self.slider_vars['h_shift'].get()
        vsc = self.slider_vars['v_scale'].get()
        hsc = self.slider_vars['h_scale'].get()
        try:
            trans, desc, err = apply_transformation(expr, vs, hs, vsc, hsc)
            if err:
                self._write(f"Transform error: {err}", 'error')
                return
            xmin, xmax = self._get_range()
            self.trans_plot_mgr.plot_transformations(
                expr, trans, trans_label=desc,
                x_min=xmin, x_max=xmax)
            self._write_steps(
                "Transformation",
                [f"Original:    f(x) = {expr}",
                 f"Transformed: g(x) = {trans}",
                 f"Effect: {desc}",
                 "",
                 "Mathematical explanation:",
                 "  g(x) = v_scale·f(h_scale·(x − h_shift)) + v_shift",
                 f"  v_shift={vs},  h_shift={hs},",
                 f"  v_scale={vsc},  h_scale={hsc}"],
            )
        except Exception as e:
            self._write(f"Error: {e}", 'error')

    def _clear_all(self):
        self.func_entry.delete(0, 'end')
        self.func_entry.insert(0, "x**2 - 4")
        self._clear_output()
        self.plot_mgr.clear()
        self.trans_plot_mgr.clear()
        for v in self.slider_vars.values():
            v.set(0)
        self.slider_vars['v_scale'].set(1)
        self.slider_vars['h_scale'].set(1)

    # ── Save / Export ──────────────────────────────────────────────────────

    def _save_graph(self):
        path = filedialog.asksaveasfilename(
            defaultextension='.png',
            filetypes=[("PNG Image", "*.png"), ("PDF", "*.pdf"), ("SVG", "*.svg")],
            title="Save Graph As",
        )
        if path:
            try:
                tab = self.notebook.index(self.notebook.select())
                mgr = self.trans_plot_mgr if tab == 1 else self.plot_mgr
                mgr.save_figure(path)
                messagebox.showinfo("Saved", f"Graph saved to:\n{path}")
            except Exception as e:
                messagebox.showerror("Save Error", str(e))

    def _export_results(self):
        path = filedialog.asksaveasfilename(
            defaultextension='.txt',
            filetypes=[("Text file", "*.txt"), ("All files", "*.*")],
            title="Export Results",
        )
        if path:
            try:
                content = self.output_box.get('1.0', 'end')
                with open(path, 'w', encoding='utf-8') as f:
                    f.write("Advanced Function Analyzer – Exported Results\n")
                    f.write("=" * 50 + "\n\n")
                    f.write(content)
                messagebox.showinfo("Exported", f"Results saved to:\n{path}")
            except Exception as e:
                messagebox.showerror("Export Error", str(e))


if __name__ == '__main__':
    app = App()
    app.mainloop()
