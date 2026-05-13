# Advanced Function Analyzer Tool

## Project Report

### Introduction
The **Advanced Function Analyzer Tool** is a Python desktop application built for Calculus coursework. It allows students to explore core calculus concepts interactively through a modern GUI, including limits, derivatives, integration, and function transformations.

### Mathematical Background
| Feature | Concept |
|---|---|
| Limits | lim_{x→a} f(x) = L |
| First Derivative | f'(x) = d/dx f(x) – instantaneous rate of change |
| Second Derivative | f''(x) – concavity and inflection points |
| Critical Points | f'(x)=0; second derivative test for max/min |
| Integration | ∫f(x)dx – area under the curve |
| Transformations | g(x) = c·f(b(x−h))+k |

### Implementation
- **`calculus_engine.py`** – All SymPy symbolic math (parse, limit, derivatives, integrals, extrema, transformations)
- **`plotter.py`** – Matplotlib `FigureCanvasTkAgg` embedded in Tkinter; `PlotManager` class owns the figure
- **`main.py`** – `App(tk.Tk)` main window; builds all GUI panels, buttons, dialogs, and connects them to the engine

### Features Implemented
- ✅ Function input with validation and quick examples
- ✅ Limits (left/right/two-sided) with step-by-step output
- ✅ First, second, and nth-order derivatives plotted
- ✅ Concavity analysis and inflection point detection
- ✅ Max/Min detection with graph markers
- ✅ Indefinite and definite integration with area shading
- ✅ Function transformations with live sliders
- ✅ Dark/Light mode toggle
- ✅ Save graph (PNG/PDF/SVG)
- ✅ Export results to text file
- ✅ Error handling dialogs

### Conclusion
The tool successfully demonstrates all required Calculus 1 concepts in an interactive, visual environment, making abstract mathematical ideas tangible for students.

---

## Installation & Running

### Step 1 – Install Python 3.10+
Download from https://python.org and make sure to check **"Add Python to PATH"**.

### Step 2 – Install dependencies
Open a terminal in the project folder and run:
```
pip install -r requirements.txt
```

Or install individually:
```
pip install sympy numpy matplotlib scipy Pillow
```

### Step 3 – Run the application
```
python main.py
```

---

## File Structure
```
Calc 1 project/
├── main.py             ← Launch this file
├── calculus_engine.py  ← All symbolic math (SymPy)
├── plotter.py          ← Graph plotting (Matplotlib)
├── requirements.txt    ← pip dependencies
└── README.md           ← This file
```

---

## How to Use

| Button | What it does |
|---|---|
| Plot Function | Draws f(x) on the graph |
| Compute Limit | Opens dialog → enter point → shows L/R limits |
| First Derivative | Plots f(x) and f'(x) side by side |
| Second Derivative | Plots f''(x) and concavity analysis |
| Higher Derivative | Opens dialog → enter n → plots nth derivative |
| Max/Min Points | Marks local maxima ▼ and minima ▲ on graph |
| Transformations | Goes to Transformations tab with live sliders |
| Integration | Opens dialog → choose indefinite or definite |
| Clear / Reset | Resets everything |

**Quick Examples:** Use the dropdown to load pre-written functions instantly.

**Saving graphs:** Click "💾 Save Graph" → choose PNG, PDF or SVG.

**Exporting results:** Click "📄 Export Results" → saves the right panel text.
