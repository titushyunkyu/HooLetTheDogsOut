r"""
Side view: all points vs. moving points, seen from the radar's right side -
y_w (forward) across, z_w (up) vertically. Same options as plot_movers.py.

Needs plot_movers.py, plot_compensation.py and sessions.py in the same folder.

Usage (Windows, from the repo root):
  .\.venv\Scripts\python.exe .\test_compensate\plot_movers_side.py C18R01
  .\.venv\Scripts\python.exe .\test_compensate\plot_movers_side.py C18R01 --animate --trail 8
  ... --animate --save .\test_compensate\results\movers_side.mp4 --no-show
Static picture is saved as movers_side.png next to points_compensated.csv.
"""
from plot_movers import main

if __name__ == "__main__":
    main(view="side")