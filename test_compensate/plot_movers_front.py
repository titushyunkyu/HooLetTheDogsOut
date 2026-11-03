r"""
Radar POV: all points vs. moving points, seen looking along the radar's starting
boresight - x_w (right) across, z_w (up) vertically. Same options as plot_movers.py.

Needs plot_movers.py, plot_compensation.py and sessions.py in the same folder.

Usage (Windows, from the repo root):
  .\.venv\Scripts\python.exe .\test_compensate\plot_movers_front.py C18R01
  .\.venv\Scripts\python.exe .\test_compensate\plot_movers_front.py C18R01 --animate --trail 8
  ... --animate --save .\test_compensate\results\movers_front.mp4 --no-show
Static picture is saved as movers_front.png next to points_compensated.csv.
"""
from plot_movers import main

if __name__ == "__main__":
    main(view="front")