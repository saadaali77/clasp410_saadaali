CLIMATE 410 — Final Project: Seasonal Lake Temperature.
This repository contains a complete student lab handout, a worked answer key, and a one-file Python implementation. All five required tasks use the same parameters in the handout, key, and code. 

Files
- lake_temperature_finalproject.py — runnable Euler lake model, validations, and Figures 1–7.
- FinalProject_LabAssignment.pdf— complete student assignment and parameters.
- FinalProject_AnswerKey.pdf — worked solutions and reproducible plots.

Run
1. Install Python, NumPy and Matplotlib.
2. Run python lake_temperature_finalproject.py from this folder (or click Run in Spyder).
3. The program prints all numerical results and opens the figures. By default it does not save image files.

Methods and validation
The 0D lake heat-balance ODE is integrated using forward Euler. Checks compare Euler with the exact constant-forcing solution, exact periodic half-range/lag, time-step refinement, equilibrium preservation and yearly convergence. The model uses five 365-day years, a daily step for seasonal runs, and illustrative rather than calibrated parameters.
