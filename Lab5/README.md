# CLIMATE 410 — Lab 5: Groundwater Contamination

## Overview
This lab uses Python to model groundwater flow and estimate how long dioxane contamination could take to reach a municipal water supply. The model uses finite differences, Darcy's law, and Euler's method to calculate groundwater potential and track contamination movement.

## Required Libraries
- NumPy
- Matplotlib

## Code Organization
**lab5.py** — Contains the complete model, including:
- Creating a 2D groundwater grid using measured well potentials.
- Solving the groundwater potential using finite differences.
- Calculating groundwater velocities using Darcy's law.
- Tracking a contamination particle using Euler's method.
- Testing different hydraulic conductivities, boundary conditions, and porosity values.
- Performing numerical validation tests and generating figures.

## How to Run
1. Download `lab5.py`.
2. Open the file in Spyder or another Python environment.
3. Make sure NumPy and Matplotlib are installed.
4. Run the entire script.
5. The program prints numerical results and saves two figures:
   - `lab5_figure1.png`: Groundwater potential and contamination paths.
   - `lab5_figure2.png`: Travel time uncertainty.

## Validation
The code includes tests comparing numerical results with known analytical solutions, checking finite-difference residuals and conservation of mass, and testing smaller time steps and finer grid spacing.

## Main Results
With an assumed porosity of 1.0, modeled travel times ranged from **7.02 to 54.50 years**, depending on hydraulic conductivity and boundary conditions. Additional porosity tests showed that travel times could be shorter.

## Limitations
The model tracks a single contamination particle rather than a spreading plume. It also relies on assumed boundary conditions and does not include pumping or dispersion. Therefore, the results are preliminary estimates, not reliable well-closure deadlines.
