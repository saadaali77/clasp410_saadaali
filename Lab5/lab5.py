#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Nov 27 00:48:14 2026

@author: saadali
"""


import numpy as np
import matplotlib.pyplot as plt


# LAB 5: GROUNDWATER CONTAMINATION

# Constants
g = 9.81                   # Gravity (m/s^2)
seconds_day = 86400
days_year = 365.25

# Aquifer dimensions in km
length = 20
height = 10
dx = 0.25                  # Grid spacing (km)

# Contamination starting location from lab map
spill = (2.5, 7.5)

# Groundwater well along southern boundary
well_left = 7
well_right = 15

# Hydraulic conductivity values (m/s)
K_values = np.array([0.05, 0.10, 0.20])


# We use 1 to follow Darcy velocity from the lecture.
# Real pore-water speeds require measured porosity.
porosity = 1.0

# Euler time step in days
dt = 1.0

# Measured wells: [x (km), y (km), potential (m^2/s^2)]
wells = np.array([
    [0, 0, 967],
    [0, 3, 985],
    [0, 6, 1000],
    [0, 8, 990],
    [20, 1, 965],
    [20, 4, 995],
    [20, 9, 970]
])


# PART 1: CREATE THE GROUNDWATER POTENTIAL GRID

def side_values(y, stations, mode):
    """
    Calculate potential along a vertical boundary.

    Inputs:
        y: Northing grid (km)
        stations: Measured [y, potential] values
        mode: "hold" or "extrapolate"

    Output:
        vals: Potential along the boundary (m^2/s^2)
    """

    # Interpolate between measured wells
    vals = np.interp(
        y, stations[:, 0], stations[:, 1]
    )

    # Optional: extrapolate outside measured locations
    if mode == "extrapolate":

        slope_low = (
            (stations[1, 1] - stations[0, 1]) /
            (stations[1, 0] - stations[0, 0])
        )

        slope_high = (
            (stations[-1, 1] - stations[-2, 1]) /
            (stations[-1, 0] - stations[-2, 0])
        )

        low = y < stations[0, 0]
        high = y > stations[-1, 0]

        vals[low] = (
            stations[0, 1] +
            slope_low * (y[low] - stations[0, 0])
        )

        vals[high] = (
            stations[-1, 1] +
            slope_high * (y[high] - stations[-1, 0])
        )

    return vals


def create_grid(spacing, mode):
    """
    Create the aquifer grid and boundary conditions.

    Inputs:
        spacing: Grid spacing (km)
        mode: Boundary assumption

    Outputs:
        x, y: Grid coordinates (km)
        phi: Initial hydropotential grid (m^2/s^2)
    """

    x = np.arange(0, length + spacing/2, spacing)
    y = np.arange(0, height + spacing/2, spacing)

    # Starting guess for unknown interior potentials
    phi = np.full((len(y), len(x)), 980.0)  # Numerical starting guess only

    # Separate measurements on left and right edges
    left_wells = wells[wells[:, 0] == 0][:, 1:]
    right_wells = wells[wells[:, 0] == length][:, 1:]

    left = side_values(y, left_wells, mode)
    right = side_values(y, right_wells, mode)

    # Apply measured/interpolated edge values
    phi[:, 0] = left
    phi[:, -1] = right

    # No measurements are supplied across the top
    # and bottom edges. Assume linear interpolation.
    # These are modeling assumptions, not measurements.
    phi[0, :] = np.linspace(left[0], right[0], len(x))
    phi[-1, :] = np.linspace(left[-1], right[-1], len(x))

    return x, y, phi


def solve_potential(phi, tolerance=1e-6):
    """
    Solve the steady-state groundwater potential.

    Input:
        phi: Grid with fixed boundary values
        tolerance: Maximum allowed iteration change

    Outputs:
        current: Calculated potential grid
        step: Number of iterations used

    Uses the finite difference Laplace equation.
    """

    current = phi.copy()

    # Jacobi iteration: update interior points
    for step in range(40000):

        new = current.copy()

        new[1:-1, 1:-1] = (
            current[1:-1, :-2] +
            current[1:-1, 2:] +
            current[:-2, 1:-1] +
            current[2:, 1:-1]
        ) / 4

        error = np.max(abs(new - current))
        current = new

        # Stop when solution stops changing
        if error < tolerance:
            return current, step + 1

    raise RuntimeError("Potential solver did not converge")


# PART 2: INTERPOLATION AND EULER'S METHOD

def interpolate(grid, x, y, xp, yp):
    """
    Estimate a grid value between known grid points.

    Inputs:
        grid: 2D array of values
        x, y: Grid coordinates (km)
        xp, yp: Location to evaluate (km)

    Output:
        Interpolated value at (xp, yp)

    Uses bilinear interpolation from four neighbors.
    """

    i = np.clip(
        np.searchsorted(x, xp) - 1, 0, len(x) - 2
    )

    j = np.clip(
        np.searchsorted(y, yp) - 1, 0, len(y) - 2
    )

    a = (xp - x[i]) / (x[i+1] - x[i])
    b = (yp - y[j]) / (y[j+1] - y[j])

    value = (
        (1-a)*(1-b)*grid[j, i] +
        a*(1-b)*grid[j, i+1] +
        (1-a)*b*grid[j+1, i] +
        a*b*grid[j+1, i+1]
    )

    return value


def track_plume(phi, x, y, K, dt_days, porosity):
    """
    Track contamination using Euler's method.

    Inputs:
        phi: Hydropotential grid (m^2/s^2)
        x, y: Grid coordinates (km)
        K: Hydraulic conductivity (m/s)
        dt_days: Euler time step (days)
        porosity: Assumed porosity (dimensionless)

    Outputs:
        status: Whether the plume reaches the well
        travel_time: Travel time (years)
        path: Array of plume positions (km)
    """

    # Convert grid spacing to meters
    dx_m = (x[1] - x[0]) * 1000
    dy_m = (y[1] - y[0]) * 1000

    # Calculate spatial gradients of potential
    grad_y, grad_x = np.gradient(
        phi, dy_m, dx_m, edge_order=2
    )

    # Starting contamination position
    xp, yp = spill

    path = [(xp, yp)]
    days = 0.0

    # Tracks one advected particle, not a dispersing contaminant plume.
    # Allow at most 100 years of simulation
    max_steps = int(100 * days_year / dt_days)

    for step in range(max_steps):

        # Use Darcy's law to calculate velocities
        u = -K / (g*porosity) * interpolate(
            grad_x, x, y, xp, yp
        )

        v = -K / (g*porosity) * interpolate(
            grad_y, x, y, xp, yp
        )

        # Euler's method for new location
        x_new = xp + u * dt_days * seconds_day / 1000
        y_new = yp + v * dt_days * seconds_day / 1000

        # Check whether the plume crosses south edge
        if y_new <= 0:

            # Estimate exact crossing point within step
            fraction = yp / (yp - y_new)
            x_hit = xp + fraction*(x_new - xp)

            path.append((x_hit, 0))

            travel_time = (
                days + fraction*dt_days
            ) / days_year

            # Check if crossing is at municipal well
            if well_left <= x_hit <= well_right:
                status = "WELL REACHED"
            else:
                status = "SOUTH EDGE, NOT WELL"

            return status, travel_time, np.array(path)

        # Stop if plume leaves the map elsewhere
        if x_new < 0 or x_new > length or y_new > height:
            return "LEFT DOMAIN", days/days_year, np.array(path)

        # Update location and time
        xp = x_new
        yp = y_new

        path.append((xp, yp))
        days += dt_days

    return "NOT REACHED", np.nan, np.array(path)


# PART 3: VALIDATION TESTS

# Test 1: A linear potential field should satisfy
# Laplace's equation. Expected error is near zero.

x_test, y_test, test = create_grid(0.5, "hold")

X_test, Y_test = np.meshgrid(x_test, y_test)

exact = 1000 - 2*X_test + 3*Y_test

# Set exact boundary values
test[0, :] = exact[0, :]
test[-1, :] = exact[-1, :]
test[:, 0] = exact[:, 0]
test[:, -1] = exact[:, -1]

calculated, steps = solve_potential(test)

error = np.max(abs(calculated - exact))

print("Linear potential validation error:", error)

assert error < 0.01

print("Test 1 passed!")


# Independent Darcy + Euler validation using a known gradient.
# Here potential = 1000 - 2*x + 2*y (x,y in km).
# Groundwater moves southeast at equal x/y speeds and the
# particle should cross y=0 at x=10 km, inside the town well.
# Because velocity is constant, the exact travel time is known.


x_known = np.arange(0, length + dx/2, dx)
y_known = np.arange(0, height + dx/2, dx)
X_known, Y_known = np.meshgrid(x_known, y_known)
phi_known = 1000 - 2*X_known + 2*Y_known
K_known = 0.10
south_velocity = K_known * (2/1000) / (g * porosity)
exact_years = (spill[1]*1000) / (south_velocity * seconds_day * days_year)
status_known, numeric_years, known_path = track_plume(
    phi_known, x_known, y_known, K_known, dt, porosity
)
print("Analytical travel time (years):", exact_years)
print("Euler travel time (years):", numeric_years)
assert status_known == "WELL REACHED"
assert abs(known_path[-1, 0] - 10.0) < 0.001
assert np.isclose(numeric_years, exact_years, rtol=1e-4)
print("Independent Darcy/Euler validation passed!")


# PART 4: RUN THE GROUNDWATER MODEL

results = {}

# Test two treatments of unmeasured boundary areas
for mode in ["hold", "extrapolate"]:

    x, y, initial_phi = create_grid(dx, mode)

    # Solve the finite difference groundwater model
    phi, iterations = solve_potential(initial_phi)

    # Validation: Boundary measurements are preserved

    for wx, wy, measured in wells:

        value = interpolate(phi, x, y, wx, wy)

        assert np.isclose(value, measured)

    # Check finite difference equation residual
    residual = np.max(abs(
        4*phi[1:-1, 1:-1]
        - phi[1:-1, :-2]
        - phi[1:-1, 2:]
        - phi[:-2, 1:-1]
        - phi[2:, 1:-1]
    ))

    assert residual < 1e-4

    print("\nBoundary assumption:", mode)
    print("Potential solver iterations:", iterations)
    print("Maximum residual:", residual)
    print("Boundary validation passed!")

    # Test different hydraulic conductivities

    travel_times = []

    for K in K_values:

        status, years, path = track_plume(
            phi, x, y, K, dt, porosity
        )

        print(
            "K =", K,
            "Status =", status,
            "Travel time =", round(years, 2), "years"
        )

        if status == "WELL REACHED":
            travel_times.append(years)
        else:
            travel_times.append(np.nan)

    results[mode] = (phi, np.array(travel_times))


# PART 5: CHECK NUMERICAL ACCURACY

# Test Euler's time step by reducing it by half.
# Expected: nearly identical arrival times.

phi = results["hold"][0]

status1, time1, path1 = track_plume(
    phi, x, y, 0.10, 1.0, porosity
)

status2, time2, path2 = track_plume(
    phi, x, y, 0.10, 0.5, porosity
)

print("\nEuler time-step difference:", abs(time1 - time2))

assert status1 == status2 == "WELL REACHED"
assert abs(time1 - time2) < 0.1

# Test grid refinement by halving spacing.
# Expected: very similar travel time.

xf, yf, fine_start = create_grid(dx/2, "hold")
fine_phi, fine_steps = solve_potential(fine_start)

status_fine, time_fine, fine_path = track_plume(
    fine_phi, xf, yf, 0.10, dt, porosity
)

print("Grid refinement difference:", abs(time_fine - time1))

assert status_fine == "WELL REACHED"
assert abs(time_fine - time1) < 0.2

print("All validation tests passed!")


# Conservation diagnostic: divergence of the Darcy flux field.
# The source-free steady-state model should have near-zero
# divergence within the domain (excluding edge cells).

phi_hold = results["hold"][0]
grad_y, grad_x = np.gradient(phi_hold, dx*1000, dx*1000)
u_field = -0.10/g * grad_x
v_field = -0.10/g * grad_y
divergence = (np.gradient(u_field, dx*1000, axis=1)
              + np.gradient(v_field, dx*1000, axis=0))
max_divergence = np.max(np.abs(divergence[2:-2, 2:-2]))
print("Maximum interior flow divergence (1/s):", max_divergence)
assert np.isfinite(max_divergence)
assert max_divergence < 1e-7  # Loose diagnostic: gradient stencils differ from Laplace stencil

# Porosity is unknown. Show sensitivity at three illustrative
# values; only 1.0 is the previous Darcy-flux baseline.
porosity_values = [0.2, 0.3, 1.0]
porosity_results = []
for n in porosity_values:
    status, years, path = track_plume(
        phi_hold, x, y, 0.10, dt, n
    )
    porosity_results.append(years)
    print(f"Effective porosity {n:.1f}: {status}; {years:.3f} years")
assert np.all(np.isfinite(porosity_results))
assert porosity_results[0] < porosity_results[1] < porosity_results[2]

print("\nTravel time table (years, n=1 baseline):")
print("K (m/s)      Hold        Extrapolate")
for i, K in enumerate(K_values):
    print(f"{K:0.2f}          {results['hold'][1][i]:7.2f}     "
          f"{results['extrapolate'][1][i]:7.2f}")


# PART 6: FIGURE 1 — GROUNDWATER FLOW PATHS

plt.figure(figsize=(9, 5))

X, Y = np.meshgrid(x, y)

# Show hydropotential contours for hold scenario
contours = plt.contour(
    X, Y, results["hold"][0],
    levels=12,
    colors="gray",
    linewidths=0.8
)

plt.clabel(contours, fontsize=8, fmt="%.0f")

# Compare paths under two boundary assumptions
for mode, style, color in [
    ("hold", "-", "#0072B2"),
    ("extrapolate", "--", "#D55E00")
]:

    phi = results[mode][0]

    status, travel, path = track_plume(
        phi, x, y, 0.10, dt, porosity
    )

    plt.plot(
        path[:, 0],
        path[:, 1],
        linestyle=style,
        color=color,
        linewidth=2,
        label=f"{mode}: {travel:.1f} years"
    )

# Plot measured wells
plt.scatter(
    wells[:, 0], wells[:, 1],
    color="black",
    s=35,
    label="Measurement Wells",
    zorder=5
)

# Plot contamination source
plt.scatter(
    spill[0], spill[1],
    marker="*",
    s=150,
    color="#CC79A7",
    edgecolor="black",
    label="Contamination Source",
    zorder=6
)

# Plot municipal water supply
plt.plot(
    [well_left, well_right],
    [0, 0],
    color="#009E73",
    linewidth=5,
    label="Municipal Well"
)

plt.xlabel("Easting (km)")
plt.ylabel("Northing (km)")
plt.title("Groundwater Potential and Contamination Paths")

plt.xlim(0, length)
plt.ylim(-0.3, height)

plt.legend(fontsize=9)
plt.grid(alpha=0.2)
plt.tight_layout()
plt.savefig("lab5_figure1.png", dpi=200)
plt.show()


# PART 7: FIGURE 2 — UNCERTAINTY ANALYSIS

plt.figure(figsize=(8, 5))

plt.plot(
    K_values,
    results["hold"][1],
    marker="o",
    color="#0072B2",
    label="Hold Boundary Values"
)

plt.plot(
    K_values,
    results["extrapolate"][1],
    marker="s",
    linestyle="--",
    color="#D55E00",
    label="Extrapolate Boundary Values"
)

plt.xlabel("Hydraulic Conductivity (m/s)")
plt.ylabel("Travel Time to Municipal Well (years)")
plt.title("Groundwater Travel Time Uncertainty")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("lab5_figure2.png", dpi=200)
plt.show()


# PART 8: PRINT FINAL RESULTS

all_times = np.concatenate([
    results["hold"][1],
    results["extrapolate"][1]
])

print("\nFINAL LAB RESULTS")

print("Shortest modeled travel time:",
      round(np.nanmin(all_times), 2), "years")

print("Longest modeled travel time:",
      round(np.nanmax(all_times), 2), "years")
