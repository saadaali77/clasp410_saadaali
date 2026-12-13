"""CLIMATE 410 | Final Project: Seasonal Lake Temperature.

One self-contained, reproducible Python script implementing the FIVE tasks in
FinalProject_Assignment_Document, plus an optional two-week warm-air spell.
Run: python lake_temperature_finalproject.py
Figures are DISPLAYED, not saved by default. To save figures for an answer key:
    python lake_temperature_finalproject.py --save-figures
Requires: numpy, matplotlib. No external files or data.
"""

import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# Physical parameters and assignment conditions (defined once)
RHO = 1000.0                 # Water density, kg/m^3
C = 4186.0                   # Water heat capacity, J/(kg K)
SECONDS_DAY = 86400.0
YEAR_DAYS = 365.0
AIR_MEAN = 13.0               # Seasonal mean air temperature, C
AIR_AMPLITUDE = 9.0           # Seasonal air amplitude, C
Q_MEAN = 60.0                 # Mean external heating, W/m^2
Q_AMPLITUDE = 30.0            # Seasonal heating amplitude, W/m^2
PEAK_DAY = 172.0             # Day maximum solar and air seasonal forcing
K_BASE = 18.0                # Air-water exchange, W/(m^2 K)
DEPTHS = (5.0, 10.0, 20.0)   # Lake depths, m
N_YEARS = 5
DT_DAYS = 1.0
START_TEMP = 13.0
K_TESTS = (12.0, 18.0, 26.0)
WARMING = 2.0                # Task 5 increase in average air temperature, C
# Optional extension parameters
SPELL_START = 205.0
SPELL_LENGTH = 14.0
SPELL_DELTA = 5.0
RECOVERY_THRESHOLD = 0.1

COLORS = ('#0072B2', '#D55E00', '#009E73')
STYLES = ('-', '--', '-.')
plt.rcParams.update({'font.size': 11, 'axes.titlesize': 13,
                     'axes.labelsize': 11, 'legend.fontsize': 9})


def forcing(t_day, constant=False, air_shift=0.0, warm_spell=False):
    """Get air temperature and net heating at a specified time.

    Inputs: t_day (elapsed days); constant (disable seasonal cycle);
        air_shift (C added to mean air temperature); warm_spell (optional
        +5 C during days 205–219 of final year only).
    Outputs: (T_air in C, Q in W/m^2).
    """
    angle = 2*np.pi*(t_day - PEAK_DAY)/YEAR_DAYS
    air = AIR_MEAN + air_shift
    heat = Q_MEAN
    if not constant:
        air += AIR_AMPLITUDE*np.cos(angle)
        heat += Q_AMPLITUDE*np.cos(angle)
    final_start = (N_YEARS-1)*YEAR_DAYS
    if warm_spell and (final_start + SPELL_START <= t_day <
                       final_start + SPELL_START + SPELL_LENGTH):
        air += SPELL_DELTA
    return air, heat


def euler_lake(depth, k=K_BASE, dt_days=DT_DAYS, n_years=N_YEARS,
               initial=START_TEMP, constant=False, air_shift=0.0,
               warm_spell=False, total_days=None):
    """Solve ρ c h dT/dt = Q(t) - k[T - T_air(t)] by forward Euler.

    Inputs: depth (m), k (W/m^2/K), dt_days (days), n_years,
        initial (C), constant (constant forcing switch), air_shift (C),
        warm_spell (optional pulse), total_days (override duration).
    Outputs: times (elapsed days) and temperatures (C), both arrays.
    """
    if depth <= 0 or k <= 0 or dt_days <= 0:
        raise ValueError('Depth, exchange coefficient and dt must be positive')
    duration = n_years*YEAR_DAYS if total_days is None else total_days
    n = int(round(duration/dt_days))
    if not np.isclose(n*dt_days, duration):
        raise ValueError('dt_days must divide the simulated duration')
    t = np.arange(n+1, dtype=float)*dt_days
    T = np.zeros(n+1)
    T[0] = initial
    heat_capacity = RHO*C*depth  # J/(m^2 K)
    dt_seconds = dt_days*SECONDS_DAY
    for i in range(n):
        air, Q = forcing(t[i], constant=constant, air_shift=air_shift,
                         warm_spell=warm_spell)
        dTdt = (Q - k*(T[i]-air))/heat_capacity
        T[i+1] = T[i] + dt_seconds*dTdt
    return t, T


def constant_analytic(times, depth, k=K_BASE, initial=START_TEMP,
                      air_mean=AIR_MEAN):
    """Exact constant-forcing T(t) (C) at times (days) for given depth (m).

    Inputs: times in days, depth in m, k in W/(m^2 K), initial in C,
        air_mean in C. Output: analytical temperature array in C.
    """
    Teq = air_mean + Q_MEAN/k
    tau = RHO*C*depth/(k*SECONDS_DAY)
    return Teq + (initial-Teq)*np.exp(-np.asarray(times)/tau)


def periodic_analytic(days, depth, k=K_BASE, air_shift=0.0):
    """Exact steady-year cosine response of the linear lake model.

    Inputs: days of year (days), depth (m), k (W/(m^2 K)),
        air_shift (C). Outputs: seasonal T array (C), half-range (C),
        lag (days), time constant (days).
    """
    omega = 2*np.pi/YEAR_DAYS
    tau = RHO*C*depth/(k*SECONDS_DAY)
    amplitude_eq = AIR_AMPLITUDE + Q_AMPLITUDE/k
    amplitude = amplitude_eq/np.sqrt(1+(omega*tau)**2)
    lag = np.arctan(omega*tau)/omega
    mean = AIR_MEAN + air_shift + Q_MEAN/k
    exact = mean + amplitude*np.cos(omega*(np.asarray(days)-PEAK_DAY-lag))
    return exact, amplitude, lag, tau


def fifth_year(times, temperatures, n_years=N_YEARS):
    """Return day-of-year values and temperatures for the last full year.

    Inputs: time and temperature arrays, number of years.
    Outputs: (days in [0,365), temperature in C), arrays.
    """
    start = (n_years-1)*YEAR_DAYS
    mask = (times >= start) & (times < n_years*YEAR_DAYS)
    return times[mask]-start, temperatures[mask]


def metrics(days, temperatures):
    """Summarize seasonal temperatures.

    Inputs: day-of-year and temperatures arrays.
    Outputs: dict of mean/min/max/range/half_range (C), peak_day/lag (days).
    """
    minimum = float(np.min(temperatures))
    maximum = float(np.max(temperatures))
    peak_day = float(days[np.argmax(temperatures)])
    return dict(mean=float(np.mean(temperatures)), minimum=minimum,
                maximum=maximum, range=maximum-minimum,
                half_range=(maximum-minimum)/2,
                peak_day=peak_day, lag=(peak_day-PEAK_DAY)%YEAR_DAYS)


def show_plot(name, save=False, output_dir=Path('.')):
    """Display a finished figure; optionally save PNG only if explicitly requested.

    Inputs: name (filename stem), save (bool), output_dir (Path). No output.
    """
    plt.tight_layout()
    if save:
        output_dir.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_dir/(name+'.png'), dpi=220, bbox_inches='tight')
    else:
        plt.show()
    plt.close()


def task1_validation(save=False, output_dir=Path('.')):
    """Task 1: verify Euler vs exact solution and illustrate time-step error.

    Inputs: optional save flag and output path. Output: dict of max errors.
    """
    initial = 5.0
    depth = 10.0
    steps = (5.0, 1.0, 0.25)
    errors = {}
    plt.figure(figsize=(9, 5.5))
    dense_t = np.linspace(0, 180, 500)
    plt.plot(dense_t, constant_analytic(dense_t, depth, initial=initial),
             color='black', lw=2.2, label='Analytical solution')
    for dt, color, style in zip(steps, COLORS, STYLES):
        times, values = euler_lake(depth, dt_days=dt, initial=initial,
                                   constant=True, total_days=365.0)
        exact = constant_analytic(times, depth, initial=initial)
        errors[dt] = float(np.max(np.abs(values-exact)))
        visible = times <= 180
        plt.plot(times[visible], values[visible], color=color, ls=style,
                 lw=1.7, label=f'Euler, Δt = {dt:g} days')
    assert errors[5.0] > errors[1.0] > errors[0.25]
    assert errors[0.25] < 0.05
    # Independently check equilibrium and preservation of an exact equilibrium.
    Teq = AIR_MEAN + Q_MEAN/K_BASE
    for h in DEPTHS:
        _, arr = euler_lake(h, initial=Teq, constant=True, total_days=365)
        assert np.allclose(arr, Teq, atol=1e-10)
    # Independently check the net energy budget for one Euler step.
    _, one = euler_lake(depth, initial=initial, constant=True, total_days=1)
    expected_flux = Q_MEAN - K_BASE*(initial-AIR_MEAN)
    actual_flux = (one[1]-one[0])*(RHO*C*depth)/SECONDS_DAY
    assert np.isclose(actual_flux, expected_flux, atol=1e-9)
    plt.xlim(0, 180)
    plt.xlabel('Elapsed time (days)')
    plt.ylabel('Lake temperature (°C)')
    plt.title('Figure 1. Euler versus analytical constant-forcing solution')
    plt.grid(alpha=.25)
    plt.legend()
    show_plot('figure1_validation', save, output_dir)
    print('\nTASK 1 — ANALYTICAL VALIDATION')
    print(f'Equilibrium T = {Teq:.4f} °C')
    for dt, error in errors.items():
        print(f'Δt = {dt:g} days: max absolute error = {error:.5f} °C')
    print('Constant equilibrium and energy-budget tests passed.')
    return errors


def task2_and_3(save=False, output_dir=Path('.')):
    """Tasks 2–3: seasonal depth simulations and analytical amplitude/lag checks.

    Inputs: optional save flag/path. Outputs: metrics dict keyed by depth.
    """
    results = {}
    plt.figure(figsize=(9, 5.5))
    for h, color, style in zip(DEPTHS, COLORS, STYLES):
        t, T = euler_lake(h)
        days, last = fifth_year(t, T)
        results[h] = metrics(days, last)
        analytical, A, lag, tau = periodic_analytic(days, h)
        results[h].update(analytic_half_range=A, analytic_lag=lag, tau=tau)
        results[h]['max_exact_curve_error'] = float(np.max(np.abs(last-analytical)))
        # Check final year matches preceding year to within 0.05 C.
        last_year_end = T[-1]
        previous_year_end = T[-1-int(YEAR_DAYS/DT_DAYS)]
        drift = float(abs(last_year_end-previous_year_end))
        results[h]['annual_drift'] = drift
        assert drift < 0.05, f'Nonperiodic simulation at depth {h}: drift {drift}'
        assert results[h]['max_exact_curve_error'] < 0.2
        plt.plot(days, last, color=color, ls=style, lw=2, label=f'{h:g} m lake')
    forcing_days = np.arange(365)
    air = AIR_MEAN + AIR_AMPLITUDE*np.cos(2*np.pi*(forcing_days-PEAK_DAY)/YEAR_DAYS)
    plt.plot(forcing_days, air, color='gray', ls=':', label='Air temperature')
    plt.axvline(PEAK_DAY, color='black', lw=1, ls=':', label='Heating peak (day 172)')
    plt.xlabel('Day of year (days)')
    plt.ylabel('Temperature (°C)')
    plt.title('Figure 2. Seasonal lake temperature by depth')
    plt.legend(ncol=2)
    plt.grid(alpha=.25)
    show_plot('figure2_seasonal_depth', save, output_dir)

    depths = np.array(DEPTHS)
    half_ranges = np.array([results[h]['half_range'] for h in DEPTHS])
    exact_half = np.array([results[h]['analytic_half_range'] for h in DEPTHS])
    euler_lags = np.array([results[h]['lag'] for h in DEPTHS])
    exact_lags = np.array([results[h]['analytic_lag'] for h in DEPTHS])
    assert np.all(np.diff(half_ranges) < 0)
    assert np.all(np.diff(euler_lags) > 0)
    assert np.max(np.abs(half_ranges-exact_half)) < 0.1
    assert np.max(np.abs(euler_lags-exact_lags)) < 2

    plt.figure(figsize=(7.8, 4.9))
    plt.plot(depths, half_ranges, 'o-', color=COLORS[0], lw=2,
             label='Euler (last year)')
    plt.plot(depths, exact_half, 's--', color=COLORS[1], lw=1.8,
             label='Analytical seasonal response')
    plt.xlabel('Well-mixed depth (m)')
    plt.ylabel('Seasonal half-range (°C)')
    plt.title('Figure 3. Seasonal amplitude: Euler versus exact')
    plt.xticks(depths)
    plt.legend()
    plt.grid(alpha=.25)
    show_plot('figure3_amplitude', save, output_dir)

    plt.figure(figsize=(7.8, 4.9))
    plt.plot(depths, euler_lags, 'o-', color=COLORS[0], lw=2, label='Euler (day resolution)')
    plt.plot(depths, exact_lags, 's--', color=COLORS[1], lw=1.8,
             label='Analytical peak lag')
    plt.xlabel('Well-mixed depth (m)')
    plt.ylabel('Peak lag after day 172 (days)')
    plt.title('Figure 4. Seasonal lag: Euler versus exact')
    plt.xticks(depths)
    plt.legend()
    plt.grid(alpha=.25)
    show_plot('figure4_lag', save, output_dir)

    # Test time-step refinement on the 10m seasonal case.
    coarse_t, coarse_T = euler_lake(10.0)
    fine_t, fine_T = euler_lake(10.0, dt_days=0.5)
    _, coarse_last = fifth_year(coarse_t, coarse_T)
    _, fine_last = fifth_year(fine_t, fine_T)
    refinement = float(np.max(np.abs(coarse_last-fine_last[::2])))
    assert refinement < 0.1
    print('\nTASKS 2 & 3 — SEASONAL DEPTH / EXACT CHECK')
    print('Depth  Mean  Min  Max  Half-range  Peak day  Euler lag  Exact half-range  Exact lag  Annual drift')
    for h in DEPTHS:
        a = results[h]
        print(f"{h:>5.0f} {a['mean']:>6.2f} {a['minimum']:>6.2f} {a['maximum']:>6.2f} "
              f"{a['half_range']:>10.2f} {a['peak_day']:>9.0f} {a['lag']:>10.0f} "
              f"{a['analytic_half_range']:>16.3f} {a['analytic_lag']:>10.2f} {a['annual_drift']:>13.5f}")
    print(f'10 m seasonal daily/half-day max difference: {refinement:.5f} °C')
    print('Analytical half-range, lag, periodic-drift tests passed.')
    return results


def task4_exchange(save=False, output_dir=Path('.')):
    """Task 4: vary exchange coefficient at fixed 10 m depth.

    Inputs: optional save flag/path. Outputs: dict of seasonal metrics by k.
    """
    result = {}
    plt.figure(figsize=(9, 5.5))
    for k, color, style in zip(K_TESTS, COLORS, STYLES):
        t, T = euler_lake(10.0, k=k)
        days, annual = fifth_year(t, T)
        result[k] = metrics(days, annual)
        plt.plot(days, annual, color=color, ls=style, lw=2,
                 label=f'k = {k:g} W/(m²·K)')
    plt.axvline(PEAK_DAY, color='black', ls=':', lw=1, label='Peak forcing')
    plt.xlabel('Day of year (days)')
    plt.ylabel('Lake temperature (°C)')
    plt.title('Figure 5. Exchange coefficient sensitivity (10 m lake)')
    plt.grid(alpha=.25)
    plt.legend()
    show_plot('figure5_exchange', save, output_dir)
    print('\nTASK 4 — EXCHANGE SENSITIVITY (depth = 10 m)')
    print('k W/(m² K)  Mean C  Half-range C  Peak day  Lag days')
    for k in K_TESTS:
        a = result[k]
        print(f"{k:>10.0f}  {a['mean']:>6.2f}  {a['half_range']:>12.2f} "
              f"{a['peak_day']:>9.0f} {a['lag']:>9.0f}")
    assert result[12.0]['lag'] > result[18.0]['lag'] > result[26.0]['lag']
    return result


def task5_warming(save=False, output_dir=Path('.')):
    """Task 5: +2 °C mean air temperature; assess mean, amplitude and lag.

    Inputs: optional save flag/path. Outputs: (baseline, warmer) metric dicts.
    """
    t, baseline_T = euler_lake(10.0)
    t2, warmed_T = euler_lake(10.0, air_shift=WARMING)
    days, baseline = fifth_year(t, baseline_T)
    _, warmer = fifth_year(t2, warmed_T)
    bm, wm = metrics(days, baseline), metrics(days, warmer)
    # The 0D linear system has an exactly +2 C shifted periodic equilibrium.
    # After five years transient differences should be negligible.
    anomaly = warmer-baseline
    assert abs(wm['mean']-bm['mean']-WARMING) < 0.01
    assert abs(wm['half_range']-bm['half_range']) < 0.01
    assert wm['peak_day'] == bm['peak_day']
    assert np.max(abs(anomaly-WARMING)) < 0.01
    plt.figure(figsize=(9, 5.5))
    plt.plot(days, baseline, color=COLORS[0], lw=2, label='Baseline mean air: 13°C')
    plt.plot(days, warmer, color=COLORS[1], lw=2, ls='--',
             label='Warmer mean air: 15°C')
    plt.xlabel('Day of year (days)')
    plt.ylabel('Lake temperature (°C)')
    plt.title('Figure 6. Effect of +2°C mean air warming (10 m lake)')
    plt.grid(alpha=.25)
    plt.legend()
    show_plot('figure6_warming', save, output_dir)
    print('\nTASK 5 — WARMING SCENARIO')
    print('Scenario       Mean C    Half-range C   Peak day    Lag days')
    for label, a in [('Baseline', bm), ('+2 C air', wm)]:
        print(f"{label:<13} {a['mean']:>6.2f} {a['half_range']:>14.2f} "
              f"{a['peak_day']:>9.0f} {a['lag']:>10.0f}")
    print(f"Mean shift: {wm['mean']-bm['mean']:.4f} C")
    return bm, wm




def main():
    """Run all required tasks and optional extension; create corresponding plots."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--save-figures', action='store_true',
                        help='Save PNGs instead of showing plot windows (for answer key creation)')
    parser.add_argument('--output-dir', default='figures',
                        help='Folder for PNGs when --save-figures is supplied')
    args, _ = parser.parse_known_args()  # works inside Spyder/IPython too
    output_dir = Path(args.output_dir)
    print('CLIMATE 410 — FINAL PROJECT: SEASONAL LAKE TEMPERATURE')
    print('0D model; five-year Euler runs; all values illustrative.')
    task1_validation(args.save_figures, output_dir)
    task2_and_3(args.save_figures, output_dir)
    task4_exchange(args.save_figures, output_dir)
    task5_warming(args.save_figures, output_dir)
    print('\nAll validations passed.')


if __name__ == '__main__':
    main()
