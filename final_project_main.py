"""Wind response and constrained design of a piezoelectric cantilever."""

import numpy as np
import importlib
plt = importlib.import_module('matplotlib.pyplot')
from fit_cylinder_mass import fit_cylinder_mass
from beam_properties import beam_properties
from wind_weights import wind_weights
from cylinder_data import DIAMETERS_MM, MASSES_G
from simulate_harvester import simulate_harvester
from evaluate_design import evaluate_design
from coordinate_search import coordinate_search


def cylinder_mass_model():
    """Relate cylinder diameter to the tip mass carried by the beam."""
    Ddata, massdata = DIAMETERS_MM, MASSES_G
    a0, a1 = fit_cylinder_mass(Ddata, massdata)
    fit_values = a0 + a1*Ddata
    residuals = massdata - fit_values

    print('Cylinder mass and diameter')
    print(f'a0 = {a0:.6f} g')
    print(f'a1 = {a1:.6f} g/mm')
    print(f'Mass increase from 25 to 50 mm = {massdata[-1] - massdata[0]:.3f} g')
    print('\nDiameter (mm)   Mass (g)   Fitted mass (g)   Residual (g)')
    for i in range(len(Ddata)):
        print(f'{Ddata[i]:13.1f} {massdata[i]:10.3f}'
              f' {fit_values[i]:17.3f} {residuals[i]:14.3f}')

    largest = np.argmax(np.abs(residuals))
    print(f'\nLargest absolute residual is at D = {Ddata[largest]:.1f} mm: '
          f'{residuals[largest]:.6f} g')
    if residuals[largest] > 0:
        print('This data point is above the fitted line.')
    else:
        print('This data point is below the fitted line.')

    proposed_diameter = 37.5  # mm
    proposed_mass = a0 + a1*proposed_diameter  # g
    print(f'\nProposed diameter = {proposed_diameter:.1f} mm '
          f'= {proposed_diameter/1000:.5f} m')
    print(f'Estimated mass = {proposed_mass:.6f} g '
          f'= {proposed_mass/1000:.8f} kg')

    plt.figure()
    plt.plot(Ddata, massdata, 'o', label='Cylinder data')
    plt.plot(Ddata, fit_values, '-', label='Least-squares fit')
    plt.xlabel('Diameter (mm)')
    plt.ylabel('Mass (g)')
    plt.title('Cylinder Mass vs Diameter with Linear Fit')
    plt.grid(True)
    plt.legend()

    plt.figure()
    plt.plot(Ddata, residuals, 'o', label='Mass minus fitted mass')
    plt.axhline(0, color='black', linestyle='--')
    plt.xlabel('Diameter (mm)')
    plt.ylabel('Residual (g)')
    plt.title('Cylinder Mass Fit Residuals')
    plt.grid(True)
    plt.legend()
    plt.show()
    return a0, a1


def beam_response(a0, a1, cases, case_names):
    """Compare stiffness, patch clearance and natural frequency."""
    E_aluminum = 73e9  # Pa
    density_aluminum = 2730  # kg/m^3
    baseline_diameter = 40  # mm
    baseline_length = 267  # mm
    baseline_width = 32.5  # mm
    baseline_thickness = 0.635  # mm

    print('\nMaterial effects on stiffness and frequency')
    materials = ['Aluminum', 'Steel']
    moduli = [E_aluminum, 200e9]  # Pa
    densities = [density_aluminum, 7850]  # kg/m^3
    print('Material       I (m^4)     k (N/m)   Mass/length (kg/m)   Meff (kg)   fn (Hz)')
    for i in range(len(materials)):
        mc, k, m, c_struct, fn, I, mbar = beam_properties(
            baseline_diameter, baseline_length, baseline_width,
            baseline_thickness, moduli[i], densities[i], a0, a1)
        print(f'{materials[i]:10s} {I:12.5e} {k:11.5f}'
              f' {mbar:20.6f} {m:11.6f} {fn:9.5f}')

    print('\nPatch clearance')
    widths = [10, 20, 32.5, 40]  # mm
    patch_width = 12.7  # mm
    margin = 2.0  # mm on each side
    minimum_width = patch_width + 2*margin
    print(f'Minimum width for one patch = {minimum_width:.1f} mm')
    print('Width (mm)   k (N/m)   Meff (kg)   fn (Hz)   Patch fits')
    for width in widths:
        mc, k, m, c_struct, fn, I, mbar = beam_properties(
            baseline_diameter, baseline_length, width, baseline_thickness,
            E_aluminum, density_aluminum, a0, a1)
        if width >= minimum_width:
            fit = 'Yes'
        else:
            fit = 'No'
        print(f'{width:10.1f} {k:10.5f} {m:11.6f} {fn:9.5f}   {fit}')
    two_patch_width = 2*patch_width + 1.0 + 2*margin
    print(f'Minimum width for two side-by-side patches = {two_patch_width:.1f} mm')

    print('\nBeam length and stiffness')
    lengths = [220, 267, 300]  # mm
    length_stiffness = np.zeros(len(lengths))
    print('Length (mm)   k (N/m)   Meff (kg)   fn (Hz)')
    for i in range(len(lengths)):
        mc, k, m, c_struct, fn, I, mbar = beam_properties(
            baseline_diameter, lengths[i], baseline_width, baseline_thickness,
            E_aluminum, density_aluminum, a0, a1)
        length_stiffness[i] = k
        print(f'{lengths[i]:11.1f} {k:10.5f} {m:11.6f} {fn:9.5f}')

    print('\nBeam thickness and stiffness')
    thicknesses = [0.50, 0.635, 0.80]  # mm
    thickness_stiffness = np.zeros(len(thicknesses))
    print('Thickness (mm)   k (N/m)   Meff (kg)   fn (Hz)')
    for i in range(len(thicknesses)):
        mc, k, m, c_struct, fn, I, mbar = beam_properties(
            baseline_diameter, baseline_length, baseline_width, thicknesses[i],
            E_aluminum, density_aluminum, a0, a1)
        thickness_stiffness[i] = k
        print(f'{thicknesses[i]:14.3f} {k:10.5f} {m:11.6f} {fn:9.5f}')

    plt.figure()
    plt.plot(lengths, length_stiffness, 'o-')
    plt.xlabel('Beam length (mm)')
    plt.ylabel('Effective stiffness (N/m)')
    plt.title('Aluminum Beam Stiffness vs Length')
    plt.grid(True)

    plt.figure()
    plt.plot(thicknesses, thickness_stiffness, 'o-')
    plt.xlabel('Beam thickness (mm)')
    plt.ylabel('Effective stiffness (N/m)')
    plt.title('Aluminum Beam Stiffness vs Thickness')
    plt.grid(True)
    plt.show()

    print('\nNatural frequencies of the four baseline designs')
    case_results = np.zeros((len(cases), 4))
    # Columns: cylinder mass (kg), stiffness (N/m), effective mass (kg), fn (Hz).
    print('Case   D (mm)   L (mm)   Mc (kg)   k (N/m)   Meff (kg)   fn (Hz)')
    for i in range(len(cases)):
        d = cases[i, 0]
        length = cases[i, 1]
        mc, k, m, c_struct, fn, I, mbar = beam_properties(
            d, length, baseline_width, baseline_thickness,
            E_aluminum, density_aluminum, a0, a1)
        case_results[i, :] = [mc, k, m, fn]
        print(f'{case_names[i]:4s} {d:8.1f} {length:8.1f} {mc:9.6f}'
              f' {k:10.5f} {m:11.6f} {fn:9.5f}')
    lowest = np.argmin(case_results[:, 3])
    print(f'Lowest estimated natural frequency: case {case_names[lowest]}')

    mc, k, m, c_struct, fn, I, mbar = beam_properties(
        baseline_diameter, baseline_length, baseline_width, baseline_thickness,
        E_aluminum, density_aluminum, a0, a1)
    print('\nReference beam')
    print(f'Aluminum alloy 2024: L = {baseline_length} mm, '
          f'b = {baseline_width} mm, h = {baseline_thickness} mm')
    print(f'With a {baseline_diameter} mm cylinder: k = {k:.5f} N/m, '
          f'Meff = {m:.6f} kg, fn = {fn:.5f} Hz')
    print(f'Structural damping = {c_struct:.7f} N s/m')
    print(f'Beam width exceeds the {two_patch_width:.1f} mm two-patch fit requirement.')
    print('Patch clearance alone does not establish attachment strength.')


def baseline_response(a0, a1, cases, case_names, speeds, weights, motion_limit):
    """Characterize four beam and cylinder combinations under a common load."""
    resistance = 2.46                  # MOhm
    sample_speeds = np.array([1.0, 1.5, 2.0])  # m/s
    simulation_time = 60              # s
    number_of_steps = 30000
    measurement_start = 40            # s
    P, ymax, time, states = simulate_harvester(
        30, 267, resistance, 1.5, a0, a1,
        simulation_time, number_of_steps, measurement_start)
    print('\nBaseline B at U = 1.5 m/s')
    print(f'Pavg = {P:.6f} uW; ymax = {ymax:.6f} mm')

    plt.figure('Case B time history')
    plt.subplot(2, 1, 1)
    plt.plot(time, 1000*states[:, 0])
    plt.axvline(measurement_start, color='r', linestyle='--',
                label='Measurement start')
    plt.ylabel('Displacement y (mm)')
    plt.title('Case B, U = 1.5 m/s, R = 2.46 MOhm')
    plt.grid(True)
    plt.legend()
    plt.subplot(2, 1, 2)
    plt.plot(time, states[:, 2])
    plt.axvline(measurement_start, color='r', linestyle='--',
                label='Measurement start')
    plt.xlabel('Time (s)')
    plt.ylabel('Voltage V (V)')
    plt.grid(True)
    plt.legend()
    plt.show()

    print('\nWind distribution')
    print(f'Wind speeds: {len(speeds)}; sum of weights: {np.sum(weights):.6f}')

    case_J = np.zeros(len(cases))
    case_worst = np.zeros(len(cases))
    case_power = np.zeros((len(cases), len(speeds)))
    case_disp = np.zeros((len(cases), len(speeds)))
    for i in range(len(cases)):
        print(f'Evaluating case {case_names[i]} at 46 speeds')
        J, worst_y, power, displacement = evaluate_design(
            cases[i, 0], cases[i, 1], resistance, a0, a1, speeds, weights,
            simulation_time, number_of_steps, measurement_start)
        case_J[i] = J
        case_worst[i] = worst_y
        case_power[i, :] = power
        case_disp[i, :] = displacement

    print('\nBaseline response at R = 2.46 MOhm')
    print('Case    J (uW)    worst_y (mm)   speed of worst_y (m/s)   Feasible')
    for i in range(len(cases)):
        worst_speed = speeds[np.argmax(case_disp[i, :])]
        if case_worst[i] <= motion_limit:
            feasible = 'Yes'
        else:
            feasible = 'No'
        print(f'{case_names[i]:4s} {case_J[i]:10.4f} {case_worst[i]:13.4f}'
              f' {worst_speed:20.1f}   {feasible}')

    # The reference speeds are a subset of the full sweep.
    indices = [np.flatnonzero(np.isclose(speeds, u)).item() for u in sample_speeds]
    power_table = case_power[:, indices]
    disp_table = case_disp[:, indices]
    print('\nMean power (uW)')
    print('Case    U=1.0       U=1.5       U=2.0')
    for i in range(len(cases)):
        print(f'{case_names[i]:4s} {power_table[i, 0]:11.5f}'
              f' {power_table[i, 1]:11.5f} {power_table[i, 2]:11.5f}')
    print('\nPeak tip displacement (mm)')
    print('Case    U=1.0       U=1.5       U=2.0')
    for i in range(len(cases)):
        print(f'{case_names[i]:4s} {disp_table[i, 0]:11.5f}'
              f' {disp_table[i, 1]:11.5f} {disp_table[i, 2]:11.5f}')

    plt.figure('Power')
    for i in range(len(cases)):
        plt.plot(speeds, case_power[i, :], label=f'Case {case_names[i]}')
    plt.xlabel('Wind speed (m/s)')
    plt.ylabel('Average power (microW)')
    plt.title('Power vs Wind Speed, 46 Speeds, R = 2.46 MOhm')
    plt.grid(True)
    plt.legend()

    plt.figure('Displacement')
    for i in range(len(cases)):
        plt.plot(speeds, case_disp[i, :], label=f'Case {case_names[i]}')
    plt.axhline(motion_limit, color='black', linestyle='--', label='Motion limit')
    plt.xlabel('Wind speed (m/s)')
    plt.ylabel('Max tip displacement (mm)')
    plt.title('Max Displacement vs Wind Speed, 46 Speeds, R = 2.46 MOhm')
    plt.grid(True)
    plt.legend()
    plt.show()
    return case_J, case_worst


def optimize_design(a0, a1, speeds, weights, motion_limit, case_names, case_J, case_worst):
    """Refine the highest and lowest scoring feasible grid designs."""
    simulation_time, number_of_steps, measurement_start = 60, 30000, 40
    diameters = [30, 40, 50]         # mm
    beam_lengths = [220, 245, 267]   # mm
    resistances = [1.0, 2.46, 5.0]  # MOhm
    number_of_designs = len(diameters)*len(beam_lengths)*len(resistances)
    # Columns: D, L, R, weighted power J, worst_y, status.
    # Status = 1 for feasible, 0 for infeasible, NaN for invalid.
    grid_results = np.full((number_of_designs, 6), np.nan)
    row = 0

    for d in diameters:
        for L in beam_lengths:
            for R in resistances:
                print(f'Evaluating grid design {row + 1} of {number_of_designs}')
                J, worst_y, power, displacement = evaluate_design(
                    d, L, R, a0, a1, speeds, weights,
                    simulation_time, number_of_steps, measurement_start)
                if not np.isfinite(J) or not np.isfinite(worst_y):
                    status = np.nan
                elif worst_y <= motion_limit:
                    status = 1
                else:
                    status = 0

                grid_results[row, :] = [d, L, R, J, worst_y, status]
                row += 1

    feasible_rows = grid_results[grid_results[:, 5] == 1, :]
    invalid_rows = grid_results[np.isnan(grid_results[:, 5]), :]
    print(f'Feasible designs: {len(feasible_rows)} of {number_of_designs}')
    print(f'Invalid designs: {len(invalid_rows)}')
    if len(feasible_rows) == 0:
        print('No feasible grid design was found. Coordinate search cannot start.')
        valid_rows = grid_results[~np.isnan(grid_results[:, 5]), :]
        if len(valid_rows) > 0:
            smallest = valid_rows[np.argmin(valid_rows[:, 4]), :]
            print('Valid design with the smallest worst_y [D, L, R, J, worst_y, status]:')
            print(smallest)
        return

    ordering = np.argsort(feasible_rows[:, 3])[::-1]
    feasible_rows = feasible_rows[ordering, :]
    best_grid = feasible_rows[0, :]
    print('Best feasible grid [D, L, R, J, worst_y, status]:')
    print(best_grid)

    feasible_cases = np.where(case_worst <= motion_limit)[0]
    if len(feasible_cases) > 0:
        best_case = feasible_cases[np.argmax(case_J[feasible_cases])]
        print(f'\nBest feasible case: {case_names[best_case]}, '
              f'J = {case_J[best_case]:.4f} uW')
        print(f'Best feasible grid design: J = {best_grid[3]:.4f} uW')
    else:
        print('\nNo case satisfies the motion limit at 46 speeds.')

    best_R = best_grid[2]
    print(f'\nJ (uW) at R = {best_R} MOhm (* = violates motion limit,'
          ' ! = invalid)')
    print('D \\ L     ' + '  '.join(f'{L:10d}' for L in beam_lengths))
    for d in diameters:
        line = f'{d:5d}     '
        for L in beam_lengths:
            for r in range(number_of_designs):
                if (grid_results[r, 0] == d and grid_results[r, 1] == L
                        and grid_results[r, 2] == best_R):
                    value = grid_results[r, 3]
                    status = grid_results[r, 5]
            if np.isnan(status):
                line += '         ! '
            elif status == 0:
                line += f'{value:9.3f}* '
            else:
                line += f'{value:9.3f}  '
        print(line)

    starts = [feasible_rows[0, :3].copy()]
    if len(feasible_rows) >= 2:
        starts.append(feasible_rows[-1, :3].copy())
    else:
        print('Only one feasible starting point; the second search is unavailable.')

    histories = []
    final_points = np.full((len(starts), 3), np.nan)
    final_J = np.full(len(starts), np.nan)
    final_worst = np.full(len(starts), np.nan)
    for j, start in enumerate(starts):
        print(f'\nSearch {j + 1}: starting design [D, L, R]')
        print(start)
        point, J, worst_y, history, reason = coordinate_search(
            start, a0, a1, speeds, weights, motion_limit,
            simulation_time, number_of_steps, measurement_start)

        final_points[j, :] = point
        final_J[j] = J
        final_worst[j] = worst_y
        histories.append(np.asarray(history))
        print(f'Final J = {J:.6f} uW; worst displacement = {worst_y:.6f} mm')
        print(f'Stopping reason: {reason}')
        print(history)

    plt.figure('Coordinate-search history')
    for j, history in enumerate(histories):
        plt.plot(history[:, 0], history[:, 4], 'o-', linewidth=1.5,
                 label=f'Start {j + 1}')
    plt.xlabel('Completed coordinate sweeps')
    plt.ylabel('Weighted power J (microW)')
    plt.title('Improvement from feasible starting designs')
    plt.grid(True)
    plt.legend(loc='best')
    plt.show()

    if best_grid[3] != 0:
        improvement = 100*(final_J[0] - best_grid[3])/best_grid[3]
        print(f'\nImprovement over the grid design: {improvement:.4f} %')
    else:
        print(f'\nAbsolute improvement: {final_J[0] - best_grid[3]:.6f} uW')

    best_index = 0
    for j in range(len(starts)):
        if np.isfinite(final_J[j]) and final_worst[j] <= motion_limit:
            if final_J[j] > final_J[best_index]:
                best_index = j
    best_point = final_points[best_index, :]
    print('\nSensitivity to starting design')
    for j in range(len(starts)):
        print(f'Search {j + 1}: final [D, L, R] = {final_points[j, :]}, '
              f'J = {final_J[j]:.4f} uW, worst_y = {final_worst[j]:.4f} mm')
    print(f'Better result: search {best_index + 1}, best_point = {best_point}')
    print('This is the best design found by these searches, not a proven global optimum.')
    return best_point


def verify_design(best_point, a0, a1, speeds, weights, motion_limit):
    """Quantify sensitivity to integration step size and the averaging window."""
    measurement_start = 40
    print('\nNumerical sensitivity for [D, L, R] = ' + str(best_point))
    best_D = best_point[0]
    best_L = best_point[1]
    best_R = best_point[2]

    J30, worst30, power30, disp30 = evaluate_design(
        best_D, best_L, best_R, a0, a1, speeds, weights,
        60, 30000, measurement_start)
    J60, worst60, power60, disp60 = evaluate_design(
        best_D, best_L, best_R, a0, a1, speeds, weights,
        60, 60000, measurement_start)

    print('\nTime-step check')
    print(f'J (N = 30000) = {J30:.6f} uW; worst_y = {worst30:.4f} mm')
    print(f'J (N = 60000) = {J60:.6f} uW; worst_y = {worst60:.4f} mm')
    if J60 != 0:
        print(f'Change in J = {100*abs(J60 - J30)/abs(J60):.4f} %')
    else:
        print(f'Absolute difference in J = {abs(J60 - J30):.6f} uW')
    if worst60 <= motion_limit:
        print('The design is still feasible with N = 60000.')
    else:
        print('The design is NOT feasible with N = 60000.')

    print('\nSpeed (m/s)   y30 (mm)   y60 (mm)   difference (mm)')
    for j in range(len(speeds)):
        print(f'{speeds[j]:10.1f} {disp30[j]:10.4f} {disp60[j]:10.4f}'
              f' {disp60[j] - disp30[j]:14.4f}')

    plt.figure('Displacement')
    plt.plot(speeds, disp30, 'o-', label='N = 30000')
    plt.plot(speeds, disp60, 's--', label='N = 60000')
    plt.axhline(motion_limit, color='black', linestyle='--', label='Motion limit')
    plt.xlabel('Wind speed (m/s)')
    plt.ylabel('Max tip displacement (mm)')
    plt.title('Time-Step Check for the Selected Design')
    plt.grid(True)
    plt.legend()

    contributions = weights * power60
    top = np.argmax(contributions)
    top_speed = speeds[top]
    print('\nLate-time window check')
    print(f'Largest contribution w*P = {contributions[top]:.6f} uW '
          f'at U = {top_speed:.1f} m/s')

    P_long, y_long, time_long, states_long = simulate_harvester(
        best_D, best_L, best_R, top_speed, a0, a1, 120, 120000, 100)
    print(f'40-60 s window (N = 60000):    P = {power60[top]:.6f} uW, '
          f'ymax = {disp60[top]:.6f} mm')
    print(f'100-120 s window (N = 120000): P = {P_long:.6f} uW, '
          f'ymax = {y_long:.6f} mm')
    if power60[top] != 0:
        print(f'Power change = {100*abs(P_long - power60[top])/abs(power60[top]):.4f} %')

    plt.figure('Time history')
    plt.subplot(2, 1, 1)
    plt.plot(time_long, 1000*states_long[:, 0])
    plt.axvline(100, color='r', linestyle='--', label='Window start (100 s)')
    plt.ylabel('Displacement y (mm)')
    plt.title(f'Selected Design at U = {top_speed:.1f} m/s, 0-120 s')
    plt.grid(True)
    plt.legend()
    plt.subplot(2, 1, 2)
    plt.plot(time_long, states_long[:, 2])
    plt.axvline(100, color='r', linestyle='--', label='Window start (100 s)')
    plt.xlabel('Time (s)')
    plt.ylabel('Voltage V (V)')
    plt.grid(True)
    plt.legend()
    plt.show()

    best_mass = a0 + a1*best_D  # g
    print('\nSelected harvester design')
    print(f'Design: D = {best_D:.2f} mm, L = {best_L:.1f} mm, R = {best_R:.2f} MOhm')
    print(f'Fitted cylinder mass = {best_mass:.4f} g = {best_mass/1000:.6f} kg')
    print(f'Weighted power J = {J60:.4f} uW (N = 60000); '
          f'worst displacement = {worst60:.4f} mm')


def main():
    cases = np.array([[30, 220], [30, 267], [50, 220], [50, 267]])
    case_names = ['A', 'B', 'C', 'D']
    speeds = 0.5 + 0.1*np.arange(46)  # separate constant-wind simulations
    weights = wind_weights(speeds)
    motion_limit = 22.5               # mm
    a0, a1 = cylinder_mass_model()
    beam_response(a0, a1, cases, case_names)
    case_J, case_worst = baseline_response(a0, a1, cases, case_names, speeds, weights, motion_limit)
    best_point = optimize_design(a0, a1, speeds, weights, motion_limit, case_names, case_J, case_worst)
    if best_point is not None:
        verify_design(best_point, a0, a1, speeds, weights, motion_limit)
        feasible = np.flatnonzero(case_worst <= motion_limit)
        if feasible.size:
            best = feasible[np.argmax(case_J[feasible])]
            print(f'Best feasible baseline ({case_names[best]}) = {case_J[best]:.4f} uW')


if __name__ == '__main__':
    main()
