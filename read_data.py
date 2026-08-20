import numpy as np
from matplotlib import pyplot as plt
from pathlib import Path
import csv
import re
# Read in aerofoil surface pressure data measured in ENME 404/604 aerofoil lab from 2025 onwards. Assumes the 2026 3D printed wing is used.


base_dir = Path(__file__).resolve().parent
data_dir = base_dir / 'Lab Data'
xflr5_dir = base_dir / 'XFLR5 Cp Data'
three_d_dir = base_dir / '3D Cp Data'

# Taps P1-P10 are on upper side of aerofoil (suction side)
# Taps P11-P21 are on lower side (pressure side)

kinematic_viscosity=1.5e-5 # Kinematic viscosity of air (m^2/s)
chord=0.245 # chord of wing (metres)
tapPositionsx=np.array([17.0,35.0,58.0,78.0,99.0,121.0,142.0,163.0,185.0]) # Tap positions on wing, measured along chord from LE (mm). The same set of distance apply to both sides of the aerofoil.
tapPositionsx=tapPositionsx/1000 # Convert to metres
xpcc=tapPositionsx/chord # Tap positions in fraction of chord
tapsRecorded=[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18] # List of tap numbers actually recorded in data. Check this against your data files.
xlocs=np.zeros(len(tapsRecorded)) # This array will be populated with the locations of each tap for which a Cp value is calculated.

# Make an array of tap locations
j=0
for i in tapsRecorded: # Cycle through all tap locations
    if i<=9: # If this tap is on the upper side
        xlocs[j]=tapPositionsx[i-1] # Assign location of tap
        # print(i,j,"upper",tapPositionsx[i-1])
    if i>9: # If this tap is on the lower side
        xlocs[j]=tapPositionsx[i-1-10] # Assign location of tap
        #print(i,j,"lower",tapPositionsx[i-1-9])
    j=j+1



def make_record(method, aoa, cp_values, x_positions, tripped):
    return {
        'method': method,
        'AOA': float(aoa),
        'Cp values': np.asarray(cp_values, dtype=float),
        'xposition_for_cp': np.asarray(x_positions, dtype=float),
        'tripped': tripped,
    }


def read_experimental_file(file_path):
    match = re.search(r'-(\d+)Degrees( tripped)?\.txt$', file_path.name)
    if match is None:
        raise ValueError(f'Unexpected experimental filename: {file_path.name}')
    aoa = float(match.group(1))
    tripped = match.group(2) is not None

    values = []
    with file_path.open(newline='') as file:
        for row in csv.reader(file):
            values.append(float(row[1]))

    static=values[0] # First line of the contains the static pitot tube pressure reading.
    pitot=values[1] # Second line of file file holds the Pitot tube total pressure reading.
    velocity=values[20] # Actual or setpoint velocity (m/s)
    airtemp=values[21] # Air temperature (deg C).
    baroPressure=values[22] # Barometric pressure (mbar). Dummy value, not read from an instrument.
    
    cp=np.zeros(len(values)-5) # Calculate Cp values for experimental data
    for j in range (0,len(cp)): # Cycle through all points
        # pitot-static being the measured dynamic pressure from the pitot tube.
        cp[j]=((values[j+2]-static)/(pitot-static)) # Calculate Cp
    return make_record('experimental', aoa, cp, xlocs, tripped)


def read_xflr5_file(file_path):
    match = re.search(r'Cp_Graph(\d+)degree\.csv$', file_path.name)
    if match is None:
        raise ValueError(f'Unexpected XFLR5 filename: {file_path.name}')
    values = np.loadtxt(file_path, delimiter=',', skiprows=1, usecols=(0, 1))
    aoa = float(match.group(1))
    cp_values = values[:, 1]
    x_positions = values[:, 0] * chord  # Convert from fraction of chord to meters
    return make_record('2D', aoa, cp_values, x_positions, False)


def read_3d_file(file_path):
    match = re.search(r'3DpanelCpAOA(\d+)\.txt$', file_path.name)
    if match is None:
        raise ValueError(f'Unexpected 3D filename: {file_path.name}')
    values = np.loadtxt(file_path, delimiter=',', usecols=(0, 2))
    aoa = float(match.group(1))
    cp_values = values[:, 1]
    x_positions = values[:, 0]
    return make_record('3D', aoa, cp_values, x_positions, False)


# Each AOA maps to all available methods and trip states for that angle.
data_by_aoa = {}
for file_path in sorted(data_dir.glob('*.txt')):
    record = read_experimental_file(file_path)
    # Add the record to the list for this AOA, creating a new list if necessary.
    # Means data is store in a dictionary to "AOA": [experimental_record, tripped_record, xflr5_2d_record, xflr5_3d_record]
    data_by_aoa.setdefault(record['AOA'], []).append(record)

for file_path in sorted(xflr5_dir.glob('*.csv')):
    record = read_xflr5_file(file_path)
    data_by_aoa.setdefault(record['AOA'], []).append(record)

for file_path in sorted(three_d_dir.glob('*.txt')):
    record = read_3d_file(file_path)
    data_by_aoa.setdefault(record['AOA'], []).append(record)

########### Learn this
def calculate_simulation_coefficients(record):
    x_positions = record['xposition_for_cp']
    cp_values = record['Cp values']
    leading_edge_index = np.argmin(x_positions)

    upper_x = x_positions[:leading_edge_index + 1][::-1]
    upper_cp = cp_values[:leading_edge_index + 1][::-1]
    lower_x = x_positions[leading_edge_index:]
    lower_cp = cp_values[leading_edge_index:]
    upper_x, upper_indices = np.unique(upper_x, return_index=True)
    lower_x, lower_indices = np.unique(lower_x, return_index=True)
    upper_cp = upper_cp[upper_indices]
    lower_cp = lower_cp[lower_indices]

    common_x = np.unique(np.concatenate((upper_x, lower_x)))
    upper_cp_on_common_x = np.interp(common_x, upper_x, upper_cp)
    lower_cp_on_common_x = np.interp(common_x, lower_x, lower_cp)
    if record['method'] == '3D':
        # The 3D files list the pressure side first and the suction side second.
        normal_cp = upper_cp_on_common_x - lower_cp_on_common_x
    else:
        # The 2D files list the suction side first and the pressure side second.
        normal_cp = lower_cp_on_common_x - upper_cp_on_common_x

    area_density = np.abs(normal_cp)
    cumulative_normal_force = np.concatenate((
        [0.0],
        np.cumsum((area_density[:-1] + area_density[1:]) * np.diff(common_x) / 2),
    ))
    signed_normal_force = np.trapezoid(normal_cp, common_x)
    normal_force = cumulative_normal_force[-1]
    normal_force_coefficient = normal_force / chord
    half_force = normal_force / 2
    x_cp = np.interp(half_force, cumulative_normal_force, common_x)
    lift_coefficient = (signed_normal_force / chord) * np.cos(np.deg2rad(record['AOA']))

    return lift_coefficient, x_cp


####### 

simulation_coefficients = {'2D': {}, '3D': {}}
for records in data_by_aoa.values():
    for record in records:
        if record['method'] in simulation_coefficients:
            lift_coefficient, x_cp = calculate_simulation_coefficients(record)
            simulation_coefficients[record['method']][record['AOA']] = {
                'C_L': lift_coefficient,
                'x_CP': x_cp,
            }

aoas = np.array(sorted(simulation_coefficients['2D']))
lift_plot = plt.figure()
x_cp_plot = plt.figure()
for method, colour in (('2D', 'tab:blue'), ('3D', 'tab:orange')):
    lift_coefficients = np.array([
        simulation_coefficients[method][aoa]['C_L'] for aoa in aoas
    ])
    x_cp_values = np.array([
        simulation_coefficients[method][aoa]['x_CP'] for aoa in aoas
    ])

    plt.figure(lift_plot.number)
    plt.plot(aoas, lift_coefficients, marker='o', linestyle='-',
             color=colour, label=f'{method} XFLR5')

    plt.figure(x_cp_plot.number)
    plt.plot(aoas, x_cp_values, marker='o', linestyle='-',
             color=colour, label=f'{method} XFLR5')

plt.figure(lift_plot.number)
plt.xlabel('AOA (degrees)')
plt.ylabel('$C_L$')
plt.title('Lift coefficient from simulation data', pad=8)
plt.legend()

plt.figure(x_cp_plot.number)
plt.xlabel('AOA (degrees)')
plt.ylabel('$x_{CP}$ (m)')
plt.title('Centre of pressure from simulation data', pad=8)
plt.legend()



for aoa, records in sorted(data_by_aoa.items(), key=lambda item: float(item[0])):
    simulation_records = [record for record in records if record['method'] != 'experimental']
    experimental_records = [record for record in records if record['method'] == 'experimental']
    trip_states = sorted({record['tripped'] for record in experimental_records})

    for tripped in trip_states:
        plt.figure()

        # Draw simulations first so that the experimental measurements remain visible.
        for record in simulation_records:
            x_positions = record['xposition_for_cp']
            cp_values = record['Cp values']
            leading_edge_index = np.argmin(x_positions)
            upper_slice = slice(0, leading_edge_index + 1)
            lower_slice = slice(leading_edge_index + 1, None)
            simulation_suffix = ' (not tripped)' if tripped else ''

            if record['method'] == '3D':
                plt.plot(x_positions[upper_slice], cp_values[upper_slice], linestyle='none',
                         marker='^', color='black', zorder=1,
                         label=f'3D XFLR 5 Upper{simulation_suffix}')
                plt.plot(x_positions[lower_slice], cp_values[lower_slice], linestyle='none',
                         marker='^', color='black', markerfacecolor='none', zorder=1,
                         label=f'3D XFLR 5 Lower{simulation_suffix}')
            else:
                plt.plot(x_positions[upper_slice], cp_values[upper_slice], linestyle='none',
                         marker='x', color='tab:red', zorder=1,
                         label=f'2D XFLR5 Upper{simulation_suffix}')
                plt.plot(x_positions[lower_slice], cp_values[lower_slice], linestyle='none',
                         marker='x', color='tab:orange', zorder=1,
                         label=f'2D XFLR5 Lower{simulation_suffix}')

        for record in experimental_records:
            if record['tripped'] != tripped:
                continue
            legend_string = 'experimental'
            if tripped:
                legend_string += ' (tripped)'
            plt.plot(record['xposition_for_cp'], record['Cp values'], linestyle='none',
                     marker='o', color='tab:blue', markerfacecolor='white',
                     markeredgewidth=2.3, zorder=3, label=legend_string)

        trip_label = 'tripped' if tripped else 'not tripped'
        plt.xlabel('x (m)')
        plt.ylabel('$C_P$')
        plt.xlim(0,chord)
        plt.ylim(-4,1)
        plt.title(f'AOA {aoa} degrees ({trip_label})', pad=8)
        plt.gca().invert_yaxis()
        handles, labels = plt.gca().get_legend_handles_labels()
        experimental_index = next(index for index, label in enumerate(labels)
                      if label.startswith('experimental'))
        handles.insert(0, handles.pop(experimental_index))
        labels.insert(0, labels.pop(experimental_index))
        plt.legend(handles, labels)
        plt.show()
