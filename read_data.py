import numpy as np
from matplotlib import pyplot as plt
import os
import itertools
# Read in aerofoil surface pressure data measured in ENME 404/604 aerofoil lab from 2025 onwards. Assumes the 2026 3D printed wing is used.


dataDir='C:/Users/1q2w3/OneDrive - University of Canterbury/Code/ENME404/Lab Data/' # Change this path to point to where your .txt files are stored

# Taps P1-P10 are on upper side of aerofoil (suction side)
# Taps P11-P21 are on lower side (pressure side)

kinematic_viscosity=1.5e-5 # Kinematic viscosity of air (m^2/s)
chord=0.245 # chord of wing (metres)
tapPositionsx=np.array([17.0,35.0,58.0,78.0,99.0,121.0,142.0,163.0,185.0]) # Tap positions on wing, measured along chord from LE (mm). The same set of distance apply to both sides of the aerofoil.
tapPositionsx=tapPositionsx/1000 # Convert to metres
xpcc=tapPositionsx/chord # Tap positions in fraction of chord
tapsRecorded=[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18] # List of tap numbers actually recorded in data. Check this against your data files.
xlocs=np.zeros(len(tapsRecorded)) # This array will be populated with the locations of each tap for which a Cp value is calculated.

colorofmarker=itertools.cycle(('red','orange','yellow','green','blue','indigo','violet','black','grey','white')) # Determines colour of markers in the plot of Cp vs. tap location.

os.chdir(dataDir) # Changes directory to where your data files are located
dirList=os.listdir(dataDir) # Gets a list of all the data file names

allData=np.zeros((len(dirList),len(tapsRecorded)+1)) # This array will be populated with the AOA values and Cp values
tripped=[] # This list will be populated with the trip status

# Make an array of tap locations
j=0
print(len(tapsRecorded))
for i in tapsRecorded: # Cycle through all tap locations
    if i<=9: # If this tap is on the upper side
        xlocs[j]=tapPositionsx[i-1] # Assign location of tap
        # print(i,j,"upper",tapPositionsx[i-1])
    if i>9: # If this tap is on the lower side
        xlocs[j]=tapPositionsx[i-1-10] # Assign location of tap
        #print(i,j,"lower",tapPositionsx[i-1-9])
    j=j+1

# Extract data from files
k=0
for datapointFilename in dirList: # Cycle through all data files
    # print(datapointFilename) # Print name of current file
    data1=datapointFilename.split('-') # Parse the filename to find the AOA and the trip status
    dateOfLab=data1[0]
    data2=data1[1].split('Degrees')
    AOA=data2[0]
    trip=False # 'True' if the filename indicates a trip was used
    if 'tripped.txt' in data2[1]:
        trip=True # 'False' if the filename indicates no trip was used
    # print(AOA,trip)

    labels=[] # This list will be populated with the text before the comma, from each line in the file
    values=[] # This list will be populated with the numerical value after the comma
    with open(datapointFilename,"r") as file:
        while line := file.readline(): # Cycle through all lines in the file
            linelist=line.split(",")
            labels.append(str(linelist[0]))
            # print(str(linelist[0]))
            num=str(linelist[1])
            values.append(float(num))
        file.close()
    static=values[0] # First line of the contains the static pitot tube pressure reading.
    pitot=values[1] # Second line of file file holds the Pitot tube total pressure reading.
    velocity=values[20] # Actual or setpoint velocity (m/s)
    airtemp=values[21] # Air temperature (deg C).
    baroPressure=values[22] # Barometric pressure (mbar). Dummy value, not read from an instrument.
    #print(velocity,airtemp,baroPressure)
    
    cp=np.zeros(len(values)-5) # Calculate Cp values for experimental data
    for j in range (0,len(cp)): # Cycle through all points
        # pitot-static being the measured dynamic pressure from the pitot tube.
        cp[j]=((values[j+2]-static)/(pitot-static)) # Calculate Cp

    print(f"file: {dirList[k]}, Re {velocity*chord/kinematic_viscosity:.2e}, AOA {AOA}")
    tripped.append(trip)
    allData[k,0]=AOA
    allData[k,1:]=cp
    k=k+1

plt.figure()
for m in range(len(dirList)):
    if tripped[m]:
        trippedString='tripped'
    else:
        trippedString=''
    legendString='AOA '+str(allData[m,0])+'\u00b0 '+trippedString
    plt.plot(xlocs,allData[m,1:],linestyle='none',marker='o',markeredgecolor=next(colorofmarker),markerfacecolor='w',label=legendString)
    plt.xlabel('x [m]')
    plt.ylabel('$C_P$')
    plt.xlim(0,chord)
    plt.ylim(-4,1)
    plt.title(dirList[m])
    plt.gca().invert_yaxis()
    plt.legend()
    # plt.show()


    
# print(tripped)
# print(allData)