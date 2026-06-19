
## start with imports 
import numpy as np
import matplotlib as mpl
mpl.use('TkAgg') # I use this backend because my computer is old, you can ignore
import matplotlib.pyplot as plt
import PyCrystalField as cef
import scipy
from scipy.optimize import minimize
from scipy.optimize import leastsq
from scipy.optimize import fsolve
import h5py as h5
import pandas as pd
import lmfit
import h5py
from matplotlib import font_manager
import matplotlib.colors as  mcolors
from matplotlib.collections import LineCollection
# I'm obsessed with fonts, feel free to ignore
font_manager.fontManager.addfont('/Users/hopeless/Library/Fonts/cmunrm.ttf')
plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['font.family'] = 'CMU Serif'
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams.update({'font.size': 16})

plt.ion()


# define some constants
temperature = 2# in K -> this is PPMS temp
muB = 5.7883818012e-2  # meV/T
mu0 = np.pi*4e-7       # T*m/A
kB  = 8.617e-2         # [meV/K]
meVToCm =meVTocCmInv= 8.066 
ion = 'Pr3+'

kBT = kB*temperature
gJ = cef.LandeGFactor(ion)
q = 6 # not really necessary yet, will be needed for any mean field calculations

##  start with cif file 
## make sure to always download symmetrized cif fn
fname = '/Users/hopeless/Desktop/LeeLab/data/PrCl3/PrCl3.cif'
PrLig, prObj = cef.importCIF(fname)

''' This is what the terminal should spit out

## -- End pasted text --
 *******************************************************
 *                PyCrystalField 2.3.11               *
 *  Please cite  J. Appl. Cryst. (2021). 54, 356-362   * 
 *    <https://doi.org/10.1107/S160057672001554X>      *
 *******************************************************

unit cell: 7.49968035 7.49968035 4.30124389 90.0 90.0 120.0
Importing atoms
   8 atoms added
.cif import complete.
No mag_ion ion listed, assuming Pr0 is the central ion.
Central ion: Pr3+ at [0.3333333333333333, 0.6666666666666666, 0.25]
    AAAH! There is a super-close atom. Removing it...
 Nearest ligand: Cl-
   Identified 9 Cl- ligands.
	Found a near-3-fold axis...  CSM= 3.208188504117275e-17
   No mirror plane found orthogonal to a rotation axis.
      Found mirror plane at [0. 0. 1.] 
     Using [-2.02107874e-17  2.56108659e-17  0.00000000e+00] as the Z axis and [0. 0. 1.] as the Y axis.
Carbon in all: [['Cl-', 2.9218815499965762, array([ 1.15264492, -1.6073664 , -2.15062195])], ['Cl-', 2.9218815499965762, array([ 1.15264492, -1.6073664 ,  2.15062195])], ['Cl-', 2.9218815507544385, array([0.81569767, 1.80190298, 2.15062195])], ['Cl-', 2.9218815507544385, array([ 0.81569767,  1.80190298, -2.15062195])], ['Cl-', 2.92188155103674, array([-1.96834259, -0.19453659, -2.15062195])], ['Cl-', 2.92188155103674, array([-1.96834259, -0.19453659,  2.15062195])], ['Cl-', 2.956520045169929, array([-1.78149758,  2.35950782,  0.        ])], ['Cl-', 2.9565200467584303, array([-1.15264492, -2.72257607,  0.        ])], ['Cl-', 2.9565200474937616, array([2.9341425 , 0.36306825, 0.        ])]]
    No charges found in cif file... guessing the Cl- ligands are charged -0.6666666666666666 ,
       and assuming the central ion has a 3+ charge: Pr3+

  Axes for point charge model (in ABC space):
        X axis = [-1.         -0.92440308  0.        ] 
        Y axis = [0. 0. 1.] 
        Z axis = [-0.78914893  1.          0.        ] 

   Creating a point charge model...
B_2 0  =  0.15588287
B_2 1  =  -0.0
B_2 2  =  0.4676486
B_4 0  =  0.00063966
B_4 1  =  0.0
B_4 2  =  0.00426442
B_4 3  =  -0.0
B_4 4  =  0.00746274
B_6 0  =  9.7e-07
B_6 1  =  -0.00024165
B_6 2  =  0.00018525
B_6 3  =  0.00020138
B_6 4  =  0.00010558
B_6 5  =  -0.00012083
B_6 6  =  0.00025192

^^^ that is what we really need, this tells us which operators to use, and which weights. The operators are now saved in our prObj

'''

# now I define a splitting under field object 
# normally I do this with a package I wrote, but that is an absolute mess 
# written just for me, so I haven't shared 

def diagonalize(ionObj, h): 
    # h should be a 3-dim vector [h_x, h_y, h_z]
    JdotB = muB*gJ* (h[0]*cef.Operator.Jx(ionObj.J) + h[1]*cef.Operator.Jy(ionObj.J) + h[2]*cef.Operator.Jz(ionObj.J))
    H_cef = np.sum([a*b for a,b in zip(ionObj.O, ionObj.B)], axis=0)
    ionObj.diagonalize(H_cef + JdotB.O) # this is just H = Hcef + Hmag
    return ionObj 


def lorentzian( wave, amp, cen, wid ):
    return np.array([amp * wid**2 / ( wid**2 + ( x - cen )**2) for x in wave])

def spectrum(field, wavenum, ionObj, temperature, wid):    
    
    # pre allocate for speeed
    fun = np.zeros((len(field), len(wavenum)))
    # make list into array
    wavenum = np.asarray(wavenum)
    
    for f_idx, b in enumerate(field): 
        # I am assuming your field is along the crystal c axis
        # you should figure that out and change that here
        ionObj = diagonalize(ionObj, b)
        evals = ionObj.eigenvalues
        numLines = len(evals)
        
        tempfun = np.zeros(len(wavenum))

        # gs trans
        for i in range(1, numLines): 
            # start at 1, not 0, because the gs shoudl have 0 intensity
            amp = ionObj.transitionIntensity(0, i, temperature)
            if amp > 1e-4:  
                # only add lorentzians for non-zero intensities
                # this saves tiem
                cen = evals[i] * meVToCm
                tempfun += lorentzian(wavenum, amp, cen, wid)
                
        # Excited state transitions
        for i in range(1, numLines): 
            for j in range(i+1, numLines):
                amp = ionObj.transitionIntensity(i, j, temperature)
                if amp > 1e-4: 
                    cen = (evals[j] - evals[i]) * meVToCm
                    tempfun += lorentzian(wavenum, amp, cen, wid)
        fun[f_idx, :] = tempfun
        fun = np.nan_to_num(fun, copy=False)
    return fun/fun.max(axis=None)


## so now we use our functions

wavenums = np.linspace(0, 4000, 400000) # this is absurd but i am absurd
field = np.linspace(0, 32, 32*4) # yeehaw
field = [[0,0,f]for f in field] ## this puts your field along the c- axis, change here
wid = 1 # this is your linewidth,  only useful to adjust if you knwo something 
calc_spec = spectrum(field, wavenums, prObj, temperature, wid)

plt.figure()
plt.contourf(wavenums, field, calc_spec, 50)
plt.xlim(0,700)

msg = 'calculated 2K Raman spectrum for PrCl3 from point charge model with field applied along the crystal c - axis. '

with h5.File(fname, 'w') as f: 
    # f.create_dataset('Bnm_parameters', data = prObj.Bdict)
    f.create_dataset('field', data = field)
    f.create_dataset('wavenums', data = wavenums)
    f.create_dataset('spectrum', data = calc_spec)
    f.create_dataset('readMe', data = msg)


def zeemanSplitLines(field,ionObj):     
    amp = []
    amp = []
    dE = []
    for b in field: 
        obj = diagonalize(ionObj, [0,0,b])
        evals = obj.eigenvalues
        dE_temp =[eval for eval in evals] 
        Z = [np.exp(-Ei/kBT) for Ei in dE_temp]
        Z = sum(Z)
        p = [1/Z*np.exp(-Ei/kBT) for Ei in dE_temp]
        dE.append(dE_temp)
        amp.append(p)
    return amp, dE

calc_field = np.arange(0,100, 1)
calc_wavenums = np.arange(0,200, 1)

ampC,arrC = zeemanSplitLines(calc_field, prObj)
arrC = np.array(arrC)
arrC = arrC*meVToCm
arrC = arrC.T

ampC = np.array(ampC)
ampC = ampC.T

plt.xlim(0,100)
# plt.ylim(0,200)
# plt.colorbar()
# plt.clim(-0.3, 1)
# plt.figure()
plt.xlabel('Field (T)')
plt.ylabel('Energy (cm$^{-1}$)')

for i in range(len(arrC)):
    if i<16: 
        plt.plot(calc_field, arrC[i], 'b', alpha=1, linewidth= 1)