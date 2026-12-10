import numpy as np
from cosmo_utils.utils import work_paths as cwpaths
from matplotlib.legend_handler import HandlerTuple
from scipy.stats import binned_statistic as bs
from collections import OrderedDict

from scipy.stats import chi2
import matplotlib.pyplot as plt
from matplotlib import rc
from matplotlib import cm
from matplotlib.offsetbox import AnchoredText
import pandas as pd
import json

rc('font', **{'family': 'sans-serif', 'sans-serif': ['Helvetica']}, size=30)
rc('text', usetex=True)
rc('text.latex', preamble=r"\usepackage{amsmath}")
rc('axes', linewidth=4)
rc('xtick.major', width=4, size=7)
rc('ytick.major', width=4, size=7)
rc('xtick.minor', width=2, size=7)
rc('ytick.minor', width=2, size=7)

def H70_to_H100(arr, h_exp):
    #Assuming h^-1 units
    if h_exp == -1:
        result = np.log10((10**arr) / 1.429)
    #Assuming h^-2 units
    elif h_exp == -2:
        result = np.log10((10**arr) / 2.041)
    return result

def H67_to_H100(arr, h_exp):
    #Assuming h^-1 units
    if h_exp == -1:
        result = np.log10((10**arr) / 1.493)
    #Assuming h^-2 units
    elif h_exp == -2:
        result = np.log10((10**arr) / 2.228)
    return result

def behroozi10(logmstar, bf_params):
    """ 
    This function calculates the B10 stellar to halo mass relation 
    using the functional form and best-fit parameters 
    https://arxiv.org/pdf/1001.0015.pdf
    """
    M_1, Mstar_0, beta, delta, gamma = bf_params
    second_term = (beta*np.log10((10**logmstar)/(10**Mstar_0)))
    third_term_num = (((10**logmstar)/(10**Mstar_0))**delta)
    third_term_denom = (1 + (((10**logmstar)/(10**Mstar_0))**(-gamma)))
    logmh = M_1 + second_term + (third_term_num/third_term_denom) - 0.5

    return logmh

#* PCA
#from chain 108
gamma_mid = [12.71049767, 10.63566776, 0.52972157, 0.11903531, 1.54]
gamma_low = [12.71049767, 10.63566776, 0.52972157, 0.11903531, 1]
gamma_high = [12.71049767, 10.63566776, 0.52972157, 0.11903531, 2]
gamma_extreme = [12.71049767, 10.63566776, 0.52972157, 0.11903531, 4]


mstar_min = 8.9
mstar_max = 11.7
logmstar_arr = np.linspace(mstar_min, mstar_max, 500)

gamma_mid_arr = behroozi10(logmstar_arr, gamma_mid)
gamma_low_arr = behroozi10(logmstar_arr, gamma_low)
gamma_high_arr = behroozi10(logmstar_arr, gamma_high)
gamma_extreme_arr = behroozi10(logmstar_arr, gamma_extreme)

fig = plt.figure(figsize=(10,8))

plt.plot(H70_to_H100(gamma_mid_arr, -1), 
    H70_to_H100(logmstar_arr, -2), color='k', lw=4, zorder=10, label='1.54')
plt.plot(H70_to_H100(gamma_low_arr, -1), 
    H70_to_H100(logmstar_arr, -2), color='r', lw=4, zorder=10, label='1')
plt.plot(H70_to_H100(gamma_high_arr, -1), 
    H70_to_H100(logmstar_arr, -2), color='b', lw=4, zorder=10, label='2')
plt.plot(H70_to_H100(gamma_extreme_arr, -1), 
    H70_to_H100(logmstar_arr, -2), color='g', lw=4, zorder=10, label='4')

plt.xlabel(r'\boldmath$\log M_{h} \left[\mathrm{M_\odot}\, \mathrm{h}^{-1} \right]$',labelpad=10, fontsize=25)
plt.ylabel(r'\boldmath$\log M_\star \left[\mathrm{M_\odot}\, \mathrm{h}^{-2} \right]$', labelpad=20, fontsize=25)

plt.legend()
plt.tight_layout()
plt.show()