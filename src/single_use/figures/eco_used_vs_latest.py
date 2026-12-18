# Built-in/Generic Imports
import multiprocessing
import time
# import cProfile
# import pstats
# import io

# Libs
from halotools.empirical_models import PrebuiltSubhaloModelFactory
from halotools.sim_manager import CachedHaloCatalog
from cosmo_utils.utils import work_paths as cwpaths
from scipy.stats import binned_statistic as bs
from astropy.cosmology import LambdaCDM
from scipy.interpolate import interp1d
from multiprocessing import Pool
import pandas as pd
import numpy as np
import subprocess
import argparse
import warnings
import random
import emcee 
import math
import h5py
import os

__author__ = '[Mehnaaz Asad]'


def get_err_data_legacy(survey, path):
    """
    Calculate error in data SMF from mocks

    Parameters
    ----------
    survey: string
        Name of survey
    path: string
        Path to mock catalogs

    Returns
    ---------
    err_total: array
        Standard deviation of phi values between all mocks and for all galaxies
    err_red: array
        Standard deviation of phi values between all mocks and for red galaxies
    err_blue: array
        Standard deviation of phi values between all mocks and for blue galaxies
    """

    if survey == 'eco':
        mock_name = 'ECO'
        num_mocks = 8
        min_cz = 3000
        max_cz = 7000
        mag_limit = -17.33
        mstar_limit = 8.9
        volume = 151829.26 # Survey volume without buffer [Mpc/h]^3
    elif survey == 'resolvea':
        mock_name = 'A'
        num_mocks = 59
        min_cz = 4500
        max_cz = 7000
        mag_limit = -17.33
        mstar_limit = 8.9
        volume = 13172.384  # Survey volume without buffer [Mpc/h]^3 
    elif survey == 'resolveb':
        mock_name = 'B'
        num_mocks = 104
        min_cz = 4500
        max_cz = 7000
        mag_limit = -17
        mstar_limit = 8.7
        volume = 4709.8373  # Survey volume without buffer [Mpc/h]^3

    phi_total_arr = []
    # phi_arr_red = []
    # phi_arr_blue = []
    f_blue_cen_arr = []
    f_blue_sat_arr = []
    mean_mstar_red_arr = []
    mean_mstar_blue_arr = []
    box_id_arr = np.linspace(5001,5008,8)
    for box in box_id_arr:
        box = int(box)
        temp_path = path + '{0}/{1}_m200b_catls/'.format(box, 
            mock_name) 
        for num in range(num_mocks):
            filename = temp_path + '{0}_cat_{1}_Planck_memb_cat.hdf5'.format(
                mock_name, num)
            print('Box {0} : Mock {1}'.format(box, num))
            mock_pd = reading_catls(filename) 

            ## Pair splitting
            psgrpid = split_false_pairs(
                np.array(mock_pd.ra),
                np.array(mock_pd.dec),
                np.array(mock_pd.cz), 
                np.array(mock_pd.groupid))

            mock_pd["ps_groupid"] = psgrpid

            arr1 = mock_pd.ps_groupid
            arr1_unq = mock_pd.ps_groupid.drop_duplicates()  
            arr2_unq = np.arange(len(np.unique(mock_pd.ps_groupid))) 
            mapping = dict(zip(arr1_unq, arr2_unq))   
            new_values = arr1.map(mapping)
            mock_pd['ps_groupid'] = new_values  

            most_massive_gal_idxs = mock_pd.groupby(['ps_groupid'])['logmstar']\
                .transform(max) == mock_pd['logmstar']        
            grp_censat_new = most_massive_gal_idxs.astype(int)
            mock_pd["ps_grp_censat"] = grp_censat_new

            # Deal with the case where one group has two equally massive galaxies
            groups = mock_pd.groupby('ps_groupid')
            keys = groups.groups.keys()
            groupids = []
            for key in keys:
                group = groups.get_group(key)
                if np.sum(group.ps_grp_censat.values)>1:
                    groupids.append(key)
            
            final_sat_idxs = []
            for key in groupids:
                group = groups.get_group(key)
                cens = group.loc[group.ps_grp_censat.values == 1]
                num_cens = len(cens)
                final_sat_idx = random.sample(list(cens.index.values), num_cens-1)
                # mock_pd.ps_grp_censat.loc[mock_pd.index == final_sat_idx] = 0
                final_sat_idxs.append(final_sat_idx)
            final_sat_idxs = np.hstack(final_sat_idxs)

            mock_pd.loc[final_sat_idxs, 'ps_grp_censat'] = 0
            #

            mock_pd = mock_add_grpcz(mock_pd, grpid_col='ps_groupid', 
                galtype_col='ps_grp_censat', cen_cz_col='cz')
            # Using the same survey definition as in mcmc smf i.e excluding the 
            # buffer
            if mf_type == 'smf':
                mock_pd = mock_pd.loc[(mock_pd.grpcz_cen.values >= min_cz) & \
                    (mock_pd.grpcz_cen.values <= max_cz) & \
                    (mock_pd.M_r.values <= mag_limit) & \
                    (mock_pd.logmstar.values >= mstar_limit)].reset_index(drop=True)
            elif mf_type == 'bmf':
                mock_pd = mock_pd.loc[(mock_pd.grpcz_cen.values >= min_cz) & \
                    (mock_pd.grpcz_cen.values <= max_cz) & \
                    (mock_pd.M_r.values <= mag_limit)].reset_index(drop=True)

            # ## Using best-fit found for old ECO data using optimize_hybridqm_eco,py
            # Mstar_q = 10.39 # Msun/h
            # Mh_q = 14.85 # Msun/h
            # mu = 0.65
            # nu = 0.16

            # ## Using best-fit found for new ECO data using optimize_qm_eco.py 
            # ## for hybrid quenching model
            # Mstar_q = 10.49 # Msun/h
            # Mh_q = 14.03 # Msun/h
            # mu = 0.69
            # nu = 0.148

            # ## Using best-fit found for new ECO data using result from chain 67
            # ## i.e. hybrid quenching model
            # bf_from_last_chain = [10.1942986, 14.5454828, 0.708013630,
            #     0.00722556715]

            # ## 75
            # bf_from_last_chain = [10.215486, 13.987752, 0.753758, 0.025111]
            
            ## Using best-fit found for new ECO data using result from chain 59
            ## i.e. hybrid quenching model which was the last time sigma-M* was
            ## used i.e. stacked_stat = True
            bf_from_last_chain = [10.133745, 13.478087, 0.810922,
                0.043523]

            Mstar_q = bf_from_last_chain[0] # Msun/h**2
            Mh_q = bf_from_last_chain[1] # Msun/h
            mu = bf_from_last_chain[2]
            nu = bf_from_last_chain[3]

            # ## Using best-fit found for new ECO data using optimize_qm_eco.py 
            # ## for halo quenching model
            # Mh_qc = 12.61 # Msun/h
            # Mh_qs = 13.5 # Msun/h
            # mu_c = 0.40
            # mu_s = 0.148

            ## Using best-fit found for new ECO data using result from chain 62
            ## i.e. halo quenching model
            bf_from_last_chain = [11.749165, 12.471502, 1.496924, 0.416936]

            Mh_qc = bf_from_last_chain[0] # Msun/h
            Mh_qs = bf_from_last_chain[1] # Msun/h
            mu_c = bf_from_last_chain[2]
            mu_s = bf_from_last_chain[3]

            # Copied from chain 67
            min_chi2_params = [10.194299, 14.545483, 0.708014, 0.007226] #chi2=35
            max_chi2_params = [10.582321, 14.119958, 0.745622, 0.233953] #chi2=1839
            
            # From chain 61
            min_chi2_params = [10.143908, 13.630966, 0.825897, 0.042685] #chi2=13.66

            if quenching == 'hybrid':
                theta = [Mstar_q, Mh_q, mu, nu]
                f_red_c, f_red_s = hybrid_quenching_model(theta, mock_pd, 
                    'nonvishnu')
            elif quenching == 'halo':
                theta = [Mh_qc, Mh_qs, mu_c, mu_s]
                f_red_c, f_red_s = halo_quenching_model(theta, mock_pd, 
                    'nonvishnu')
            mock_pd = assign_colour_label_mock(f_red_c, f_red_s, mock_pd)

            if mf_type == 'smf':
                logmstar_arr = mock_pd.logmstar.values
                #Measure SMF of mock using diff_smf function
                max_total, phi_total, err_total, counts_total = \
                    diff_smf(logmstar_arr, volume, False)
            elif mf_type == 'bmf':
                logmstar_arr = mock_pd.logmstar.values
                mhi_arr = mock_pd.mhi.values
                logmgas_arr = np.log10(1.4 * mhi_arr)
                logmbary_arr = calc_bary(logmstar_arr, logmgas_arr)
                #Measure BMF of mock using diff_bmf function
                max_total, phi_total, err_total, counts_total = \
                    diff_bmf(logmbary_arr, volume, False)

            phi_total_arr.append(phi_total)

            #Measure blue fraction of galaxies
            f_blue = blue_frac(mock_pd, False, False)
            f_blue_cen_arr.append(f_blue[2])
            f_blue_sat_arr.append(f_blue[3])
    
            #Measure dynamics of red and blue galaxy groups
            if stacked_stat:
                if mf_type == 'smf':
                    red_deltav, red_cen_mstar_sigma, blue_deltav, \
                        blue_cen_mstar_sigma = get_stacked_velocity_dispersion(mock_pd, 'mock')

                    sigma_red = bs(red_cen_mstar_sigma, red_deltav,
                        statistic='std', bins=np.linspace(8.6,11,5))
                    sigma_blue = bs( blue_cen_mstar_sigma, blue_deltav,
                        statistic='std', bins=np.linspace(8.6,11,5))
                    
                    sigma_red = np.log10(sigma_red[0])
                    sigma_blue = np.log10(sigma_blue[0])

                elif mf_type == 'bmf':
                    red_deltav, red_cen_mbary_sigma, blue_deltav, \
                        blue_cen_mbary_sigma = get_stacked_velocity_dispersion(mock_pd, 'mock')

                    sigma_red = bs(red_cen_mbary_sigma, red_deltav,
                        statistic='std', bins=np.linspace(9.1,11,5))
                    sigma_blue = bs( blue_cen_mbary_sigma, blue_deltav,
                        statistic='std', bins=np.linspace(9.1,11,5))
                    
                    sigma_red = np.log10(sigma_red[0])
                    sigma_blue = np.log10(sigma_blue[0])

                mean_mstar_red_arr.append(sigma_red)
                mean_mstar_blue_arr.append(sigma_blue)

            else:
                if mf_type == 'smf':
                    red_sigma, red_cen_mstar_sigma, blue_sigma, \
                        blue_cen_mstar_sigma = get_velocity_dispersion(mock_pd, 'mock')

                    red_sigma = np.log10(red_sigma)
                    blue_sigma = np.log10(blue_sigma)

                    mean_mstar_red = bs(red_sigma, red_cen_mstar_sigma, 
                        statistic=average_of_log, bins=np.linspace(1,2.8,5))
                    mean_mstar_blue = bs(blue_sigma, blue_cen_mstar_sigma, 
                        statistic=average_of_log, bins=np.linspace(1,2.5,5))
                
                elif mf_type == 'bmf':
                    red_sigma, red_cen_mbary_sigma, blue_sigma, \
                        blue_cen_mbary_sigma = get_velocity_dispersion(mock_pd, 'mock')

                    red_sigma = np.log10(red_sigma)
                    blue_sigma = np.log10(blue_sigma)

                    mean_mstar_red = bs(red_sigma, red_cen_mbary_sigma, 
                        statistic=average_of_log, bins=np.linspace(1,3,5))
                    mean_mstar_blue = bs(blue_sigma, blue_cen_mbary_sigma, 
                        statistic=average_of_log, bins=np.linspace(1,3,5))
                
                mean_mstar_red_arr.append(mean_mstar_red[0])
                mean_mstar_blue_arr.append(mean_mstar_blue[0])

    phi_arr_total = np.array(phi_total_arr)
    # phi_arr_red = np.array(phi_arr_red)
    # phi_arr_blue = np.array(phi_arr_blue)

    f_blue_cen_arr = np.array(f_blue_cen_arr)
    f_blue_sat_arr = np.array(f_blue_sat_arr)

    mean_mstar_red_arr = np.array(mean_mstar_red_arr)
    mean_mstar_blue_arr = np.array(mean_mstar_blue_arr)

    phi_total_0 = phi_arr_total[:,0]
    phi_total_1 = phi_arr_total[:,1]
    phi_total_2 = phi_arr_total[:,2]
    phi_total_3 = phi_arr_total[:,3]

    f_blue_cen_0 = f_blue_cen_arr[:,0]
    f_blue_cen_1 = f_blue_cen_arr[:,1]
    f_blue_cen_2 = f_blue_cen_arr[:,2]
    f_blue_cen_3 = f_blue_cen_arr[:,3]

    f_blue_sat_0 = f_blue_sat_arr[:,0]
    f_blue_sat_1 = f_blue_sat_arr[:,1]
    f_blue_sat_2 = f_blue_sat_arr[:,2]
    f_blue_sat_3 = f_blue_sat_arr[:,3]

    mstar_red_cen_0 = mean_mstar_red_arr[:,0]
    mstar_red_cen_1 = mean_mstar_red_arr[:,1]
    mstar_red_cen_2 = mean_mstar_red_arr[:,2]
    mstar_red_cen_3 = mean_mstar_red_arr[:,3]

    mstar_blue_cen_0 = mean_mstar_blue_arr[:,0]
    mstar_blue_cen_1 = mean_mstar_blue_arr[:,1]
    mstar_blue_cen_2 = mean_mstar_blue_arr[:,2]
    mstar_blue_cen_3 = mean_mstar_blue_arr[:,3]

    combined_df = pd.DataFrame({
        'phi_tot_0':phi_total_0, 'phi_tot_1':phi_total_1, 
        'phi_tot_2':phi_total_2, 'phi_tot_3':phi_total_3,
        'f_blue_cen_0':f_blue_cen_0, 'f_blue_cen_1':f_blue_cen_1, 
        'f_blue_cen_2':f_blue_cen_2, 'f_blue_cen_3':f_blue_cen_3,
        'f_blue_sat_0':f_blue_sat_0, 'f_blue_sat_1':f_blue_sat_1, 
        'f_blue_sat_2':f_blue_sat_2, 'f_blue_sat_3':f_blue_sat_3,
        'mstar_red_cen_0':mstar_red_cen_0, 'mstar_red_cen_1':mstar_red_cen_1, 
        'mstar_red_cen_2':mstar_red_cen_2, 'mstar_red_cen_3':mstar_red_cen_3,
        'mstar_blue_cen_0':mstar_blue_cen_0, 'mstar_blue_cen_1':mstar_blue_cen_1, 
        'mstar_blue_cen_2':mstar_blue_cen_2, 'mstar_blue_cen_3':mstar_blue_cen_3})


    # Correlation matrix of phi and deltav colour measurements combined
    corr_mat_colour = combined_df.corr()
    corr_mat_inv_colour = np.linalg.inv(corr_mat_colour.values)  
    err_colour = np.sqrt(np.diag(combined_df.cov()))

    if pca:
        #* Testing SVD
        from scipy.linalg import svd
        from numpy import zeros
        from numpy import diag
        # Singular-value decomposition
        U, s, VT = svd(corr_mat_colour)
        # create m x n Sigma matrix
        sigma_mat = zeros((corr_mat_colour.shape[0], corr_mat_colour.shape[1]))
        # populate Sigma with n x n diagonal matrix
        sigma_mat[:corr_mat_colour.shape[0], :corr_mat_colour.shape[0]] = diag(s)

        ## values in s are eigenvalues #confirmed by comparing s to 
        ## output of np.linalg.eig(C) where the first array is array of 
        ## eigenvalues.
        ## https://towardsdatascience.com/pca-and-svd-explained-with-numpy-5d13b0d2a4d8

        # Equation 10 from Sinha et. al 
        # LHS is actually eigenvalue**2 so need to take the sqrt one more time 
        # to be able to compare directly to values in Sigma since eigenvalues 
        # are squares of singular values 
        # (http://www.math.usm.edu/lambers/cos702/cos702_files/docs/PCA.pdf)
        # https://web.mit.edu/be.400/www/SVD/Singular_Value_Decomposition.htm#:~:text=The%20SVD%20represents%20an%20expansion,up%20the%20columns%20of%20U.
        max_eigen = np.sqrt(np.sqrt(2/(num_mocks*len(box_id_arr))))
        #* Note: for a symmetric matrix, the singular values are absolute values of 
        #* the eigenvalues which means 
        #* max_eigen = np.sqrt(np.sqrt(2/(num_mocks*len(box_id_arr))))
        n_elements = len(s[s>max_eigen])
        VT = VT[:n_elements, :]
        ## reconstruct
        sigma_mat = sigma_mat[:, :n_elements]
        B = U.dot(sigma_mat.dot(VT))
        # print(B)
        ## transform 2 ways (this is how you would transform data, model and sigma
        ## i.e. new_data = data.dot(Sigma) etc.) <- not sure this is correct
        #* Both lines below are equivalent transforms of the matrix BUT to project 
        #* data, model, err in the new space, you need the eigenvectors NOT the 
        #* eigenvalues (sigma_mat) as was used earlier. The eigenvectors are 
        #* VT.T (the right singular vectors) since those have the reduced 
        #* dimensions needed for projection. Data and model should then be 
        #* projected similarly to err_colour below. 
        #* err_colour.dot(sigma_mat) no longer makes sense since that is 
        #* multiplying the error with the eigenvalues. Using sigma_mat only
        #* makes sense in U.dot(sigma_mat) since U and sigma_mat were both derived 
        #* by doing svd on the matrix which is what you're trying to get in the 
        #* new space by doing U.dot(sigma_mat). 
        #* http://www.math.usm.edu/lambers/cos702/cos702_files/docs/PCA.pdf
        # T = U.dot(sigma_mat)
        # print(T)
        # T = corr_mat_colour.dot(VT.T)
        # print(T)

        err_colour_pca = err_colour.dot(VT.T)
        eigenvectors = VT.T

        ## Same as err_colour.dot(sigma_mat)
        # err_colour = err_colour[:n_elements]*sigma_mat.diagonal()

    from matplotlib.legend_handler import HandlerTuple
    import matplotlib.pyplot as plt
    from matplotlib import rc
    from matplotlib import cm

    rc('font', **{'family': 'sans-serif', 'sans-serif': ['Helvetica']}, size=20)
    rc('text', usetex=True)
    rc('text.latex', preamble=r"\usepackage{amsmath}")
    rc('axes', linewidth=2)
    rc('xtick.major', width=4, size=7)
    rc('ytick.major', width=4, size=7)
    rc('xtick.minor', width=2, size=7)
    rc('ytick.minor', width=2, size=7)

    # #* Reduced feature space
    # fig1 = plt.figure()
    # ax1 = fig1.add_subplot(111)
    # cmap = cm.get_cmap('Spectral_r')
    # cax = ax1.matshow(B, cmap=cmap, vmin=-1, vmax=1)
    # plt.gca().invert_yaxis() 
    # plt.gca().xaxis.tick_bottom()
    # plt.colorbar(cax)
    # plt.title('{0}'.format(quenching))
    # plt.show()

    # # #* Reconstructed post-SVD (sub corr_mat_colour for original matrix)
    # fig1 = plt.figure()
    # ax1 = fig1.add_subplot(111)
    # cmap = cm.get_cmap('Spectral_r')
    # cax = ax1.matshow(corr_mat_colour, cmap=cmap, vmin=-1, vmax=1)
    # # cax = ax1.matshow(B, cmap=cmap, vmin=-1, vmax=1)
    # tick_marks = [i for i in range(len(combined_df.columns))]
    # names = [
    # r'$\Phi_1$', r'$\Phi_2$', r'$\Phi_3$', r'$\Phi_4$',
    # r'$fblue\ cen_1$', r'$cen_2$', r'$cen_3$', r'$cen_4$',
    # r'$fblue\ sat_1$', r'$sat_2$', r'$sat_3$', r'$sat_4$',
    # r'$mstar\ red\ grpcen_1$', r'$grpcen_2$', r'$grpcen_3$', r'$grpcen_4$',
    # r'$mstar\ blue\ grpcen_1$', r'$grpcen_2$', r'$grpcen_3$', r'$grpcen_4$',]
    
    # tick_marks=[0, 4, 8, 12, 16]
    # names = [
    #     r"$\boldsymbol\phi$",
    #     r"$\boldsymbol{f_{blue}^{c}}$",
    #     r"$\boldsymbol{f_{blue}^{s}}$",
    #     r"$\boldsymbol{\overline{M_{*,red}^{c}}}$",
    #     r"$\boldsymbol{\overline{M_{*,blue}^{c}}}$"]

    # plt.xticks(tick_marks, names, fontsize=10)#, rotation='vertical')
    # plt.yticks(tick_marks, names, fontsize=10)    
    # plt.gca().invert_yaxis() 
    # plt.gca().xaxis.tick_bottom()
    # plt.colorbar(cax)
    # plt.title('{0}'.format(quenching))
    # plt.show()
    # plt.savefig('/Users/asadm2/Desktop/matrix_eco_smf.pdf')


    # #* Scree plot

    # percentage_variance = []
    # for val in s:
    #     sum_of_eigenvalues = np.sum(s)
    #     percentage_variance.append((val/sum_of_eigenvalues)*100)

    # fig, ax1 = plt.subplots()
    # ax2 = ax1.twinx()
    # ax2.bar(np.arange(1, len(s)+1, 1), percentage_variance, color='#663399',
    #     zorder=5)
    # ax1.scatter(np.arange(1, len(s)+1, 1), s, c='orange', s=50, zorder=10)
    # ax1.plot(np.arange(1, len(s)+1, 1), s, 'k--', zorder=10)
    # ax1.hlines(max_eigen, 0, 20, colors='orange', zorder=10, lw=2)
    # ax1.set_xlabel('Component number')
    # ax1.set_ylabel('Singular values')
    # ax2.set_ylabel('Percentage of variance')
    # ax1.set_zorder(ax2.get_zorder()+1)
    # ax1.set_frame_on(False)
    # ax1.set_xticks(np.arange(1, len(s)+1, 1))
    # plt.show()

    ############################################################################
    # #* Observable plots for paper
    # #* Total SMFs from mocks and data for paper

    data = combined_df.values[:,:4]
    max_total = total_data[0]

    upper_bound = np.nanmean(data, axis=0) + \
        np.nanstd(data, axis=0)
    lower_bound = np.nanmean(data, axis=0) - \
        np.nanstd(data, axis=0)

    phi_max = []
    phi_min = []
    for idx in range(len(upper_bound)):
        idxs = np.where(np.logical_and(data.T[idx]
            >=lower_bound[idx], data.T[idx]<=upper_bound[idx]))
        nums = data.T[idx][idxs]
        phi_min.append(min(nums))
        phi_max.append(max(nums))

    phi_max = np.array(phi_max)
    phi_min = np.array(phi_min)

    midpoint_phi_err = -((phi_max * phi_min) ** 0.5)
    phi_data_midpoint_diff = 10**total_data[1] - 10**midpoint_phi_err 

    fig1 = plt.figure()

    # mt = plt.fill_between(x=max_total, y1=np.log10(10**phi_min + phi_data_midpoint_diff), 
    #     y2=np.log10(10**phi_max + phi_data_midpoint_diff), color='silver', alpha=0.4)

    mt = plt.fill_between(x=max_total, y1=total_data[1]+sigma_average[:4], 
        y2=total_data[1]-sigma_average[:4], color='silver', alpha=0.4)

    # mt = plt.fill_between(x=max_total, y1=phi_max, 
    #     y2=phi_min, color='silver', alpha=0.4)
    dt_used = plt.scatter(total_data[0], total_data[1],
        color='k', s=150, zorder=10, marker='^')
    dt_latest = plt.scatter(smf_new[0], smf_new[1],
        color='maroon', s=150, zorder=10, marker='^')

    if mf_type == 'smf':
        plt.xlabel(r'\boldmath$\log M_\star \left[\mathrm{M_\odot}\, \mathrm{h}^{-2} \right]$', fontsize=20)
    elif mf_type == 'bmf':
        plt.xlabel(r'\boldmath$\log\ M_b \left[\mathrm{M_\odot}\, \mathrm{h}^{-2} \right]$', fontsize=20)

    plt.ylabel(r'\boldmath$\Phi \left[\mathrm{dlogM}\,\mathrm{Mpc}^{-3}\,\mathrm{h}^{3} \right]$', fontsize=20)

    plt.legend([(dt_used), (dt_latest), (mt)], ['ECO used', 'ECO latest','Mocks'],
        handler_map={tuple: HandlerTuple(ndivide=2, pad=0.3)}, loc='lower left', prop={'size':20})
    plt.minorticks_on()
    if mf_type == 'smf':
        plt.savefig('/Users/asadm2/Documents/Grad_School/Research/Papers/RESOLVE_Statistics_paper/Figures/eco_smf_total_offsetmocks.pdf', 
            bbox_inches="tight", dpi=1200)
    elif mf_type == 'bmf':
        plt.savefig('/Users/asadm2/Documents/Grad_School/Research/Papers/RESOLVE_Statistics_paper/Figures/eco_bmf_total.pdf', 
            bbox_inches="tight", dpi=1200)
    plt.show()

    # # #* Blue fraction from mocks and data for paper

    data_cen = combined_df.values[:,4:8]
    data_sat = combined_df.values[:,8:12]

    upper_bound = np.nanmean(data_cen, axis=0) + \
        np.nanstd(data_cen, axis=0)
    lower_bound = np.nanmean(data_cen, axis=0) - \
        np.nanstd(data_cen, axis=0)

    cen_max = []
    cen_min = []
    for idx in range(len(upper_bound)):
        idxs = np.where(np.logical_and(data_cen.T[idx]
            >=lower_bound[idx], data_cen.T[idx]<=upper_bound[idx]))
        nums = data_cen.T[idx][idxs]
        cen_min.append(min(nums))
        cen_max.append(max(nums))

    upper_bound = np.nanmean(data_sat, axis=0) + \
        np.nanstd(data_sat, axis=0)
    lower_bound = np.nanmean(data_sat, axis=0) - \
        np.nanstd(data_sat, axis=0)

    sat_max = []
    sat_min = []
    for idx in range(len(upper_bound)):
        idxs = np.where(np.logical_and(data_sat.T[idx]
            >=lower_bound[idx], data_sat.T[idx]<=upper_bound[idx]))
        nums = data_sat.T[idx][idxs]
        sat_min.append(min(nums))
        sat_max.append(max(nums))

    cen_max = np.array(cen_max)
    cen_min = np.array(cen_min)
    sat_max = np.array(sat_max)
    sat_min = np.array(sat_min)

    midpoint_cen_err = (cen_max * cen_min) ** 0.5
    midpoint_sat_err = (sat_max * sat_min) ** 0.5
    cen_data_midpoint_diff = f_blue_data[2] - midpoint_cen_err 
    sat_data_midpoint_diff = f_blue_data[3] - midpoint_sat_err

    fig2 = plt.figure()

    #* Points not truly in the middle like in next figure. They're just shifted.
    # mt_cen = plt.fill_between(x=f_blue_data[0], y1=cen_max + (f_blue_data[2] - cen_max), 
    #     y2=cen_min + (f_blue_data[2] - cen_min) - (np.array(cen_max) - np.array(cen_min)), color='rebeccapurple', alpha=0.4)
    # mt_sat = plt.fill_between(x=f_blue_data[0], y1=sat_max + (f_blue_data[3] - sat_max), 
    #     y2=sat_min + (f_blue_data[3] - sat_min) - (np.array(sat_max) - np.array(sat_min)), color='goldenrod', alpha=0.4)

    #* Used this when only had one df instead of average of 100
    # mt_cen = plt.fill_between(x=f_blue_data[0], y1=cen_max + cen_data_midpoint_diff, 
    #     y2=cen_min + cen_data_midpoint_diff, color='rebeccapurple', alpha=0.4)
    # mt_sat = plt.fill_between(x=f_blue_data[0], y1=sat_max + sat_data_midpoint_diff, 
    #     y2=sat_min + sat_data_midpoint_diff, color='goldenrod', alpha=0.4)

    mt_cen = plt.fill_between(x=f_blue_data[0], y1=f_blue_data[2]+sigma_average[4:8], 
        y2=f_blue_data[2]-sigma_average[4:8], color='rebeccapurple', alpha=0.4)
    mt_sat = plt.fill_between(x=f_blue_data[0], y1=f_blue_data[3]+sigma_average[8:12], 
        y2=f_blue_data[3]-sigma_average[8:12], color='goldenrod', alpha=0.4)

    dt_cen_used = plt.scatter(f_blue_data[0], f_blue_data[2],
        color='rebeccapurple', s=150, zorder=10, marker='^')
    dt_sat_used = plt.scatter(f_blue_data[0], f_blue_data[3],
        color='goldenrod', s=150, zorder=10, marker='^')

    dt_cen_latest = plt.scatter(fblue_new[0], fblue_new[2],
        color='midnightblue', s=150, zorder=10, marker='^')
    dt_sat_latest = plt.scatter(fblue_new[0], fblue_new[3],
        color='orange', s=150, zorder=10, marker='^')

    if mf_type == 'smf':
        plt.xlabel(r'\boldmath$\log M_\star \left[\mathrm{M_\odot}\, \mathrm{h}^{-2} \right]$', fontsize=20)
    elif mf_type == 'bmf':
        plt.xlabel(r'\boldmath$\log M_b \left[\mathrm{M_\odot}\, \mathrm{h}^{-2} \right]$', fontsize=20)
    plt.ylabel(r'\boldmath$f_{blue}$', fontsize=20)
    plt.ylim(0,1)
    # plt.title(r'Blue fractions from mocks and data')
    plt.legend([dt_cen_used, dt_sat_used, dt_cen_latest, dt_sat_latest, mt_cen, mt_sat], 
        ['ECO cen used', 'ECO sat used', 'ECO cen latest', 'ECO sat latest', 'Mocks cen', 'Mocks sat'],
        handler_map={tuple: HandlerTuple(ndivide=2, pad=0.3)}, loc='upper right', prop={'size':17})
    plt.minorticks_on()
    if mf_type == 'smf':
        plt.savefig('/Users/asadm2/Documents/Grad_School/Research/Papers/RESOLVE_Statistics_paper/Figures/eco_fblue_offsetmocks.pdf', 
            bbox_inches="tight", dpi=1200)
    elif mf_type == 'bmf':
        plt.savefig('/Users/asadm2/Documents/Grad_School/Research/Papers/RESOLVE_Statistics_paper/Figures/eco_fblue_bary.pdf', 
            bbox_inches="tight", dpi=1200)
    plt.show()


    # #* Velocity dispersion from mocks and data for paper

    bins_red=np.linspace(1,2.8,5)
    bins_blue=np.linspace(1,2.5,5)
    bins_red = 0.5 * (bins_red[1:] + bins_red[:-1])
    bins_blue = 0.5 * (bins_blue[1:] + bins_blue[:-1])

    data_red = combined_df.values[:,12:16]
    data_blue = combined_df.values[:,16:20]

    upper_bound = np.nanmean(data_red, axis=0) + \
        np.nanstd(data_red, axis=0)
    lower_bound = np.nanmean(data_red, axis=0) - \
        np.nanstd(data_red, axis=0)

    red_max = []
    red_min = []
    for idx in range(len(upper_bound)):
        idxs = np.where(np.logical_and(data_red.T[idx]
            >=lower_bound[idx], data_red.T[idx]<=upper_bound[idx]))
        nums = data_red.T[idx][idxs]
        red_min.append(min(nums))
        red_max.append(max(nums))

    upper_bound = np.nanmean(data_blue, axis=0) + \
        np.nanstd(data_blue, axis=0)
    lower_bound = np.nanmean(data_blue, axis=0) - \
        np.nanstd(data_blue, axis=0)

    blue_max = []
    blue_min = []
    for idx in range(len(upper_bound)):
        idxs = np.where(np.logical_and(data_blue.T[idx]
            >=lower_bound[idx], data_blue.T[idx]<=upper_bound[idx]))
        nums = data_blue.T[idx][idxs]
        blue_min.append(min(nums))
        blue_max.append(max(nums))

    red_max = np.array(red_max)
    red_min = np.array(red_min)
    blue_max = np.array(blue_max)
    blue_min = np.array(blue_min)

    midpoint_red_err = (red_max * red_min) ** 0.5
    midpoint_blue_err = (blue_max * blue_min) ** 0.5
    red_data_midpoint_diff = 10**mean_mstar_red_data[0] - 10**midpoint_red_err 
    blue_data_midpoint_diff = 10**mean_mstar_blue_data[0] - 10**midpoint_blue_err

    fig3 = plt.figure()
    # mt_red = plt.fill_between(x=bins_red, y1=np.log10(np.abs(10**red_min + red_data_midpoint_diff)), 
    #     y2=np.log10(10**red_max + red_data_midpoint_diff), color='indianred', alpha=0.4)
    # mt_blue = plt.fill_between(x=bins_blue, y1=np.log10(10**blue_min + blue_data_midpoint_diff), 
    #     y2=np.log10(10**blue_max + blue_data_midpoint_diff), color='cornflowerblue', alpha=0.4)

    mt_red = plt.fill_between(x=bins_red, y1=mean_mstar_red_data[0]+sigma_average[12:16], 
        y2=mean_mstar_red_data[0]-sigma_average[12:16], color='indianred', alpha=0.4)
    mt_blue = plt.fill_between(x=bins_blue, y1=mean_mstar_blue_data[0]+sigma_average[16:20], 
        y2=mean_mstar_blue_data[0]-sigma_average[16:20], color='cornflowerblue', alpha=0.4)

    dt_red = plt.scatter(bins_red, mean_mstar_red_data[0], 
        color='indianred', s=150, zorder=10, marker='^')
    dt_blue = plt.scatter(bins_blue, mean_mstar_blue_data[0],
        color='cornflowerblue', s=150, zorder=10, marker='^')

    dt_red_latest = plt.scatter(bins_red, mstar_red_new[0], 
        color='maroon', s=150, zorder=10, marker='^')
    dt_blue_latest = plt.scatter(bins_blue, mstar_blue_new[0],
        color='darkblue', s=150, zorder=10, marker='^')

    plt.xlabel(r'\boldmath$\log \sigma \left[\mathrm{km\ s^{-1}} \right]$', fontsize=20)
    if mf_type == 'smf':
        plt.ylabel(r'\boldmath$\langle\log M_{*, group\ cen}\rangle \left[\mathrm{M_\odot}\, \mathrm{h}^{-2} \right]$',fontsize=20)
        # plt.ylabel(r'\boldmath$\overline{\log_{10}\ M_{*, group\ cen}} \left[\mathrm{M_\odot}\, \mathrm{h}^{-2} \right]$',fontsize=20)
    elif mf_type == 'bmf':
        plt.ylabel(r'\boldmath$\langle\log M_{b, group\ cen}\rangle \left[\mathrm{M_\odot}\, \mathrm{h}^{-2} \right]$',fontsize=20)
    # plt.title(r'Velocity dispersion from mocks and data')
    plt.legend([(dt_red, dt_blue), (dt_red_latest, dt_blue_latest), (mt_red, mt_blue)], 
        ['ECO used','ECO latest', 'Mocks'],
        handler_map={tuple: HandlerTuple(ndivide=2, pad=0.3)}, loc='upper left', 
        prop={'size':20})
    plt.minorticks_on()
    if mf_type == 'smf':
        plt.savefig('/Users/asadm2/Documents/Grad_School/Research/Papers/RESOLVE_Statistics_paper/Figures/eco_avmstar_offsetmocks.pdf', 
            bbox_inches="tight", dpi=1200)
    elif mf_type == 'bmf':
        plt.savefig('/Users/asadm2/Documents/Grad_School/Research/Papers/RESOLVE_Statistics_paper/Figures/eco_avmstar_bary.pdf', 
            bbox_inches="tight", dpi=1200)
    plt.show()

    ############################################################################
    ## Stacked sigma from mocks and data for paper
    if mf_type == 'smf':
        bin_min = 8.6
    elif mf_type == 'bmf':
        bin_min = 9.0
    bins_red=np.linspace(bin_min,10.8,5)
    bins_blue=np.linspace(bin_min,10.8,5)
    bins_red = 0.5 * (bins_red[1:] + bins_red[:-1])
    bins_blue = 0.5 * (bins_blue[1:] + bins_blue[:-1])

    data_red = combined_df.values[:,20:24]
    data_blue = combined_df.values[:,24:28]

    upper_bound = np.nanmean(data_red, axis=0) + \
        np.nanstd(data_red, axis=0)
    lower_bound = np.nanmean(data_red, axis=0) - \
        np.nanstd(data_red, axis=0)

    red_max = []
    red_min = []
    for idx in range(len(upper_bound)):
        idxs = np.where(np.logical_and(data_red.T[idx]
            >=lower_bound[idx], data_red.T[idx]<=upper_bound[idx]))
        nums = data_red.T[idx][idxs]
        red_min.append(min(nums))
        red_max.append(max(nums))

    upper_bound = np.nanmean(data_blue, axis=0) + \
        np.nanstd(data_blue, axis=0)
    lower_bound = np.nanmean(data_blue, axis=0) - \
        np.nanstd(data_blue, axis=0)

    blue_max = []
    blue_min = []
    for idx in range(len(upper_bound)):
        idxs = np.where(np.logical_and(data_blue.T[idx]
            >=lower_bound[idx], data_blue.T[idx]<=upper_bound[idx]))
        nums = data_blue.T[idx][idxs]
        blue_min.append(min(nums))
        blue_max.append(max(nums))

    red_max = np.array(red_max)
    red_min = np.array(red_min)
    blue_max = np.array(blue_max)
    blue_min = np.array(blue_min)

    midpoint_red_err = (red_max * red_min) ** 0.5
    midpoint_blue_err = (blue_max * blue_min) ** 0.5
    red_data_midpoint_diff = 10**sigma_red_data - 10**midpoint_red_err
    blue_data_midpoint_diff = 10**sigma_blue_data - 10**midpoint_blue_err

    fig3 = plt.figure()
    # mt_red = plt.fill_between(x=bins_red, y1=np.log10(np.abs(10**red_min + red_data_midpoint_diff)), 
    #     y2=np.log10(10**red_max + red_data_midpoint_diff), color='indianred', alpha=0.4)
    # mt_blue = plt.fill_between(x=bins_blue, y1=np.log10(10**blue_min + blue_data_midpoint_diff), 
    #     y2=np.log10(10**blue_max + blue_data_midpoint_diff), color='cornflowerblue', alpha=0.4)

    mt_red = plt.fill_between(x=bins_red, y1=sigma_red_data+sigma_average[20:24], 
        y2=sigma_red_data-sigma_average[20:24], color='indianred', alpha=0.4)
    mt_blue = plt.fill_between(x=bins_blue, y1=sigma_blue_data+sigma_average[24:28], 
        y2=sigma_blue_data-sigma_average[24:28], color='cornflowerblue', alpha=0.4)

    dt_red = plt.scatter(bins_red, sigma_red_data, 
        color='indianred', s=150, zorder=10, marker='^')
    dt_blue = plt.scatter(bins_blue, sigma_blue_data,
        color='cornflowerblue', s=150, zorder=10, marker='^')

    dt_red_latest = plt.scatter(bins_red, sigma_red_new, 
        color='maroon', s=150, zorder=10, marker='^')
    dt_blue_latest = plt.scatter(bins_blue, sigma_blue_new,
        color='darkblue', s=150, zorder=10, marker='^')

    plt.ylabel(r'\boldmath$\log \sigma \left[\mathrm{km\ s^{-1}} \right]$', fontsize=20)
    if mf_type == 'smf':
        plt.xlabel(r'\boldmath$\log M_{*, group\ cen} \left[\mathrm{M_\odot}\, \mathrm{h}^{-2} \right]$',fontsize=20)
    elif mf_type == 'bmf':
        plt.xlabel(r'\boldmath$\log M_{b, group\ cen} \left[\mathrm{M_\odot}\, \mathrm{h}^{-2} \right]$',fontsize=20)
    plt.legend([(dt_red, dt_blue), (dt_red_latest, dt_blue_latest), (mt_red, mt_blue)], 
        ['ECO used', 'ECO latest', 'Mocks'],
        handler_map={tuple: HandlerTuple(ndivide=2, pad=0.3)}, loc='lower right', 
        prop={'size':20})
    plt.minorticks_on()
    if mf_type == 'smf':
        plt.savefig('/Users/asadm2/Documents/Grad_School/Research/Papers/RESOLVE_Statistics_paper/Figures/eco_vdisp_offsetmocks.pdf', 
            bbox_inches="tight", dpi=1200)
    elif mf_type == 'bmf':
        plt.savefig('/Users/asadm2/Documents/Grad_School/Research/Papers/RESOLVE_Statistics_paper/Figures/eco_vdisp_bary.pdf', 
            bbox_inches="tight", dpi=1200)

    plt.show()

    if pca:
        return err_colour_pca, eigenvectors, n_elements
    else:
        return err_colour, corr_mat_inv_colour


global model_init
global survey
global mf_type
global quenching
global path_to_data
global level
global stacked_stat
global pca
global new_chain

rseed = 12
np.random.seed(rseed)
level = "group"
stacked_stat = "both"
pca = True
new_chain = True

survey = args.survey
machine = args.machine
nproc = args.nproc
nwalkers = args.nwalkers
nsteps = args.nsteps
mf_type = args.mf_type
quenching = args.quenching

dict_of_paths = cwpaths.cookiecutter_paths()
path_to_raw = dict_of_paths['raw_dir']
path_to_proc = dict_of_paths['proc_dir']
path_to_external = dict_of_paths['ext_dir']
path_to_data = dict_of_paths['data_dir']

if machine == 'bender':
    halo_catalog = '/home/asadm2/.astropy/cache/halotools/halo_catalogs/'\
                'vishnu/rockstar/vishnu_rockstar_test.hdf5'
elif machine == 'mac':
    halo_catalog = path_to_raw + 'vishnu_rockstar_test.hdf5'

if survey == 'eco':
    if mf_type == 'smf':
        catl_file = path_to_proc + \
            "gal_group_eco_stellar_buffer_volh1_dr3.hdf5"
    elif mf_type == 'bmf':
        catl_file = path_to_proc + \
            "gal_group_eco_bary_buffer_volh1_dr3.hdf5"    
    else:
        print("Incorrect mass function chosen")
elif survey == 'resolvea' or survey == 'resolveb':
    catl_file = path_to_raw + "resolve/RESOLVE_liveJune2018.csv"

if survey == 'eco':
    path_to_mocks = path_to_data + 'mocks/m200b/eco/'
elif survey == 'resolvea':
    path_to_mocks = path_to_external + 'RESOLVE_A_mvir_catls/'
elif survey == 'resolveb':
    path_to_mocks = path_to_external + 'RESOLVE_B_mvir_catls/'

print('Reading catalog') #No Mstar cut needed as catl_file already has it
catl, volume, z_median = read_data_catl(catl_file, survey)

print('Assigning colour label to data')
catl = assign_colour_label_data(catl)