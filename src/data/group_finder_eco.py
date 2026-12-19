"""
{This script runs group finder on ECO data after having applied M* and cz cuts.}
"""

from cosmo_utils.utils import work_paths as cwpaths
from scipy.interpolate import interp1d
from tqdm import tqdm
import pandas as pd
import numpy as np
import subprocess
import os

__author__ = '{Mehnaaz Asad}'


def group_finding(mock_pd, mock_zz_file, param_dict, file_ext='csv'):
    """
    Runs the group finder `FoF` on the file, and assigns galaxies to
    galaxy groups
    Parameters
    -----------
    mock_pd: pandas DataFrame
        DataFrame with positions, velocities, and more for the
        galaxies that made it into the catalogue
    mock_zz_file: string
        path to the galaxy catalogue
    param_dict: python dictionary
        dictionary with `project` variables
    file_ext: string, optional (default = 'csv')
        file extension for the FoF file products
    Returns
    -----------
    mockgal_pd_merged: pandas DataFrame
        DataFrame with the info on each mock galaxy + their group properties
    mockgroup_pd: pandas DataFrame
        DataFrame with the info on each mock galaxy group
    """
    ## Constants
    if param_dict['verbose']:
        print('Group Finding ....')
    # Speed of light - in km/s
    speed_c = param_dict['c']
    ##
    ## Running FoF
    # File prefix

    # Defining files for FoF output and Mock coordinates
    fof_file        = '{0}.galcatl_fof.{1}'.format(mock_zz_file, file_ext)
    grep_file       = '{0}.galcatl_grep.{1}'.format(mock_zz_file, file_ext)
    grep_g_file     = '{0}.galcatl_grep_g.{1}'.format(mock_zz_file, file_ext)
    mock_coord_path = '{0}.galcatl_radeccz.{1}'.format(mock_zz_file, file_ext)
    ## RA-DEC-CZ file
    if mf_type == "smf":
        mock_coord_pd = mock_pd[['ra','dec','cz','logmstar']].to_csv(mock_coord_path, sep=' ', header=None, index=False)
    #* not sure the line below is necessary since cen/sat designation happens later in the group mass assignment function depending on whether smf or bmf is used
    elif mf_type == "bmf":
        mock_coord_pd = mock_pd[['ra','dec','cz','logmbary_a23']].to_csv(mock_coord_path, sep=' ', header=None, index=False)
    # cu.File_Exists(mock_coord_path)
    ## Creating `FoF` command and executing it
    fof_exe = '/Users/asadm2/Documents/Grad_School/Research/Repositories/resolve_statistics/src/fof/fof9_ascii'
    # cu.File_Exists(fof_exe)
    # FoF command
    print("this is the grep file {0}".format(grep_file))
    fof_str = '{0} {1} {2} {3} {4} {5} {6} {7} > {8}'
    fof_arr = [ fof_exe,
                param_dict['survey_vol'],
                param_dict['zmin'],
                param_dict['zmax'],
                param_dict['l_perp'],
                param_dict['l_para'],
                param_dict['nmin'],
                mock_coord_path,
                fof_file]
    fof_cmd = fof_str.format(*fof_arr)
    # Executing command
    if param_dict['verbose']:
        print(fof_cmd)
    subprocess.call(fof_cmd, shell=True)
    ##
    ## Parsing `fof_file` - Galaxy and Group files
    gal_cmd   = 'grep G -v {0} > {1}'.format(fof_file, grep_file)
    group_cmd = 'grep G    {0} > {1}'.format(fof_file, grep_g_file)
    # Running commands
    if param_dict['verbose']:
        print(gal_cmd  )
        print(group_cmd)
    subprocess.call(gal_cmd  , shell=True)
    subprocess.call(group_cmd, shell=True)
    ##
    ## Extracting galaxy and group information
    # Column names
    gal_names   = ['groupid', 'galid', 'ra', 'dec', 'z', 'CS']
    group_names = [ 'G', 'groupid', 'cen_ra', 'cen_dec', 'cen_z', 'ngals',\
                    'sigma_v', 'rproj']
    # Pandas DataFrames
    # Galaxies
    grep_pd = pd.read_csv(grep_file, sep='\s+', header=None, names=gal_names,
        index_col='galid').sort_index()
    grep_pd.index.name = None
    # Converting redshift to velocity
    grep_pd.loc[:,'cz'] = grep_pd['z'] * speed_c
    grep_pd = grep_pd.drop('z', axis=1)
    # Galaxy groups
    mockgroup_pd = pd.read_csv(grep_g_file, sep='\s+', header=None,
        names=group_names)
    # Group centroid velocity
    mockgroup_pd.loc[:,'cen_cz'] = mockgroup_pd['cen_z'] * speed_c
    mockgroup_pd = mockgroup_pd.drop('cen_z', axis=1)
    mockgroup_pd = mockgroup_pd.drop('G', axis=1)
    ## Joining the 2 datasets for galaxies
    mockgal_pd_merged = pd.concat([mock_pd, grep_pd['groupid']], axis=1)
    # Removing `1` from `groupid`
    mockgroup_pd.loc     [:,'groupid'] -= 1
    mockgal_pd_merged.loc[:,'groupid'] -= 1
    ## Removing FoF files
    if param_dict['verbose']:
        print('Removing group-finding related files')
    os.remove(fof_file)
    os.remove(grep_file)
    os.remove(grep_g_file)
    os.remove(mock_coord_path)
    if param_dict['verbose']:
        print('Group Finding ....Done')

    return mockgal_pd_merged, mockgroup_pd

def abundance_matching_f(dict1, dict2, dict1_names=None, dict2_names=None,
    volume1=None, volume2=None, reverse=True, dens1_opt=False,
    dens2_opt=False):
    """
    Performs abundance matching based on two quantities (dict1 and dict2).
    It assigns values from `dict2` to elements in `dict1`.
    Parameters
    ----------
    dict1: dictionary_like, or array_like
        Dictionary or array-like object of property 1
        If `dens1_opt == True`:
            - Object is a dictionary consisting of the following keys:
                - 'dict1_names': shape (2,)
                - Order of `dict1_names`: [var1_value, dens1_value]
        else:
            - Object is a 1D array or list
            - Density must be calculated for var2
    dict2: dictionary_like, or array_like
        Dictionary or array-like object of property 2
        If `dens2_opt == True`:
            - Object is a dictionary consisting of the following keys:
                - 'dict2_names': shape (2,)
                - Order of `dict2_names`: [var2_value, dens2_value]
        else:
            - Object is a 1D array or list
            - Density must be calculated for var2
    dict1_names: NoneType, or array_list with shape (2,), optional (def: None)
        names of the `dict1` keys, in order of [var1_value, dens1_value]
    dict2_names: NoneType, or array_list with shape (2,), optional (def: None)
        names of the `dict2` keys, in order of [var2_value, dens2_value]
    volume1: NoneType or float, optional (default = None)
        Volume of the 1st variable `var1`
        Required if `dens1_opt == False`
    volume2: NoneType or float, optional (default = None)
        Volume of the 2nd variable `var2`
        Required if `dens2_opt == False`
    reverse: boolean
        Determines the relation between var1 and var2.
        - reverse==True: var1 increases with increasing var2
        - reverse==False: var1 decreases with increasing var2
    dens1_opt: boolean, optional (default = False)
        - If 'True': density is already provided as key for `dict1`
        - If 'False': density must me calculated
        - `dict1_names` must be provided and have length (2,)
    dens2_opt: boolean, optional (default = False)
        - If 'True': density is already provided as key for `dict2`
        - If 'False': density must me calculated
        - `dict2_names` must be provided and have length (2,)
    Returns
    -------
    var1_ab: array_like
        numpy.array of elements matching those of `dict1`, after matching with
        dict2.
    """
    ## Checking input parameters
    # 1st property
    if dens1_opt:
        assert(len(dict1_names) == 2)
        var1  = np.array(dict1[dict1_names[0]])
        dens1 = np.array(dict1[dict1_names[1]])
    else:
        var1        = np.array(dict1)
        assert(volume1 != None)
        ## Calculating Density for `var1`
        if reverse:
            ncounts1 = np.array([np.where(var1<xx)[0].size for xx in var1])+1
        else:
            ncounts1 = np.array([np.where(var1>xx)[0].size for xx in var1])+1
        dens1 = ncounts1.astype(float)/volume1
    # 2nd property
    if dens2_opt:
        assert(len(dict2_names) == 2)
        var2  = np.array(dict2[dict2_names[0]])
        dens2 = np.array(dict2[dict2_names[1]])
    else:
        var2        = np.array(dict2)
        assert(volume2 != None)
        ## Calculating Density for `var1`
        if reverse:
            ncounts2 = np.array([np.where(var2<xx)[0].size for xx in var2])+1
        else:
            ncounts2 = np.array([np.where(var2>xx)[0].size for xx in var2])+1
        dens2 = ncounts2.astype(float)/volume2
    ##
    ## Interpolating densities and values
    interp_var2 = interp1d(dens2, var2, bounds_error=True,assume_sorted=False)
    # Value assignment
    var1_ab = np.array([interp_var2(xx) for xx in dens1])

    return var1_ab

def group_mass_assignment(mockgal_pd, mockgroup_pd, param_dict):
    """
    Assigns a theoretical halo mass to the group based on a group property
    Parameters
    -----------
    mockgal_pd: pandas DataFrame
        DataFrame containing information for each mock galaxy.
        Includes galaxy properties + group ID
    mockgroup_pd: pandas DataFrame
        DataFame containing information for each galaxy group
    param_dict: python dictionary
        dictionary with `project` variables

    Returns
    -----------
    mockgal_pd_new: pandas DataFrame
        Original info + abundance matched mass of the group, M_group
    mockgroup_pd_new: pandas DataFrame
        Original info of `mockgroup_pd' + abundance matched mass, M_group
    """
    ## Constants
    if param_dict['verbose']:
        print('Group Mass Assign. ....')
    ## Copies of DataFrames
    gal_pd   = mockgal_pd.copy()
    group_pd = mockgroup_pd.copy()

    ## Constants
    Cens     = int(1)
    Sats     = int(0)
    n_gals   = len(gal_pd  )
    n_groups = len(group_pd)
    ## Type of abundance matching
    if param_dict['catl_type'] == 'mr':
        prop_gal    = 'M_r'
        reverse_opt = True
    elif param_dict['catl_type'] == 'mstar':
        prop_gal    = 'logmstar'
        reverse_opt = False
    elif param_dict['catl_type'] == 'mbary':
        prop_gal    = 'logmbary_a23'
        reverse_opt = False
    # Absolute value of `prop_gal`
    prop_gal_abs = prop_gal + '_abs'
    ##
    ## Selecting only a `few` columns
    # Galaxies
    gal_pd = gal_pd.loc[:,[prop_gal, 'ps_groupid']]
    # Groups
    group_pd = group_pd[['ngals']]
    ##
    ## Total `prop_gal` for groups
    group_prop_arr = [[] for x in range(n_groups)]
    ## Looping over galaxy groups
    # Mstar-based
    if param_dict['catl_type'] == 'mstar':
        for group_zz in tqdm(range(n_groups)):
            ## Stellar mass
            group_prop = gal_pd.loc[gal_pd['ps_groupid']==group_zz, prop_gal]
            group_log_prop_tot = np.log10(np.sum(10**group_prop))
            ## Saving to array
            group_prop_arr[group_zz] = group_log_prop_tot
    elif param_dict['catl_type'] == 'mbary':
        for group_zz in tqdm(range(n_groups)):
            ## Baryonic mass
            group_prop = gal_pd.loc[gal_pd['ps_groupid']==group_zz, prop_gal]
            group_log_prop_tot = np.log10(np.sum(10**group_prop))
            ## Saving to array
            group_prop_arr[group_zz] = group_log_prop_tot

    # Luminosity-based
    elif param_dict['catl_type'] == 'mr':
        for group_zz in tqdm(range(n_groups)):
            ## Total abs. magnitude of the group
            group_prop = gal_pd.loc[gal_pd['groupid']==group_zz, prop_gal]
            group_prop_tot = Mr_group_calc(group_prop)
            ## Saving to array
            group_prop_arr[group_zz] = group_prop_tot
    ##
    ## Saving to DataFrame
    group_prop_arr            = np.asarray(group_prop_arr)
    group_pd.loc[:, prop_gal] = group_prop_arr
    if param_dict['verbose']:
        print('Calculating group masses...Done')
    ##
    ## --- Halo Abundance Matching --- ##
    ## Mass function for given cosmology
    path_to_hmf = '/Users/asadm2/Documents/Grad_School/Research/Repositories/resolve_statistics/data/external/Planck_H0_100.0_HMF_warren.csv'

    hmf_pd = pd.read_csv(path_to_hmf, sep=',')

    ## Halo mass
    Mh_ab = abundance_matching_f(group_prop_arr,
                                    hmf_pd,
                                    volume1=param_dict['survey_vol'],
                                    reverse=reverse_opt,
                                    dict2_names=['logM', 'ngtm'],
                                    dens2_opt=True)
    # Assigning to DataFrame
    group_pd.loc[:, 'M_group'] = Mh_ab
    ###
    ### ---- Galaxies ---- ###
    # Adding `M_group` to galaxy catalogue
    gal_pd = pd.merge(gal_pd, group_pd[['M_group', 'ngals']],
                        how='left', left_on='ps_groupid', right_index=True)
    # Renaming `ngals` column
    gal_pd = gal_pd.rename(columns={'ngals':'g_ngal'})
    #
    # Selecting `central` and `satellite` galaxies
    gal_pd.loc[:, prop_gal_abs] = np.abs(gal_pd[prop_gal])
    gal_pd.loc[:, 'g_galtype']  = np.ones(n_gals).astype(int)*Sats
    g_galtype_groups            = np.ones(n_groups)*Sats
    ##
    ## Looping over galaxy groups
    for zz in tqdm(range(n_groups)):
        gals_g = gal_pd.loc[gal_pd['ps_groupid']==zz]
        ## Determining group galaxy type
        gals_g_max = gals_g.loc[gals_g[prop_gal_abs]==gals_g[prop_gal_abs].max()]
        g_galtype_groups[zz] = int(np.random.choice(gals_g_max.index.values))
    g_galtype_groups = np.asarray(g_galtype_groups).astype(int)
    ## Assigning group galaxy type
    gal_pd.loc[g_galtype_groups, 'g_galtype'] = Cens
    ##
    ## Dropping columns
    # Galaxies
    gal_col_arr = [prop_gal, prop_gal_abs, 'ps_groupid']
    gal_pd      = gal_pd.drop(gal_col_arr, axis=1)
    # Groups
    group_col_arr = ['ngals']
    group_pd      = group_pd.drop(group_col_arr, axis=1)
    ##
    ## Merging to original DataFrames
    # Galaxies
    mockgal_pd_new = pd.merge(mockgal_pd, gal_pd, how='left', left_index=True,
        right_index=True)
    # Groups
    mockgroup_pd_new = pd.merge(mockgroup_pd, group_pd, how='left',
        left_index=True, right_index=True)
    if param_dict['verbose']:
        print('Group Mass Assign. ....Done')

    return mockgal_pd_new, mockgroup_pd_new

def pandas_df_to_hdf5_file(data, hdf5_file, key=None, mode='w',
        complevel=8):
        """
        Saves a pandas DataFrame into a normal or a `pandas` hdf5 file.

        Parameters
        ----------
        data: pandas DataFrame object
                DataFrame with the necessary data

        hdf5_file: string
                Path to output file (HDF5 format)

        key: string
                Location, under which to save the pandas DataFrame

        mode: string, optional (default = 'w')
                mode to handle the file.

        complevel: int, range(0-9), optional (default = 8)
                level of compression for the HDF5 file
        """
        ##
        ## Saving DataFrame to HDF5 file
        try:
            data.to_hdf(hdf5_file, key, mode=mode, complevel=complevel)
        except:
            msg = 'Could not create HDF5 file'
            raise ValueError(msg)

def group_skycoords(galaxyra, galaxydec, galaxycz, galaxygrpid):
    """
    -----
    Obtain a list of group centers (RA/Dec/cz) given a list of galaxy coordinates (equatorial)
    and their corresponding group ID numbers.
    
    Inputs (all same length)
       galaxyra : 1D iterable,  list of galaxy RA values in decimal degrees
       galaxydec : 1D iterable, list of galaxy dec values in decimal degrees
       galaxycz : 1D iterable, list of galaxy cz values in km/s
       galaxygrpid : 1D iterable, group ID number for every galaxy in previous arguments.
    
    Outputs (all shape match `galaxyra`)
       groupra : RA in decimal degrees of galaxy i's group center.
       groupdec : Declination in decimal degrees of galaxy i's group center.
       groupcz : Redshift velocity in km/s of galaxy i's group center.
    
    Note: the FoF code of AA Berlind uses theta_i = declination, with theta_cen = 
    the central declination. This version uses theta_i = pi/2-dec, with some trig functions
    changed so that the output *matches* that of Berlind's FoF code (my "deccen" is the same as
    his "thetacen", to be exact.)
    -----
    """
    # Prepare cartesian coordinates of input galaxies
    ngalaxies = len(galaxyra)
    galaxyphi = galaxyra * np.pi/180.
    galaxytheta = np.pi/2. - galaxydec*np.pi/180.
    galaxyx = np.sin(galaxytheta)*np.cos(galaxyphi)
    galaxyy = np.sin(galaxytheta)*np.sin(galaxyphi)
    galaxyz = np.cos(galaxytheta)
    # Prepare output arrays
    uniqidnumbers = np.unique(galaxygrpid)
    groupra = np.zeros(ngalaxies)
    groupdec = np.zeros(ngalaxies)
    groupcz = np.zeros(ngalaxies)
    for i,uid in enumerate(uniqidnumbers):
        sel=np.where(galaxygrpid==uid)
        nmembers = len(galaxygrpid[sel])
        xcen=np.sum(galaxycz[sel]*galaxyx[sel])/nmembers
        ycen=np.sum(galaxycz[sel]*galaxyy[sel])/nmembers
        zcen=np.sum(galaxycz[sel]*galaxyz[sel])/nmembers
        czcen = np.sqrt(xcen**2 + ycen**2 + zcen**2)
        deccen = np.arcsin(zcen/czcen)*180.0/np.pi # degrees
        if (ycen >=0 and xcen >=0):
            phicor = 0.0
        elif (ycen < 0 and xcen < 0):
            phicor = 180.0
        elif (ycen >= 0 and xcen < 0):
            phicor = 180.0
        elif (ycen < 0 and xcen >=0):
            phicor = 360.0
        elif (xcen==0 and ycen==0):
            print("Warning: xcen=0 and ycen=0 for group {}".format(galaxygrpid[i]))
        else:
            print(xcen, ycen, sel, nmembers)
        # set up phicorrection and return phicen.
        racen=np.arctan(ycen/xcen)*(180/np.pi)+phicor # in degrees
        # set values at each element in the array that belongs to the group under iteration
        groupra[sel] = racen # in degrees
        groupdec[sel] = deccen # in degrees
        groupcz[sel] = czcen
    return groupra, groupdec, groupcz

def multiplicity_function(grpids, return_by_galaxy=False):
    """
    Return counts for binning based on group ID numbers.
    Parameters
    ----------
    grpids : iterable
        List of group ID numbers. Length must match # galaxies.
    Returns
    -------
    occurences : list
        Number of galaxies in each galaxy group (length matches # groups).
    """
    grpids=np.asarray(grpids)
    uniqid = np.unique(grpids)
    if return_by_galaxy:
        grpn_by_gal=np.zeros(len(grpids)).astype(int)
        for idv in grpids:
            sel = np.where(grpids==idv)
            grpn_by_gal[sel]=len(sel[0])
        return grpn_by_gal
    else:
        occurences=[]
        for uid in uniqid:
            sel = np.where(grpids==uid)
            occurences.append(len(grpids[sel]))
        return occurences

def angular_separation(ra1,dec1,ra2,dec2):
    """
    Compute the angular separation bewteen two lists of galaxies using the Haversine formula.
    
    Parameters
    ------------
    ra1, dec1, ra2, dec2 : array-like
       Lists of right-ascension and declination values for input targets, in decimal degrees. 
    
    Returns
    ------------
    angle : np.array
       Array containing the angular separations between coordinates in list #1 and list #2, as above.
       Return value expressed in radians, NOT decimal degrees.
    """
    phi1 = ra1*np.pi/180.
    phi2 = ra2*np.pi/180.
    theta1 = np.pi/2. - dec1*np.pi/180.
    theta2 = np.pi/2. - dec2*np.pi/180.
    return 2*np.arcsin(np.sqrt(np.sin((theta2-theta1)/2.0)**2.0 + np.sin(theta1)*np.sin(theta2)*np.sin((phi2 - phi1)/2.0)**2.0))

def split_false_pairs(galra, galde, galcz, galgroupid):
    """
    Split false-pairs of FoF groups following the algorithm
    of Eckert et al. (2017), Appendix A.
    https://ui.adsabs.harvard.edu/abs/2017ApJ...849...20E/abstract
    Parameters
    ---------------------
    galra : array_like
        Array containing galaxy RA.
        Units: decimal degrees.
    galde : array_like
        Array containing containing galaxy DEC.
        Units: degrees.
    galcz : array_like
        Array containing cz of galaxies.
        Units: km/s
    galid : array_like
        Array containing group ID number for each galaxy.
    
    Returns
    ---------------------
    newgroupid : np.array
        Updated group ID numbers.
    """
    groupra,groupde,groupcz=group_skycoords(galra,galde,galcz,galgroupid)
    groupn = multiplicity_function(galgroupid, return_by_galaxy=True)
    newgroupid = np.copy(galgroupid)
    brokenupids = np.arange(len(newgroupid))+np.max(galgroupid)+100
    # brokenupids_start = np.max(galgroupid)+1
    r75func = lambda r1,r2: 0.75*(r2-r1)+r1
    n2grps = np.unique(galgroupid[np.where(groupn==2)])
    ## parameters corresponding to Katie's dividing line in cz-rproj space
    bb=360.
    mm = (bb-0.0)/(0.0-0.12)

    for ii,gg in enumerate(n2grps):
        # pair of indices where group's ngal == 2
        galsel = np.where(galgroupid==gg)
        deltacz = np.abs(np.diff(galcz[galsel])) 
        theta = angular_separation(galra[galsel],galde[galsel],groupra[galsel],\
            groupde[galsel])
        rproj = theta*groupcz[galsel][0]/70.
        grprproj = r75func(np.min(rproj),np.max(rproj))
        keepN2 = bool((deltacz<(mm*grprproj+bb)))
        if (not keepN2):
            # break
            newgroupid[galsel]=brokenupids[galsel]
            # newgroupid[galsel] = np.array([brokenupids_start, brokenupids_start+1])
            # brokenupids_start+=2
        else:
            pass
    return newgroupid 

def calc_bary(logmstar_arr, logmgas_arr):
    """Calculates baryonic mass of galaxies using stellar and gas masses"""
    logmbary = np.log10((10**logmstar_arr) + (10**logmgas_arr))
    return logmbary

survey = 'eco'
mf_type = 'bmf'
## Running group-finding on data including the buffer
cz_inner = 2530
cz_outer = 7470
#* Should have the same units as Warren (h=1.0)
volume = 192351.36 # survey volume with buffer in h=1.0

eco = {
    'c': 3*10**5,
    'survey_vol': volume,
    'min_cz' : cz_inner,
    'max_cz' : cz_outer,
    'zmin': cz_inner/(3*10**5),
    'zmax': cz_outer/(3*10**5),
    'l_perp': 0.07,
    'l_para': 1.1,
    'nmin': 1,
    'verbose': True,
    'catl_type': 'mbary' # either mstar or mbary
}

param_dict = vars()[survey]

dict_of_paths = cwpaths.cookiecutter_paths()
path_to_raw = dict_of_paths['raw_dir']
path_to_data = dict_of_paths['data_dir']
path_to_processed = dict_of_paths['proc_dir']

# catl_file = path_to_raw + "eco/ecodr3.csv" # used this for final mcmc runs (july 2022)
# catl_file = path_to_raw + "ECODR3_Feb2023_formehnaaz.csv" # used only for testing
# catl_file = path_to_raw + "eco/ecodr3_072723.csv" # latest used but only for testing effect on obs
catl_file = path_to_raw + "eco/ecodr3_181226.csv" # testing latest for comparing observables with catalog used
# duplicate_file = path_to_raw + "ECO_duplicate_classification.csv"
catl_colours_file = path_to_raw + "eco_dr3_colours.csv"

eco_buff = pd.read_csv(catl_file, delimiter=",", header=0) 
# eco_duplicates = pd.read_csv(duplicate_file, header=0)
eco_colours = pd.read_csv(catl_colours_file, header=0, index_col=0) 


# Combining colour information
eco_buff = pd.merge(eco_buff, eco_colours, left_on='name', right_on='galname')\
    .drop(columns=["galname"])

if mf_type == 'smf':
    eco_subset_df = eco_buff.loc[(eco_buff.cz >= cz_inner) & \
        (eco_buff.cz <= cz_outer) & (eco_buff.logmstar >= 8.9)].\
        reset_index(drop=True)
elif mf_type == 'bmf':
    eco_buff['logmbary_a23'] = calc_bary(eco_buff.logmstar.values, 
        eco_buff.logmgas.values)
    eco_subset_df = eco_buff.loc[(eco_buff.cz >= cz_inner) & \
        (eco_buff.cz <= cz_outer) & (eco_buff.logmbary_a23 >= 9.3)].\
        reset_index(drop=True)
  
## Testing without M* cut
# eco_subset_df = eco_buff.loc[(eco_buff.cz >= cz_inner) & \
#     (eco_buff.cz <= cz_outer)].\
#     reset_index(drop=True)

eco_subset_df = eco_subset_df.rename(columns={'radeg':'ra'})
eco_subset_df = eco_subset_df.rename(columns={'dedeg':'dec'})

# * Make sure that df that group finding is run on has its indices reset
gal_group_df, group_df_or = group_finding(eco_subset_df,
    path_to_data + 'interim/', param_dict)

# Pair splitting
psgrpid = split_false_pairs(
    np.array(gal_group_df.ra),
    np.array(gal_group_df.dec),
    np.array(gal_group_df.cz), 
    np.array(gal_group_df.groupid))

gal_group_df["ps_groupid"] = psgrpid

# Group_mass_assignment function assumes that groupids that 
# are assigned are all in consecutive order. With pair splitting
# since random different IDs were assigned, there were some 
# numbers that were missing. This is why without this chunk 
# index of group_df doesn't match the groupid column when it should
# since each row is a unique group. To account for the missing
# numbers, I map the ps_groupids to new groupids where the new 
# numbers are chosen from an array of consecutive numbers (arr2_unq)
arr1 = gal_group_df.ps_groupid
arr1_unq = gal_group_df.ps_groupid.drop_duplicates()  
arr2_unq = np.arange(len(np.unique(gal_group_df.ps_groupid))) 
mapping = dict(zip(arr1_unq, arr2_unq))   
new_values = arr1.map(mapping)
gal_group_df['ps_groupid'] = new_values  

# Getting original groupids for groups where they are now different 
# groupid_or = [] 
# for idx, row in gal_group_df.iterrows(): 
#     if row["ps_groupid"] != row["groupid"]: 
#         groupid_or.append(row["groupid"]) 
# groupid_or = np.array(groupid_or)

# Creating dictionary of unique groupids and ngals in each group
group_df_dict = dict()
for k, v in enumerate(gal_group_df.groupby('ps_groupid')):
    # v here is a tuple with 2 elements - groupid and a groupby group
    # k is not groupid but an index from 0-number of groups
    group_df_dict[k] = (v[0] , v[1].shape[0])

group_df = pd.DataFrame.from_dict(group_df_dict, orient='index', 
    columns=["ps_groupid","ngals"])

# Not going to work since mapping IDs will not conserve this info
# #* Checking if N>2 group's ngals have been preserved - YES
# groupid_check = []
# for idx, row in group_df_or.iterrows(): 
#     ngals_or = row["ngals"]
#     if ngals_or > 2: 
#         groupid = row["groupid"]
#         ngals_new = group_df.ngals.loc[group_df.ps_groupid == groupid].values[0]
#         if ngals_or != ngals_new: 
#             groupid_check.append(groupid)

# if len(groupid_check) > 0:
#     sys.exit("N>2 groups have not been preserved!")

gal_group_df_new, group_df_new = \
    group_mass_assignment(gal_group_df, group_df, param_dict)

print('Writing to output files')
if mf_type == 'smf':
    pandas_df_to_hdf5_file(data=gal_group_df_new,
        hdf5_file=path_to_processed + 'gal_group_eco_stellar_buffer_volh1_dr3_latest.hdf5', 
        key='gal_group_df')
elif mf_type == 'bmf':
    pandas_df_to_hdf5_file(data=gal_group_df_new,
        hdf5_file=path_to_processed + 'gal_group_eco_bary_buffer_volh1_dr3_latest.hdf5', 
        key='gal_group_df')


'''
#* Check how many groups (based on M*), have a different group central if 
#* baryonic instead of stellar mass
catl['logmbary_a23'] = calc_bary(catl.logmstar.values, 
    catl.logmgas.values)
g_galtype_bary_arr = np.zeros(len(catl))
catl['g_galtype_bary'] = g_galtype_bary_arr

grpid_tracker_arr = []
eco_groups = catl.groupby("ps_groupid")
keys = eco_groups.groups.keys()
for key in keys:
    group = eco_groups.get_group(key)

    id_biggest_stellar = group.loc[group.logmstar == max(group.logmstar)].index[0]
    id_biggest_baryonic = group.loc[group.logmbary_a23 == max(group.logmbary_a23)].index[0]
    if id_biggest_stellar != id_biggest_baryonic:
        grpid_tracker_arr.append(group.grp.values[0])
    catl['g_galtype_bary'][id_biggest_baryonic] = 1
'''

'''
#* Making sure group central assignment using most massive baryonic gxy worked
counter = 0
eco_groups = gal_group_df_new.groupby("ps_groupid")
keys = eco_groups.groups.keys()
for key in keys:
    group = eco_groups.get_group(key)
    id_biggest_baryonic = group.loc[group.logmbary_a23 == max(group.logmbary_a23)].index[0]
    if gal_group_df_new['g_galtype'][id_biggest_baryonic] != 1:
        counter+=1
'''

#* Making plot of ECO data stellar vs baryonic coloured by red/blue
'''
# colour_arr = ['indianred' if x == 'R' else 'cornflowerblue' for x in catl.colour_label.values]
# plt.scatter(catl.logmstar.values, catl.logmbary_a23.values, s=5, c=colour_arr)

cz_inner = 2530
cz_outer = 7470

catl_file = path_to_raw + "eco/ecodr3.csv"
duplicate_file = path_to_raw + "ECO_duplicate_classification.csv"
catl_colours_file = path_to_raw + "eco_dr3_colours.csv"

eco_buff = pd.read_csv(catl_file, delimiter=",", header=0) 
eco_duplicates = pd.read_csv(duplicate_file, header=0)
eco_colours = pd.read_csv(catl_colours_file, header=0, index_col=0) 

# Removing duplicate entries
duplicate_names = eco_duplicates.NAME.loc[eco_duplicates.DUP > 0]
eco_buff = eco_buff[~eco_buff.name.isin(duplicate_names)].reset_index(drop=True)

# Combining colour information
catl = pd.merge(eco_buff, eco_colours, left_on='name', right_on='galname')\
    .drop(columns=["galname"])

catl['logmbary_a23'] = calc_bary(catl.logmstar.values, 
    catl.logmgas.values)

catl = catl.loc[(catl.cz >= cz_inner) & (catl.cz <= cz_outer) & 
    (catl.absrmag <= -17.33)].\
    reset_index(drop=True)

catl = assign_colour_label_data(catl)

if survey == 'eco':
    if mf_type == 'smf':
        catl_file = path_to_proc + "gal_group_eco_stellar_buffer_volh1_dr3.hdf5"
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

import seaborn as sns

red_mstar = catl.logmstar.loc[catl.colour_label == 'R']
red_mbary = catl.logmbary_a23.loc[catl.colour_label == 'R']
blue_mstar = catl.logmstar.loc[catl.colour_label == 'B']
blue_mbary = catl.logmbary_a23.loc[catl.colour_label == 'B']

sns.kdeplot(x=red_mstar, y=red_mbary, color='indianred', shade=True, zorder=10)
sns.kdeplot(x=blue_mstar, y=blue_mbary, color='cornflowerblue', shade=True)
plt.xlabel(r'\boldmath$\log_{10}\ M_\star \left[\mathrm{M_\odot}\, \mathrm{h}^{-2} \right]$', fontsize=20)
plt.ylabel(r'\boldmath$\log_{10}\ M_b \left[\mathrm{M_\odot}\, \mathrm{h}^{-2} \right]$', fontsize=20)
# plt.vlines(8.9, 9, 12, ls='--', color='k', lw=2)
plt.plot(np.linspace(9,12,10), np.linspace(9,12,10), ls='--', color='k', lw=2, 
    zorder=20)
plt.title(r'ECO')
plt.show()
'''