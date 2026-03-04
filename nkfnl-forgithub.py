import numpy as np
import scipy
import pyccl as ccl
from matplotlib import pyplot as plt
import copy


class Experiment:
    
    def __init__(self, zbin_edges, max_uncertainties = "standard", zs = "standard", Nzs="standard", ells = "standard", delta_ells = "standard", bias="SPHEREx", fsky=0.75, cosmo = "standard", ellmin=2, kmax_prefactor=0.2, include_ellmax = True, insert_convN = None, incl_RSD = True, magnification = 0.6):
        self.zbin_edges = zbin_edges
        self.nbins = len(zbin_edges) - 1
        self.zmeans = np.array([np.mean(zbin_edges[i:i+2]) for i in range(self.nbins)]) # the centers of each redshift bin
        self.fsky = fsky

        if max_uncertainties == "standard" and type(max_uncertainties) == str:
            self.max_uncertainties = np.array([0.003,0.01,0.03,0.1,0.2]) # used by SPHEREx
        else:
            self.max_uncertainties = max_uncertainties
        self.z_uncertainties = np.array([self.max_uncertainties[i]*(1+self.zmeans) for i in range(len(self.max_uncertainties))]) 
        
        # N(z): Overall galaxy count distributions for each subsample:
        if Nzs == "standard" and zs == "standard" and type(Nzs) == str:
            self.zs = np.arange(0,5,0.001)
            self.Nzs = np.load("./default/SPHEREx_Galaxy_Count_vals.npy") # # found at https://github.com/SPHEREx/Public-products/blob/master/galaxy_density_v28_base_cbe.txt
        else:
            self.zs = zs
            self.Nzs = Nzs # shape ((5,len(zs))
        
        # ell values to evaluate C_ls at:
        if ((isinstance(ells, str) and ells == "standard") and 
            (isinstance(delta_ells, str) and delta_ells == "standard")): 
            ell_bin_edges = np.append(np.arange(2,32,2),np.arange(51,1001,20))
            self.ells = np.array([round((ell_bin_edges[i+1]+ell_bin_edges[i])/2) for i in range(len(ell_bin_edges)-1)]) #calculates average bin value
            self.delta_ells = np.array([ell_bin_edges[j+1]-ell_bin_edges[j] for j in range(len(self.ells))]) #bin widths; goes into variance calculations
        else:
            self.ells = ells
            self.delta_ells = delta_ells
            
        # creating b(z) arrays for each subsample:
        if bias == "SPHEREx" and type(bias) == str:
            interp_bzs = np.load('./default/SPHEREx_bias_vals.npy') # found at https://github.com/SPHEREx/Public-products/blob/master/galaxy_density_v28_base_cbe.txt
            interp_zs = np.load('./default/SPHEREx_zbin_centers.npy') # corresponding redshift values for the above bias values

            # interpolating the bias
            bz = np.zeros((5,len(self.zs)))
            for i in range(5):
                bz[i] = scipy.interpolate.interp1d(interp_zs,interp_bzs[i],kind='cubic',fill_value='extrapolate').__call__(self.zs) #cubic interpolation of SPHEREx github bias values
            self.bz = bz
        else:
            self.bz = bias # otherwise pass a bias array that is shape((n_subsamples, len(zs)))
            
        
        if cosmo == "standard" and type(cosmo) == str:
            self.cosmo = ccl.CosmologyVanillaLCDM()
        else: # else assume that cosmo is a given list-like set of cosmological parameter values ordered as [ omega_c, omega_b, h, sigma8, n_s, w0, wa ]
            self.cosmo = ccl.Cosmology(omega_c = cosmo[0], omega_b = cosmo[1], h = cosmo[2], sigma8 = cosmo[3], n_s = cosmo[4], w0 = cosmo[5], wa = cosmo[6])
            
        
        # calculate Ngals for each bin
        delta_z = self.zs[1]-self.zs[0] # assumes equal widths in z array
        z_indices = (self.zbin_edges/delta_z).astype(int)
        Ngals = np.zeros((len(self.max_uncertainties),self.nbins))
        for i in range(len(self.max_uncertainties)):
            for n in range(self.nbins):
                Ngals[i,n] = np.trapz(self.Nzs[i][z_indices[n]:z_indices[n+1]], self.zs[z_indices[n]:z_indices[n+1]])
        self.Ngals = Ngals

        
        # calculate max ell values and create boolean masks for each bin
        self.kmax = kmax_prefactor * self.cosmo.cosmo.params.h
        max_ells = np.zeros(self.nbins,dtype=int)
        for ix, zmean in enumerate(self.zmeans):
            max_ells[ix] = round(k_to_ell(self.cosmo,zmean,k=self.kmax))
        self.max_ells = max_ells
        ell_masks = np.zeros((self.nbins, len(self.ells)), dtype=bool)
        for bin_idx in range(self.nbins):
            ell_masks[bin_idx] = np.logical_and(ellmin <= self.ells, self.ells <= max_ells[bin_idx])
        if include_ellmax == False: # allows for checking effect of this masking
           ell_masks[:,:] = 1 # sets every element to True, meaning no masking
        self.ell_masks = ell_masks # has shape (nbins,len(ells))
        
        #initialize C_ell and its derivative wrt fNL matrices to be filled later; shape (# subsamples, # zbins, # zbins, len(ells))
        self.Cellmat = np.zeros((len(self.max_uncertainties),self.nbins,self.nbins,len(self.ells)))

        self.labels = ["Omega_c", "Omega_b", "h", "sigma8", "n_s", "w0", "wa", "fNL"] + ["b_"+str(i) for i in range(self.nbins)] + ["shift_"+str(i) for i in range(self.nbins)] + ["stretch_"+str(i) for i in range(self.nbins)] + ["s_"+str(i) for i in range(self.nbins)]
        self.shortened_labels = ["Oc", "Ob", "h", "S8", "n_s", "w0", "wa", "fNL"] + ["b"+str(i) for i in range(self.nbins)] + ["z"+str(i) for i in range(self.nbins)] + ["st"+str(i) for i in range(self.nbins)] + ["s"+str(i) for i in range(self.nbins)]
        # ^ fisher params

        if insert_convN is not None: #give convolved N(z)s, for troubleshooting shift/stretch effects
            self.conv_Nzs = insert_convN # thus don't run convolve_bins() if using

        if magnification is not None: # then assume it is a float; the constant value of s(z)
            self.magnification = magnification
            self.sz = magnification*np.ones_like(self.zs)
        if magnification is None: # no magnification effects
            self.magnification = None 
        self.RSD = incl_RSD
            

    
        
    def convolve_bins(self, apodization_window_endvals = "standard", return_bins="yes", end_window_width=1.):
            """Convolves gaussians defined by z uncertainties across bin tophats, then apodizes the curves close to z=0 and z=4 
            so they go to zero. 
            
            apodization_window_endvals is an array len(N_subsamples) listing the ending apodization window z-value for each subsample. 
            The window starts at z=0.
            
            nbins_apodized are the number of bins (starting from the first) that get apodized.

            end_window_width is the width in z below z=4 (beyond which all is set to zero if not set to None) 
            at which the cosine window applied ends (e.g. width of 0.5 means back to normal at z=3.5)
            """
            z = self.zs
            Nz = self.Nzs
            N_subsamples = len(self.max_uncertainties) # probably won't ever change this number, but just to be versatile
            delta_z = z[1]-z[0] # assumes equal widths in z array
            z_indices = (self.zbin_edges/delta_z).astype(int) # for array slicing when cutting N(z) into bins
            
            #create cuts of the overall N(z)s, split into bins
            Nz_cuts = np.zeros((N_subsamples,self.nbins,len(z)))
            for j in range(N_subsamples):
                cuts_array = [Nz[j][int(z_indices[i]):int(z_indices[i+1])] for i in range(self.nbins)]
                Nz_cuts[j] = np.array([[0]*int(z_indices[i]) + cuts_array[i].tolist() + [0]*((len(z)-int(z_indices[i+1]))) for i in range(self.nbins)]) 
            
            # Nz_cuts is len(z), need to pad it out to convolve with gaussians of len(z+(4/delta_z))
            padded_Nz_cuts = np.zeros((N_subsamples,self.nbins,(len(z)+int(4/delta_z))))
            for j in range(N_subsamples):
                padded_Nz_cuts[j] = np.array([[0]*int(1/delta_z) + Nz_cuts[j,i].tolist() + [0]*int(3/delta_z) for i in range(self.nbins)])
            
            #construct gaussians that will be convolved over the bins
            padded_zs = np.arange(-1,int(z[-1]+delta_z+3),delta_z) # for z = [0,5], this goes from [-1,8]. Gaussians will be arrays of this length
            convolution_gaussians = np.zeros((N_subsamples,self.nbins,len(padded_zs)))
            for j in range(N_subsamples):
                convolution_gaussians[j] = np.array([np.exp(-0.5*((padded_zs - self.zmeans[i])/self.z_uncertainties[j,i])**2) for i in range(self.nbins)])
                
            # perform the convolutions with scipy's gaussian_filter1d. Need uncertainties (zscatter) in pixels, so divide by delta_z
            zscatter_inpixels = self.z_uncertainties / delta_z
            convolved_cuts = np.zeros_like(convolution_gaussians) # same shape
            for j in range(N_subsamples):
                convolved_cuts[j] = np.array([scipy.ndimage.gaussian_filter1d(padded_Nz_cuts[j,i],zscatter_inpixels[j,i],mode='constant',cval=0) for i in range(self.nbins)])
                
            #perform the apodization
            if type(apodization_window_endvals) == str and apodization_window_endvals == "standard":
                window_endvals = np.array([0.03,0.05,0.1,0.15,0.17]) # these values were handpicked by eye
            else:
                window_endvals = apodization_window_endvals
            
            window_factors = np.pi / window_endvals
            window_x = [np.linspace(0,window_endvals[i],int(window_endvals[i]/delta_z)).tolist() for i in range(N_subsamples)]
            window_funcs = [((np.cos((np.array(window_x[i])*window_factors[i] - np.pi)) + 1) / 2).tolist() for i in range(N_subsamples)]
            val = int(1/delta_z) # for array slicing below
            for i in range(self.nbins):
                for k in range(N_subsamples):
                    convolved_cuts[k,i,val:val+int(window_endvals[k]/delta_z)] = convolved_cuts[k,i,val:val+int(window_endvals[k]/delta_z)]*window_funcs[k]
            
            convolved_cuts = convolved_cuts[:,:,int(1/delta_z):int((z[-1]+delta_z+1)/delta_z)] # chop off the excess back to the right shape

            # apodizing the back end
            if end_window_width is not None:
                convolved_cuts[4,:,4000:] = 0 # cuts 0.2 sample off at z=4.0
                window_width = end_window_width
                end_window_factor = np.pi / window_width
                end_window_x = np.linspace(0,window_width,round(window_width/delta_z))
                end_cos_window = ((np.cos((end_window_x*end_window_factor - np.pi)) + 1) / 2)[::-1]
                convolved_cuts[4,:,4000-round(window_width/delta_z):4000] *= end_cos_window
                convolved_cuts[1,:,4000:] = 0 # doing it too for 0.01 ssample bc it has long tail
                convolved_cuts[1,:,4000-round(window_width/delta_z):4000] *= end_cos_window
            
            self.conv_Nzs = convolved_cuts
            
            if return_bins == "yes":
                return convolved_cuts
            
            
            
    def construct_fNL_tracer(self, cosmo, z, nzs, bz, fNL):
        # zdist_bins is the normalized z distributions (like lens_zdist above), not n(z) which will be calculated. Ngal units [galaxies/arcmin^2]
    
        n_bins = self.nbins
    
        #constants
        delta_c = 1.68
        H0 = (cosmo.cosmo.params.h/ccl.physical_constants.CLIGHT_HMPC) # not sure about the denominator but there must be a hidden c=1 in the equation to fix up
        Omega_M = cosmo.cosmo.params.Omega_c+cosmo.cosmo.params.Omega_b # = 0.3

        #transfer functions
        a = (1./(1+z))[::-1]
        transfer_a = (a,bz[::-1])
        transfer_a_fNL = (a, (bz[::-1]-1)*3*fNL*delta_c*Omega_M*H0**2/ccl.growth_factor(cosmo,a)) # includes fNL bias
        k = np.logspace(-5,2,512)
        transfer_k_fNL = (np.log(k),1./k**2)


        kernels = []
        for i in range(n_bins):
            kernels.append(ccl.get_density_kernel(cosmo,dndz=(z,nzs[i])))

        tracers=[]
        for j in range(n_bins):
            tracers.append(ccl.Tracer())
        for l in range(n_bins):
            tracers[l].add_tracer(cosmo, kernel=kernels[l], transfer_a=transfer_a)
            tracers[l].add_tracer(cosmo, kernel=kernels[l], transfer_a=transfer_a_fNL, transfer_k = transfer_k_fNL)
        
        return tracers

    def get_cell_variance(self,cells, ells, delta_ells, Ngal, fsky=0.75): #Ngal is (galaxies/ster); cells is array of cls for each redshift bin
        n_zbins = self.nbins
        noise = 1/Ngal # len(n_zbins)
        variances = np.zeros((n_zbins, len(ells)))
        for i in range(n_zbins):
            for l in range(len(ells)):
                const = 2/((2*ells[l]+1)*fsky*delta_ells[l])
                variances[i,l] = (cells[i,l] + noise[i])**2 * const
        return variances

    def calculate_cls_variances(self,cosmo, tracers1, tracers2, ells, delta_ells, fsky, Ngal_ster):
        n_bins = self.nbins
        c_ells = []
        for i in range(n_bins):
            c_ells.append(ccl.angular_cl(cosmo, tracers1[i], tracers2[i], ells, l_limber=100))
        c_ells = np.array(c_ells)
    
        if tracers1 == tracers2:
            variances = self.get_cell_variance(c_ells,ells,delta_ells,Ngal_ster,fsky)
        else:
            raise Exception('gotta code cross-correlation covariance up, bucko') #write this part if it ever becomes needed
        return c_ells, variances

    def calculate_twosided_statistic(self, subsample, fNL_shift=1, return_cells = False):
        #Ngal_ster = Ngal * (1/60)**2 * 4.25E10
        Ngal_ster = self.Ngals[subsample] # assumes Ngal is given in ster^-1 (which it normally is when calculated from N(z)
        cosmo = self.cosmo
        zdist_bins = self.conv_Nzs[subsample]
        bz = self.bz[subsample]
        z = self.zs
        ells = self.ells
        delta_ells = self.delta_ells
        fsky = self.fsky
        
        
        pos_fNL_tracer = self.construct_fNL_tracer(cosmo, z, zdist_bins, bz, fNL_shift)
        neg_fNL_tracer = self.construct_fNL_tracer(cosmo, z, zdist_bins, bz, -fNL_shift)
        no_fNL_tracer = [ccl.NumberCountsTracer(cosmo, has_rsd=False, dndz=(z,zdist_bins[j]), bias=(z,bz), mag_bias=None) for j in range(self.nbins)]
    
        pos_fNL_cls, dontuse = self.calculate_cls_variances(cosmo,pos_fNL_tracer,pos_fNL_tracer,ells,delta_ells,fsky,Ngal_ster)
        neg_fNL_cls, dontuse = self.calculate_cls_variances(cosmo,neg_fNL_tracer,neg_fNL_tracer,ells,delta_ells,fsky,Ngal_ster)
        no_fNL_cls, no_fNL_variances = self.calculate_cls_variances(cosmo,no_fNL_tracer,no_fNL_tracer,ells,delta_ells,fsky,Ngal_ster)
    
        statistic = ((abs(pos_fNL_cls - neg_fNL_cls) / (2*fNL_shift)) / np.sqrt(no_fNL_variances))
    
        if return_cells == False:
            return statistic
        if return_cells == True:
            return statistic, no_fNL_cls, pos_fNL_cls
        
# ---------------------------------------------------------------------
# Dealing with cross-correlations now
    def correlate_tracers(self,tracers,subsample):
        cell_mat = np.zeros((self.nbins,self.nbins,len(self.ells)))
        for i in range(self.nbins):
            cell_mat[i,i] = ccl.angular_cl(self.cosmo, tracers[i], tracers[i], self.ells, l_limber=100) # autocorrelations
        for j in range(self.nbins):
            for k in range(self.nbins):
                if j < k: # avoids double counting
                    cell_mat[j,k] = ccl.angular_cl(self.cosmo, tracers[j], tracers[k], self.ells, l_limber=100)
                cell_mat[k,j] = cell_mat[j,k]
        return cell_mat

        

    
        
    def covariance_element(self,subsample,a,b,c,d):
        """ Returns one element of the covariance matrix: Following eqn 399 from Huterer's notes, Cov[C_ab, C_cd] = const * [C_ac*C_bd + C_ad*C_bc] for one ell. These Cls include noise.
        This function returns a len(ell) array for all ells."""
        Cl_ac = self.Cellmat[subsample,a,c] + 1e-23 # these are all len(ell) arrays. 1e-23 is added to avoid divide by zero errors
        Cl_bd = self.Cellmat[subsample,b,d] + 1e-23
        Cl_ad = self.Cellmat[subsample,a,d] + 1e-23
        Cl_bc = self.Cellmat[subsample,b,c] + 1e-23
        # Adding noise terms onto the auto-Cls
        if a == c:
            Cl_ac += 1/self.Ngals[subsample,a]
        if a == d:
            Cl_ad += 1/self.Ngals[subsample,a]
        if b == c:
            Cl_bc += 1/self.Ngals[subsample,b]
        if b == d:
            Cl_bd += 1/self.Ngals[subsample,b]
        
        covariance_elements = np.zeros(len(self.ells))
        for dex, ell in enumerate(self.ells):
            const = 1 / ((2*ell + 1) * self.fsky * self.delta_ells[dex])
            covariance_elements[dex] = const * (Cl_ac[dex]*Cl_bd[dex] + Cl_ad[dex]*Cl_bc[dex])
        return covariance_elements
    
    def generate_covariance_matrix(self,subsample,force_diagonal=False):
        """ Returns an array shape (nbin,nbin,len(ells)): Covariance on the auto powers """
        covmat = np.zeros((self.nbins,self.nbins,len(self.ells)))
        for i in range(self.nbins):
            for j in range(self.nbins):
                covmat[i,j] = self.covariance_element(subsample,i,i,j,j)

        if force_diagonal == True:
            covmat_diag = np.zeros_like(covmat)
            for l in range(len(self.ells)):
                np.fill_diagonal(covmat_diag[:,:,l],covmat[:,:,l].diagonal())
            return covmat_diag
        else:
            return covmat


# -------------------------------------------------------------
# FULL FISHER MATRIX FORMULATION!

    def general_cl_calc(self, subsample, cosmology_params=None, bias_params=None, nz_pars=None, sz_params=None, print_nzs=None, cellmat=False, limber_ell=1000, angcl_kwargs={}):
        """
        Cosmology params are ordered [omega_c, omega_b, h, sigma8, n_s, w0, wa, f_NL]
        There are the same number of bias parameters & magnification parameters as there are numbers of z-bins.
        nz_pars is shape (2*nbins) for a shift and stretch parameter per bin. Ordered [all z_shifts, all stretch]
        Returns either only Autocorrelated C_ells for use in generating Fisher Matrix derivatives, or if cellmat=True the full cross-correlated matrix for generating covariance matrices.
        """

        if cosmology_params is None:
            cosmology_params = np.array([0.25,0.05,0.67,0.81,0.96,-1.0,0.0,1e-24]) # fiducial cosmology
        if bias_params is None:
            bias_params = np.ones(self.nbins)
        if nz_pars is None:
            nz_pars = np.array([0]*self.nbins + [1]*self.nbins)
        if sz_params is None:
            sz_params = np.zeros(self.nbins)
        
        cosmos = ccl.Cosmology(Omega_c=cosmology_params[0],Omega_b=cosmology_params[1],h=cosmology_params[2],sigma8=cosmology_params[3],n_s=cosmology_params[4],
                               w0=cosmology_params[5],wa=cosmology_params[6],extra_parameters = {"camb": {"dark_energy_model": "ppf"}})
        # extra dark_energy_model camb parameter is used to vary w0 less than -1.
        
        fNL = cosmology_params[7]
        Nzs = self.conv_Nzs[subsample]
        nzs = np.zeros_like(Nzs) # fixes a bug
        z = self.zs
        n_bins = self.nbins

        # N(z) systematics shifts
        z_shifts = nz_pars[:self.nbins]
        stretches = nz_pars[self.nbins:]
        for n in range(n_bins):
            nzs[n] = nz_shift_stretch(Nzs[n],z_shifts[n],stretches[n],z)

        # troubleshooting
        if print_nzs is not None: # then assumes it's bin index
            plt.plot(self.zs,nzs[print_nzs],label="shifted")
            plt.plot(self.zs,Nzs[print_nzs],label="fid")
            plt.legend()
            plt.show()
    
        #constants
        delta_c = 1.68
        H0 = (cosmos.cosmo.params.h/ccl.physical_constants.CLIGHT_HMPC) # not sure about the denominator but there must be a hidden c=1 in the equation to fix up
        Omega_M = cosmos.cosmo.params.Omega_c+cosmos.cosmo.params.Omega_b 

        a = (1./(1+z))[::-1]
        k = np.logspace(-5,2,512)
        transfer_k_fNL = (np.log(k),1./k**2)

        kernels = []
        for i in range(n_bins):
            kernels.append(ccl.get_density_kernel(cosmos,dndz=(z,nzs[i])))

        tracers=[]
        for j in range(n_bins):
            bz = self.bz[subsample] * bias_params[j]
            if self.magnification is not None:
                sz = self.sz + sz_params[j]
                tracers.append(ccl.NumberCountsTracer(cosmos,dndz=(z,nzs[j]),bias=(z,bz),has_rsd=self.RSD,mag_bias=(z,sz)))
            if self.magnification is None:
                tracers.append(ccl.NumberCountsTracer(cosmos,dndz=(z,nzs[j]),bias=(z,bz),has_rsd=self.RSD,mag_bias=None))

        for l in range(n_bins):
            bz = self.bz[subsample] * bias_params[l] #multiplicative bias factor
            transfer_a_fNL = (a, (bz[::-1]-1)*3*fNL*delta_c*Omega_M*H0**2/ccl.growth_factor(cosmos,a)) # includes fNL bias
            tracers[l].add_tracer(cosmos, kernel=kernels[l], transfer_a=transfer_a_fNL, transfer_k = transfer_k_fNL)

        # C_ls
        if cellmat: # calculating vanilla C_ls including cross-correlations (for generating covariance matrix)
            cell_mat = np.zeros((self.nbins,self.nbins,len(self.ells)))
            for i in range(self.nbins):
                cell_mat[i,i] = ccl.angular_cl(cosmos, tracers[i], tracers[i], self.ells, l_limber=limber_ell, **angcl_kwargs) # autocorrelations
            for j in range(self.nbins):
                for k in range(self.nbins):
                    if j < k: # avoids double counting
                        cell_mat[j,k] = ccl.angular_cl(cosmos, tracers[j], tracers[k], self.ells, l_limber=limber_ell, **angcl_kwargs)
                    cell_mat[k,j] = cell_mat[j,k]
            self.Cellmat[subsample] = cell_mat
        
        if not cellmat: # all other uses where we only need autocorrelations (fisher matrix creation)
            cells = np.zeros((self.nbins,len(self.ells)))
            for i in range(self.nbins):
                cells[i] = ccl.angular_cl(cosmos, tracers[i], tracers[i], self.ells, l_limber=limber_ell, **angcl_kwargs) # autocorrelations
            return cells

    def create_fisher_matrix(self, subsample, value_shifts="standard", fiducial_cosmology=None, bias_params=None, nz_params=None, sz_params=None, open_blackbox=False, force_diag=False, remove_bin=None, print_nzs=None, mag_prior=True, limber=1000):
        """ 
        Generates a fisher matrix where f_NL, cosmology parameters, bias params, N(z) params, and s(z) params are all modeled.
        value_shifts is an array of the size step from fiducial that will be taken for each cosmology&bias parameter in the 
        numerical derivative.
        
        Setting open_blackbox to true will return, in addition to the fisher matrix, the individual fisher terms that sum up 
        to the matrix (allowing insight into which ells contribute most to constraining certain parameters)
        as well as all the Cl derivatives with respect to the different parameters.

        Setting force_diag to true sets all off-diagonal covariance matrix terms to zero (thus assuming uncorrelated Cls)

        remove_bin sets the covariance matrix element of the selected bin to near-infinity, effectively removing that bin's 
        fisher information (thus allowing insight into how much that bin contributed)
        """

        #generate covariance matrix w/ the function i've written
        # calculate numerical C_l derivatives w/ the above function with regards to all parameters (& for all ells); 
        # stick all derivatives into an array to be used in the next step.
        # generate the fisher matrix using the formula for it w/ matrix/vector multiplication

        if (isinstance(value_shifts, str) and value_shifts == "standard"):
            fiducial_cosmology = np.array([0.25,0.05,0.67,0.81,0.96,-1.0,0.0,1e-24])
            bias_params = np.ones(self.nbins)
            nz_params = np.array([0]*self.nbins + [1]*self.nbins)
            sz_params = np.zeros(self.nbins)
            value_shifts = np.array([0.01*fid for fid in fiducial_cosmology[:5]] + [0.1,0.1,1.]  + [0.05]*self.nbins + [0.01]*self.nbins + [0.05]*self.nbins + [0.02]*self.nbins)

        if np.all(self.Cellmat[subsample]==0): # check to see if vanilla C_ls have been calculated yet, and if not, calculate now
            self.general_cl_calc(subsample,fiducial_cosmology,bias_params,nz_params,sz_params,cellmat=True,limber_ell=limber)
        
        fishterms = np.zeros((len(self.ells),len(value_shifts),len(value_shifts)))
        covmat = self.generate_covariance_matrix(subsample,force_diagonal=force_diag) # covariance matrices for each ell: is shape (self.nbins,self.nbins,len(self.ells))
        if remove_bin is not None:
            covmat[remove_bin,remove_bin,:] = 1e30

        if print_nzs is not None: # assumes print_Nzs is an integer denoting bin
            bin_to_show = print_nzs            

        # calculate C_l derivatives wrt all the parameters
        shift_up_Cls = np.zeros((len(value_shifts),self.nbins,len(self.ells)))
        shift_down_Cls = np.zeros((len(value_shifts),self.nbins,len(self.ells)))
        Cl_derivs = np.zeros((len(value_shifts),self.nbins,len(self.ells)))
        for i, shift in enumerate(value_shifts):
            delta = np.zeros(len(value_shifts))
            delta[i] += shift

            #values to plug into Cl calc (deltas are all zero except for one param)
            fidshift_down = fiducial_cosmology - delta[:8]
            bias_shift_down = bias_params - delta[8:8+self.nbins]
            nz_shift_down = nz_params - delta[8+self.nbins:8+3*self.nbins]
            sz_shift_down = sz_params - delta[8+3*self.nbins:8+4*self.nbins]
            fidshift_up = fiducial_cosmology + delta[:8]
            bias_shift_up = bias_params + delta[8:8+self.nbins]
            nz_shift_up = nz_params + delta[8+self.nbins:8+3*self.nbins]
            sz_shift_up = sz_params + delta[8+3*self.nbins:8+4*self.nbins]
            

            if print_nzs is not None:
                if i-17 == bin_to_show:
                    shift_down_Cls[i] = self.general_cl_calc(subsample,fidshift_down,bias_shift_down,nz_shift_down,sz_shift_down,print_nzs=bin_to_show,limber_ell=limber)
                    shift_up_Cls[i] = self.general_cl_calc(subsample,fidshift_up,bias_shift_up,nz_shift_up,sz_shift_up,print_nzs=bin_to_show,limber_ell=limber)
                else:
                    shift_down_Cls[i] = self.general_cl_calc(subsample,fidshift_down,bias_shift_down,nz_shift_down,sz_shift_down,limber_ell=limber)
                    shift_up_Cls[i] = self.general_cl_calc(subsample,fidshift_up,bias_shift_up,nz_shift_up,sz_shift_up,limber_ell=limber)
            else:
                shift_down_Cls[i] = self.general_cl_calc(subsample,fidshift_down,bias_shift_down,nz_shift_down,sz_shift_down,limber_ell=limber)
                shift_up_Cls[i] = self.general_cl_calc(subsample,fidshift_up,bias_shift_up,nz_shift_up,sz_shift_up,limber_ell=limber)


            # computing two-sided numerical derivative
            Cl_derivs[i] = (shift_up_Cls[i] - shift_down_Cls[i]) / (2*shift)
            
        bin_fisher_info = np.zeros((len(value_shifts), self.nbins)) # for use in the force_diag and open_blackbox == True case
        
        for i, shifti in enumerate(value_shifts):
            for j, shiftj in enumerate(value_shifts):
                for l in range(len(self.ells)):
                    
                    # Skip this ell if it's above ell_max for all bins
                    if not np.any(self.ell_masks[:, l]):
                        continue
                        
                    inv_cov = np.linalg.inv(covmat[:,:,l])

                    # Apply masks to derivatives for this ell
                    masked_deriv_i = Cl_derivs[i, :, l].copy()
                    masked_deriv_j = Cl_derivs[j, :, l].copy()

                    # Zero out bins where this ell exceeds ell_max
                    for bin_idx in range(self.nbins):
                        if not self.ell_masks[bin_idx, l]:
                            masked_deriv_i[bin_idx] = 0
                            masked_deriv_j[bin_idx] = 0
                    
                    if i == j:
                        fishterms[l,i,i] = np.dot(masked_deriv_i,(np.matmul(inv_cov,masked_deriv_i)))
                        
                        if force_diag: # for looking at constraining power in each bin
                            for bin_idx in range(self.nbins):
                                if self.ell_masks[bin_idx, l]:
                                    # With diagonal covariance, each bin contributes independently
                                    bin_fisher_info[i, bin_idx] += masked_deriv_i[bin_idx]**2 * inv_cov[bin_idx, bin_idx]
                                    
                    if i > j: # avoids double counting
                        fishterms[l,i,j] = fishterms[l,j,i] = np.dot(masked_deriv_i,(np.matmul(inv_cov,masked_deriv_j)))

        fishmat = np.sum(fishterms,axis=0)

        if mag_prior:
            self.add_mag_priors(fishmat)

            
        if open_blackbox and force_diag:
            return fishmat, bin_fisher_info
        elif open_blackbox:
            return fishmat, fishterms, shift_up_Cls, shift_down_Cls
        else:
            return fishmat


    def fisher_bias(self, subsample, fisher_matrix, dCl, value_shifts="standard", fiducial_cosmology=None, bias_params=None, nz_params=None, sz_params=None, remove_bin=None, return_Gj=False, limber=1000):
        if (isinstance(value_shifts, str) and value_shifts == "standard"):
            fiducial_cosmology = np.array([0.25,0.05,0.67,0.81,0.96,-1.0,0.0,1e-24])
            bias_params = np.ones(self.nbins)
            nz_params = np.array([0]*self.nbins + [1]*self.nbins)
            sz_params = np.zeros(self.nbins)
            value_shifts = np.array([0.01*fid for fid in fiducial_cosmology[:5]] + [0.1,0.1,1.]  + [0.05]*self.nbins + [0.01]*self.nbins + [0.05]*self.nbins + [0.02]*self.nbins)

        if np.all(self.Cellmat[subsample]==0): # check to see if vanilla C_ls have been calculated yet, and if not, calculate now
            self.general_cl_calc(subsample,fiducial_cosmology,bias_params,nz_params,sz_params,cellmat=True,limber_ell=limber)
        
        Gj_terms = np.zeros((len(self.ells),len(value_shifts))) # as defined near (19) in https://arxiv.org/pdf/1806.02515
        covmat = self.generate_covariance_matrix(subsample) 
        if remove_bin is not None:
            covmat[remove_bin,remove_bin,:] = 1e30
         

        # calculate C_l derivatives wrt all the parameters
        shift_up_Cls = np.zeros((len(value_shifts),self.nbins,len(self.ells)))
        shift_down_Cls = np.zeros((len(value_shifts),self.nbins,len(self.ells)))
        Cl_derivs = np.zeros((len(value_shifts),self.nbins,len(self.ells)))
        for i, shift in enumerate(value_shifts):
            delta = np.zeros(len(value_shifts))
            delta[i] += shift

            #values to plug into Cl calc (deltas are all zero except for one param)
            fidshift_down = fiducial_cosmology - delta[:8]
            bias_shift_down = bias_params - delta[8:8+self.nbins]
            nz_shift_down = nz_params - delta[8+self.nbins:8+3*self.nbins]
            sz_shift_down = sz_params - delta[8+3*self.nbins:8+4*self.nbins]
            fidshift_up = fiducial_cosmology + delta[:8]
            bias_shift_up = bias_params + delta[8:8+self.nbins]
            nz_shift_up = nz_params + delta[8+self.nbins:8+3*self.nbins]
            sz_shift_up = sz_params + delta[8+3*self.nbins:8+4*self.nbins]
            

            shift_down_Cls[i] = self.general_cl_calc(subsample,fidshift_down,bias_shift_down,nz_shift_down,sz_shift_down,limber_ell=limber)
            shift_up_Cls[i] = self.general_cl_calc(subsample,fidshift_up,bias_shift_up,nz_shift_up,sz_shift_up,limber_ell=limber)

            # computing two-sided numerical derivative
            Cl_derivs[i] = (shift_up_Cls[i] - shift_down_Cls[i]) / (2*shift)
            
        
        for j, shiftj in enumerate(value_shifts):
            for l in range(len(self.ells)):
                
                # Skip this ell if it's above ell_max for all bins
                if not np.any(self.ell_masks[:, l]):
                    continue
                    
                inv_cov = np.linalg.inv(covmat[:,:,l])

                # Apply masks to derivatives for this ell
                masked_deriv = Cl_derivs[j, :, l].copy()

                # Zero out bins where this ell exceeds ell_max
                for bin_idx in range(self.nbins):
                    if not self.ell_masks[bin_idx, l]:
                        masked_deriv[bin_idx] = 0
                
                Gj_terms[l,j] = np.dot(masked_deriv,(np.matmul(inv_cov,dCl[:,l])))

        G_j = np.sum(Gj_terms,axis=0) # sum over ell

        inv_fish = np.linalg.inv(fisher_matrix)
        fisher_bias = np.zeros(len(value_shifts))
        for i in range(len(value_shifts)):
            fisher_bias[i] = np.dot(inv_fish[i],G_j)

        if return_Gj:
            return fisher_bias, G_j
        return fisher_bias


    def add_mag_priors(self,fishmat):
        """ Adds priors on s(z) from https://academic.oup.com/mnras/article/527/2/1760/7333977?login=false: 0.02 uncert
            Be Aware: This changes the fisher matrix that is put into the function!
        """
        mag_prior = 0.02
        for i in range(self.nbins):
            fishmat[8+3*self.nbins+i,8+3*self.nbins+i] += 1/mag_prior**2 # adding prior to diagonal of s(z) parameters


#------------------------------------------------------------------------------------------------------------------------------------------
# INCLUDING CROSS-CORRELATIONS BETWEEN SUBSAMPLES WHEN COMBINING THEM

    def comb_Cellmat(self, cosmology_params=None, bias_params=None, nz_pars=None, sz_params=None, limber_ell=1000, return_Cellmat=False, angcl_kwargs={}):
        """
        A matrix of auto- and cross-correlations between all bins and all 5 subsamples. As opposed to the previous Cellmat which had a separate index for subsample and thus not including subsample cross-correlation, this is one big matrix with shape (5*nbin, 5*nbin, len(ells)).
        """
        if cosmology_params is None:
            cosmology_params = np.array([0.25,0.05,0.67,0.81,0.96,-1.0,0.0,1e-24])
        if bias_params is None:
            bias_params = np.ones(self.nbins)
        if nz_pars is None:
            nz_pars = np.array([0]*self.nbins + [1]*self.nbins)
        if sz_params is None:
            sz_params = np.zeros(self.nbins)
        
        cosmos = ccl.Cosmology(Omega_c=cosmology_params[0],Omega_b=cosmology_params[1],h=cosmology_params[2],sigma8=cosmology_params[3],n_s=cosmology_params[4],
                               w0=cosmology_params[5],wa=cosmology_params[6],extra_parameters = {"camb": {"dark_energy_model": "ppf"}})
        # extra dark_energy_model thing is so that I can vary w0 less than -1.
        
        fNL = cosmology_params[7]
        z = self.zs
        n_bins = self.nbins

        # N(z) systematics shifts
        z_shifts = nz_pars[:self.nbins]
        stretches = nz_pars[self.nbins:]
        #constants
        delta_c = 1.68
        H0 = (cosmos.cosmo.params.h/ccl.physical_constants.CLIGHT_HMPC) # not sure about the denominator but there must be a hidden c=1 in the equation to fix up
        Omega_M = cosmos.cosmo.params.Omega_c+cosmos.cosmo.params.Omega_b 

        a = (1./(1+z))[::-1]
        k = np.logspace(-5,2,512)
        transfer_k_fNL = (np.log(k),1./k**2)



        kernels = []
        tracers=[]
        for subsample in range(5):
            Nzs = self.conv_Nzs[subsample]
            nzs = np.zeros_like(Nzs) # fixes a bug

            for n in range(n_bins):
                nzs[n] = nz_shift_stretch(Nzs[n],z_shifts[n],stretches[n],z)
            
            for i in range(n_bins):
                kernels.append(ccl.get_density_kernel(cosmos,dndz=(z,nzs[i])))
    
    
            for j in range(n_bins):
                #tracers.append(ccl.Tracer())
                bz = self.bz[subsample] * bias_params[j]
                if self.magnification is not None:
                    sz = self.sz + sz_params[j]
                    tracers.append(ccl.NumberCountsTracer(cosmos,dndz=(z,nzs[j]),bias=(z,bz),has_rsd=self.RSD,mag_bias=(z,sz)))
                if self.magnification is None:
                    tracers.append(ccl.NumberCountsTracer(cosmos,dndz=(z,nzs[j]),bias=(z,bz),has_rsd=self.RSD,mag_bias=None))

            bin_set = int((subsample)*(self.nbins))
            for l in range(n_bins):
                bz = self.bz[subsample] * bias_params[l] #multiplicative bias factor
                transfer_a_fNL = (a, (bz[::-1]-1)*3*fNL*delta_c*Omega_M*H0**2/ccl.growth_factor(cosmos,a)) # includes fNL bias
                tracers[int(bin_set+l)].add_tracer(cosmos, kernel=kernels[int(bin_set+l)], transfer_a=transfer_a_fNL, transfer_k = transfer_k_fNL)

        # C_ls
        cell_mat = np.zeros((int(5*self.nbins),int(5*self.nbins),len(self.ells)))
        for i in range(int(5*self.nbins)):
            cell_mat[i,i] = ccl.angular_cl(cosmos, tracers[i], tracers[i], self.ells, l_limber=limber_ell, **angcl_kwargs) # autocorrelations
        for j in range(int(5*self.nbins)):
            for k in range(int(5*self.nbins)):
                if j < k: # avoids double counting
                    cell_mat[j,k] = ccl.angular_cl(cosmos, tracers[j], tracers[k], self.ells, l_limber=limber_ell, **angcl_kwargs)
                cell_mat[k,j] = cell_mat[j,k]
        self.combined_Cellmat = cell_mat
        if return_Cellmat:
            return cell_mat



    def comb_covariance_element(self,ssample1,ssample2,a,b,c,d):
        """ Returns one element of the covariance matrix: Following eqn 399 from Huterer's notes, Cov[C_ab, C_cd] = const * [C_ac*C_bd + C_ad*C_bc] for one ell. These Cls include noise.
        This function returns a len(ell) array for all ells."""

        cellmat_ix1 = int(ssample1*self.nbins) #such that the a-th and b-th bins correspond to ssample1 when grabbing from comb_Cellmat
        cellmat_ix2 = int(ssample2*self.nbins)
        
        Cl_ac = self.combined_Cellmat[int(cellmat_ix1+a),int(cellmat_ix2+c)] + 1e-23 # these are all len(ell) arrays
        Cl_bd = self.combined_Cellmat[int(cellmat_ix1+b),int(cellmat_ix2+d)] + 1e-23
        Cl_ad = self.combined_Cellmat[int(cellmat_ix1+a),int(cellmat_ix2+d)] + 1e-23
        Cl_bc = self.combined_Cellmat[int(cellmat_ix1+b),int(cellmat_ix2+c)] + 1e-23
        # Adding noise terms onto the auto-Cls
        if ssample1 == ssample2 and a == c:
            Cl_ac += 1/self.Ngals[ssample1, a]
        if ssample1 == ssample2 and a == d:
            Cl_ad += 1/self.Ngals[ssample1, a]
        if ssample1 == ssample2 and b == c:
            Cl_bc += 1/self.Ngals[ssample1, b]
        if ssample1 == ssample2 and b == d:
            Cl_bd += 1/self.Ngals[ssample1, b]
        
        comb_covariance_elements = np.zeros(len(self.ells))
        for dex, ell in enumerate(self.ells):
            const = 1 / ((2*ell + 1) * self.fsky * self.delta_ells[dex])
            comb_covariance_elements[dex] = const * (Cl_ac[dex]*Cl_bd[dex] + Cl_ad[dex]*Cl_bc[dex])
        return comb_covariance_elements


    def combined_covariance_matrix(self, force_diagonal=False):
        """ Returns an array shape (5*nbins, 5*nbins, len(ells)): 
        Covariance on the auto powers including cross-correlations between all subsamples 
        Uses the combined_Cellmat structure via comb_covariance_element function."""
        
        total_bins = 5 * self.nbins
        covmat = np.zeros((total_bins, total_bins, len(self.ells)))
        
        # Loop over all combinations of (subsample, bin) pairs
        for i in range(total_bins):
            for j in range(total_bins):
                # Convert flat indices to (subsample, bin) pairs
                subsample1, bin1 = divmod(i, self.nbins)
                subsample2, bin2 = divmod(j, self.nbins)
                
                # For auto-powers: Cov[C_ii, C_jj] where we use a=b=bin1, c=d=bin2
                covmat[i, j] = self.comb_covariance_element(
                    subsample1, subsample2,  # subsamples for the two C_l terms
                    bin1, bin1,              # a=b for first auto-power C_ii
                    bin2, bin2               # c=d for second auto-power C_jj
                )
        
        if force_diagonal:
            covmat_diag = np.zeros_like(covmat)
            for l in range(len(self.ells)):
                np.fill_diagonal(covmat_diag[:,:,l], covmat[:,:,l].diagonal())
            return covmat_diag
        else:
            return covmat


    def combined_fisher_matrix(self, value_shifts="standard", fiducial_cosmology=None, bias_params=None, nz_params=None, sz_params=None, open_blackbox=False, force_diag=False, remove_bin=None, mag_prior=True, limber=1000):
        """ 
        Generates a fisher matrix where f_NL, cosmology parameters, bias params, N(z) params, and s(z) params are all modeled.
        value_shifts is an array of the size step from fiducial that will be taken for each cosmology&bias parameter in the 
        numerical derivative.
        
        Setting open_blackbox to true will return, in addition to the fisher matrix, the individual fisher terms that sum up 
        to the matrix (allowing insight into which ells contribute most to constraining certain parameters)
        as well as all the Cl derivatives with respect to the different parameters.

        Setting force_diag to true sets all off-diagonal covariance matrix terms to zero (no correlation between Cls)

        remove_bin sets the covariance matrix element of the selected bin to near-infinity, effectively removing that bin's 
        fisher information (thus allowing insight into how much that bin contributed)
        """


        if (isinstance(value_shifts, str) and value_shifts == "standard"):
            fiducial_cosmology = np.array([0.25,0.05,0.67,0.81,0.96,-1.0,0.0,1e-24])
            bias_params = np.ones(self.nbins)
            nz_params = np.array([0]*self.nbins + [1]*self.nbins)
            sz_params = np.zeros(self.nbins)
            value_shifts = np.array([0.01*fid for fid in fiducial_cosmology[:5]] + [0.1,0.1,1.]  + [0.05]*self.nbins + [0.01]*self.nbins + [0.05]*self.nbins + [0.02]*self.nbins)

        if not hasattr(self, 'combined_Cellmat'): # check to see if vanilla Cls have been calculated yet; if not, calculate now
            self.comb_Cellmat(fiducial_cosmology,bias_params,nz_params,sz_params,limber_ell=limber)
        
        fishterms = np.zeros((len(self.ells),len(value_shifts),len(value_shifts)))
        covmat = self.combined_covariance_matrix(force_diagonal=force_diag) # covariance matrices for each ell: is shape (5*self.nbins,5*self.nbins,len(self.ells)); includes cross power between subsamples
        if remove_bin is not None:
            for ss in range(5):
                ix = int(ss*self.nbins)
                covmat[int(ix+remove_bin),int(ix+remove_bin),:] = 1e30

        deriv_matrices = [] # will get filled up w/ the dif subsamples
        for subsample in range(5):
            # calculate C_l derivatives wrt all the parameters
            shift_up_Cls = np.zeros((len(value_shifts),self.nbins,len(self.ells)))
            shift_down_Cls = np.zeros((len(value_shifts),self.nbins,len(self.ells)))
            Cl_derivs = np.zeros((len(value_shifts),self.nbins,len(self.ells)))
            for i, shift in enumerate(value_shifts):
                delta = np.zeros(len(value_shifts))
                delta[i] += shift
    
                # values to plug into Cl calc (deltas are all zero except for one param at a time)
                fidshift_down = fiducial_cosmology - delta[:8]
                bias_shift_down = bias_params - delta[8:8+self.nbins]
                nz_shift_down = nz_params - delta[8+self.nbins:8+3*self.nbins]
                sz_shift_down = sz_params - delta[8+3*self.nbins:8+4*self.nbins]
                fidshift_up = fiducial_cosmology + delta[:8]
                bias_shift_up = bias_params + delta[8:8+self.nbins]
                nz_shift_up = nz_params + delta[8+self.nbins:8+3*self.nbins]
                sz_shift_up = sz_params + delta[8+3*self.nbins:8+4*self.nbins]
                
    
    
                shift_down_Cls[i] = self.general_cl_calc(subsample,fidshift_down,bias_shift_down,nz_shift_down,sz_shift_down,limber_ell=limber)
                shift_up_Cls[i] = self.general_cl_calc(subsample,fidshift_up,bias_shift_up,nz_shift_up,sz_shift_up,limber_ell=limber)
    
    
                # computing two-sided numerical derivative
                Cl_derivs[i] = (shift_up_Cls[i] - shift_down_Cls[i]) / (2*shift)

            deriv_matrices.append(Cl_derivs)

        combined_Cl_derivs = np.concatenate(deriv_matrices,axis=1) # stacking the different subsamples along the bin axis
            
        bin_fisher_info = np.zeros((len(value_shifts), self.nbins)) # for use in the force_diag and open_blackbox == True case
        
        for i, shifti in enumerate(value_shifts):
            for j, shiftj in enumerate(value_shifts):
                for l in range(len(self.ells)):
                    
                    # Skip this ell if it's above ell_max for all bins
                    if not np.any(self.ell_masks[:, l]):
                        continue
                        
                    inv_cov = np.linalg.inv(covmat[:,:,l])

                    # Apply masks to derivatives for this ell
                    masked_deriv_i = combined_Cl_derivs[i, :, l].copy()
                    masked_deriv_j = combined_Cl_derivs[j, :, l].copy()

                    # Zero out bins where this ell exceeds ell_max
                    for bin_idx in range(self.nbins):
                        if not self.ell_masks[bin_idx, l]:
                            for ss in range(5):
                                ix = int(ss*self.nbins)
                                masked_deriv_i[ix+bin_idx] = 0
                                masked_deriv_j[ix+bin_idx] = 0
                    
                    if i == j:
                        fishterms[l,i,i] = np.dot(masked_deriv_i,(np.matmul(inv_cov,masked_deriv_i)))
                        
                        if force_diag: # for looking at constraining power in each bin
                            for bin_idx in range(self.nbins):
                                if self.ell_masks[bin_idx, l]:
                                    for ss in range(5):
                                        ix = int(ss*self.nbins)
                                        # With diagonal covariance, each bin contributes independently
                                        bin_fisher_info[i, int(ix+bin_idx)] += masked_deriv_i[int(ix+bin_idx)]**2 * inv_cov[int(ix+bin_idx), int(ix+bin_idx)]
                                    
                    if i > j: # avoids double counting
                        fishterms[l,i,j] = fishterms[l,j,i] = np.dot(masked_deriv_i,(np.matmul(inv_cov,masked_deriv_j)))

        fishmat = np.sum(fishterms,axis=0)

        if mag_prior:
            self.add_mag_priors(fishmat)

            
        if open_blackbox and force_diag:
            return fishmat, bin_fisher_info
        elif open_blackbox:
            return fishmat, fishterms, shift_up_Cls, shift_down_Cls
        else:
            return fishmat



    def combined_fisher_bias(self, fisher_matrix, dCl, value_shifts="standard", fiducial_cosmology=None, bias_params=None, nz_params=None, sz_params=None, remove_bin=None, return_Gj=False, limber=1000):
        if (isinstance(value_shifts, str) and value_shifts == "standard"):
            fiducial_cosmology = np.array([0.25,0.05,0.67,0.81,0.96,-1.0,0.0,1e-24])
            bias_params = np.ones(self.nbins)
            nz_params = np.array([0]*self.nbins + [1]*self.nbins)
            sz_params = np.zeros(self.nbins)
            value_shifts = np.array([0.01*fid for fid in fiducial_cosmology[:5]] + [0.1,0.1,1.]  + [0.05]*self.nbins + [0.01]*self.nbins + [0.05]*self.nbins + [0.02]*self.nbins)

        
        Gj_terms = np.zeros((len(self.ells),len(value_shifts))) # as defined near (19) in https://arxiv.org/pdf/1806.02515
        covmat = self.combined_covariance_matrix()
        if remove_bin is not None:
            for ss in range(5):
                ix = int(ss*self.nbins)
                covmat[int(ix+remove_bin),int(ix+remove_bin),:] = 1e30
         
        deriv_matrices = []
        # calculate C_l derivatives wrt all the parameters
        for subsample in range(5):
            shift_up_Cls = np.zeros((len(value_shifts),self.nbins,len(self.ells)))
            shift_down_Cls = np.zeros((len(value_shifts),self.nbins,len(self.ells)))
            Cl_derivs = np.zeros((len(value_shifts),self.nbins,len(self.ells)))
            for i, shift in enumerate(value_shifts):
                delta = np.zeros(len(value_shifts))
                delta[i] += shift
    
                #values to plug into Cl calc (deltas are all zero except for one param)
                fidshift_down = fiducial_cosmology - delta[:8]
                bias_shift_down = bias_params - delta[8:8+self.nbins]
                nz_shift_down = nz_params - delta[8+self.nbins:8+3*self.nbins]
                sz_shift_down = sz_params - delta[8+3*self.nbins:8+4*self.nbins]
                fidshift_up = fiducial_cosmology + delta[:8]
                bias_shift_up = bias_params + delta[8:8+self.nbins]
                nz_shift_up = nz_params + delta[8+self.nbins:8+3*self.nbins]
                sz_shift_up = sz_params + delta[8+3*self.nbins:8+4*self.nbins]
                
    
                shift_down_Cls[i] = self.general_cl_calc(subsample,fidshift_down,bias_shift_down,nz_shift_down,sz_shift_down,limber_ell=limber)
                shift_up_Cls[i] = self.general_cl_calc(subsample,fidshift_up,bias_shift_up,nz_shift_up,sz_shift_up,limber_ell=limber)
    
                # computing two-sided numerical derivative
                Cl_derivs[i] = (shift_up_Cls[i] - shift_down_Cls[i]) / (2*shift)

            deriv_matrices.append(Cl_derivs)

        combined_Cl_derivs = np.concatenate(deriv_matrices,axis=1) # stacking the different subsamples along the bin axis
            
        
        for j, shiftj in enumerate(value_shifts):
            for l in range(len(self.ells)):
                
                # Skip this ell if it's above ell_max for all bins
                if not np.any(self.ell_masks[:, l]):
                    continue
                    
                inv_cov = np.linalg.inv(covmat[:,:,l])

                # Apply masks to derivatives for this ell
                masked_deriv = combined_Cl_derivs[j, :, l].copy()

                # Zero out bins where this ell exceeds ell_max
                for bin_idx in range(self.nbins):
                    if not self.ell_masks[bin_idx, l]:
                        for ss in range(5):
                            ix = int(ss*self.nbins)
                            masked_deriv[ix+bin_idx] = 0
                
                Gj_terms[l,j] = np.dot(masked_deriv,(np.matmul(inv_cov,dCl[:,l])))

        G_j = np.sum(Gj_terms,axis=0) # sum over ell

        inv_fish = np.linalg.inv(fisher_matrix)
        fisher_bias = np.zeros(len(value_shifts))
        for i in range(len(value_shifts)):
            fisher_bias[i] = np.dot(inv_fish[i],G_j)

        if return_Gj:
            return fisher_bias, G_j
        return fisher_bias

#------------------------------------------------------------------------------------------------------------------------------------------

def k_to_ell(cosmo,z,k=None,ell=None):
    """Crude converts k to ell at a given z & vice versa"""
    
    if k is not None:
        l = k * ccl.background.comoving_radial_distance(cosmo, 1/(1+z))
        return l
    if ell is not None:
        K = ell / ccl.background.comoving_radial_distance(cosmo, 1/(1+z))
        return K


def nz_shift_stretch(N_z,z_shift,stretch,z,delta_z=0.001):
    '''
    for parametrizing redshift systematics
    z_shift is the amount in z the entire N(z) gets translated
    stretch is a factor where if > 1 stretches N(z) out and if < 1 squeezes it in
    z is the normal z array that N(z) is created with
    delta_z is the width in z spacing (z[1]-z[0] if evenly spaced)
    '''
    # first shift
    shifted_Nz = np.zeros_like(N_z)
    delta = round(z_shift/delta_z)
    if delta > 0:  # Shift right
        shifted_Nz[delta:] = N_z[:-delta]
    elif delta < 0:  # Shift left
        # Convert negative delta to positive for easier handling
        delta = abs(delta)
        shifted_Nz[:-delta] = N_z[delta:]
    else:  # delta == 0, no shift
        shifted_Nz = copy.deepcopy(N_z)

    # next stretch
    zmean = np.average(z,weights=shifted_Nz)
    f = scipy.interpolate.interp1d(stretch*(z-zmean)+zmean, shifted_Nz, kind='linear', fill_value=0.0, bounds_error=False)
    nz_stretched = f(z)
    
    # finally if anything's been done, apodize lower end because N(z=0) needs be zero:
    if z_shift != 0 or stretch != 1:
        window_endval=0.015
        window_factor = np.pi / window_endval
        window_x = np.linspace(0,window_endval,round(window_endval/delta_z))
        window_func = ((np.cos((np.array(window_x)*window_factor - np.pi)) + 1) / 2)
        nz_stretched[:round(window_endval/delta_z)] *= window_func
    return nz_stretched

def create_bins(Nbins, skew=1, bounds=(0, 3.4)):
    # Even spacing case
    if skew == 1 or skew == 'even':
        space = (bounds[1] - bounds[0]) / Nbins
        binedges = np.array([bounds[0]])
        val = bounds[0]
        for n in range(Nbins):
            val += space
            binedges = np.append(binedges, val)
    # Skewed case
    elif isinstance(skew, (int, float)):
        binedges = np.array([bounds[0]])
        val = bounds[0]
        
        # Calculate base width (width if bins were evenly distributed)
        base_width = (bounds[1] - bounds[0]) / Nbins
        
        # Normalize so that:
        # - skew=1: Even spacing (width = base_width for all bins)
        # - skew>1: Increasingly wider bins at higher redshifts
        # - skew<1: Narrower bins at higher redshifts
        
        for n in range(Nbins):
            # Calculate bin mean (approximate as current edge value)
            bin_mean = val
            
            # Calculate width based on bin mean
            width = base_width * (1 + (skew - 1) * bin_mean)
            
            val += width
            binedges = np.append(binedges, val)
        
        # Rescale to exactly match the bounds
        binedges = bounds[0] + (binedges - bounds[0]) * (bounds[1] - bounds[0]) / (binedges[-1] - bounds[0])
        
    return binedges


def cov_to_corr(covariance_matrix): # input covmat will be inverse fisher matrix
    
    # Verify the input is a square matrix
    if len(covariance_matrix.shape) != 2 or covariance_matrix.shape[0] != covariance_matrix.shape[1]:
        raise ValueError("Covariance matrix must be square")
    
    # Calculate standard deviations for each variable
    std_devs = np.sqrt(np.diag(covariance_matrix))
    
    # Create outer product of standard deviations
    outer_std = np.outer(std_devs, std_devs)
    
    # Calculate correlation matrix
    correlation_matrix = covariance_matrix / outer_std
    return correlation_matrix