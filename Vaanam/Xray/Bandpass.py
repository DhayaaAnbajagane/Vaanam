import numpy as np
from scipy import interpolate
from astropy.io import fits
from scipy.integrate import trapezoid

__all__ = ['BaseResponseMatrix', 'ROSATResponseMatrix', 'eROSITAResponseMatrix', 'EnergyBandPass']

class BaseResponseMatrix:

    def __init__(self, EnergyBandPass, file):
        
        self.EnergyBandPass = EnergyBandPass
        self.file           = file
        self.E              = np.array(EnergyBandPass.E)
        self._setup()    

    def _setup(self):

        pass

    def kernel(self, E_in):

        E_in = np.atleast_1d(E_in)
        
        assert len(E_in.shape) == 1, "Please pass E_in as a 1D array"
        
        out = np.zeros_like(E_in)
        tmp = np.ones_like(self.E)

        for i in range(out.size):
            weights = self.matrix((E_in[i] * tmp, self.E),)
            weights = weights * self.EnergyBandPass.w
            out[i]  = trapezoid(weights, self.E)

        if len(out) == 1: out = out[0]
            
        return out


class ROSATResponseMatrix(BaseResponseMatrix):

    def _setup(self):

        with fits.open(self.file, memmap=False) as hdul:
            header1 = hdul[1].header

            detchans = int(header1["DETCHANS"])
            tlmin4   = int(header1.get("TLMIN4", 1))  # usually 1 for OGIP channel numbering

            data = hdul[1].data
            energ_lo = np.asarray(data["ENERG_LO"], dtype=float)
            energ_hi = np.asarray(data["ENERG_HI"], dtype=float)
            energ_ci = (energ_lo + energ_hi)/2 #Center of energy_in array

            odata    = hdul[2].data
            energ_co = (np.asarray(odata["E_MIN"], dtype=float) + 
                        np.asarray(odata["E_MAX"], dtype=float))/2 #Center of energy_out array
            denergy  = np.asarray(odata["E_MAX"], dtype=float) - np.asarray(odata["E_MIN"], dtype=float)

            n_energy = energ_ci.size
            rmf      = np.zeros((n_energy, detchans), dtype=np.float32)

            for i in range(n_energy):
                row   = data[i]
                ngrps = int(row["N_GRP"])

                # Astropy returns fixed-length/variable-length FITS table cells as
                # array-like objects. np.asarray(...).ravel() makes the scalar,
                # fixed-vector, and variable-vector cases behave like fitsio did.
                f_chan = np.asarray(row["F_CHAN"]).ravel().astype(int)
                n_chan = np.asarray(row["N_CHAN"]).ravel().astype(int)
                matrix_vals = np.asarray(row["MATRIX"]).ravel().astype(np.float32)

                offset = 0
                for g in range(ngrps):
                    first_chan = f_chan[g]
                    n_this = n_chan[g]

                    # Convert FITS channel numbering to Python 0-based indexing
                    start = first_chan - tlmin4
                    stop = start + n_this

                    rmf[i, start:stop] = matrix_vals[offset:offset + n_this]
                    offset += n_this

        #From my tests, rsp matrix is in units of p * dE. So I divide it by dE,
        #since we will interpolate p over different arrays of energy, so having the
        #dE factor in there is wrong.
        rmf = rmf / denergy[None, :]

        #Now build the matrix
        self.matrix = interpolate.RegularGridInterpolator((energ_ci, energ_co), rmf, 
                                                          fill_value = 0.0, bounds_error = False, method = 'linear')
        

class eROSITAResponseMatrix(ROSATResponseMatrix):
    pass

    #There is currently no need to modify the ROSAT methods to handle eROSITA.


class EffectiveArea:

    def __init__(self):
        raise NotImplementedError("We have not yet setup the Effective Area model. "
                                  "In ROSAT/eROSITA models, it is contained in the Response Matrix.")



class EnergyBandPass:

    def __init__(self, E_kev, w):

        self.E = E_kev
        self.w = w

    def kernel(self, E_kev_in):
        return np.interp(E_kev_in, self.E, self.w, left = 0, right = 0)

