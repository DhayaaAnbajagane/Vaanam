import numpy as np
from scipy import interpolate
import fitsio

__all__ = ['BaseResponseMatric', 'ROSATResponseMatrix', 'EnergyBandPass']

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
            out[i]  = np.trapz(weights, self.E)

        if len(out) == 1: out = out[0]
            
        return out


class ROSATResponseMatrix(BaseResponseMatrix):

    def _setup(self):

        fitsfile = fitsio.FITS(self.file)
        header1  = fitsfile[1].read_header()
        
        detchans = int(header1["DETCHANS"])
        tlmin4   = int(header1.get("TLMIN4", 1))  # usually 1 for OGIP channel numbering


        data     = fitsfile[1].read()
        energ_lo = data["ENERG_LO"]
        energ_hi = data["ENERG_HI"]
        energ_ci = (energ_lo + energ_hi)/2 #Center of energy_in array

        odata    = fitsfile[2].read()
        energ_co = (odata['E_MIN'] + odata['E_MAX'])/2 #Center of energy_in array
        denergy  = odata['E_MAX'] - odata['E_MIN']

        n_energy = energ_ci.size
        rmf      = np.zeros((n_energy, detchans), dtype=np.float32)

        for i in range(n_energy):
            row   = data[i]
            ngrps = int(row["N_GRP"])

            # Handle scalar vs array cases robustly
            f_chan = np.atleast_1d(row["F_CHAN"]).astype(int)
            n_chan = np.atleast_1d(row["N_CHAN"]).astype(int)
            matrix_vals = np.atleast_1d(row["MATRIX"]).astype(np.float32)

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



        


