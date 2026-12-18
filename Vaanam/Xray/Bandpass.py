"""
Energy bandpasses and instrument response matrices for X-ray observations.

:class:`EnergyBandPass` defines a band by tabulated weights, and
:class:`ROSATResponseMatrix` and :class:`eROSITAResponseMatrix` read OGIP response
files to give the band-weighted response as a function of photon energy.
"""

import numpy as np
from scipy import interpolate
from astropy.io import fits
from scipy.integrate import trapezoid

__all__ = ['BaseResponseMatrix', 'ROSATResponseMatrix', 'eROSITAResponseMatrix', 'EnergyBandPass']

class BaseResponseMatrix:
    """
    Instrument response to photons of a given energy, weighted by an energy bandpass.

    The response matrix gives the probability density for a photon of true energy
    ``E_in`` to be detected at energy ``E_out``. Combined with the weights of an
    :class:`EnergyBandPass` defined on detected energies, it gives the response of
    the instrument in that band as a function of the true photon energy. Subclasses
    read the matrix from a file in :meth:`_setup`, which must set ``self.matrix``.

    Parameters
    ----------
    EnergyBandPass : EnergyBandPass
        Bandpass on the detected energies. Its grid ``EnergyBandPass.E`` (keV) is
        the grid used to integrate over detected energy.
    file : str
        Path to the response-matrix file.

    Attributes
    ----------
    EnergyBandPass : EnergyBandPass
        The detected-energy bandpass.
    file : str
        Path to the response-matrix file.
    E : numpy.ndarray
        Detected-energy grid in keV, copied from ``EnergyBandPass.E``.
    matrix : callable
        Interpolator returning the response density at ``(E_in, E_out)`` pairs.
    """

    def __init__(self, EnergyBandPass, file):
        
        self.EnergyBandPass = EnergyBandPass
        self.file           = file
        self.E              = np.array(EnergyBandPass.E)
        self._setup()    

    def _setup(self):

        pass

    def kernel(self, E_in):
        r"""
        Band-weighted response as a function of true photon energy.

        For each true energy, this integrates the response matrix times the bandpass
        weights over detected energy,
        :math:`K(E_{\rm in}) = \int R(E_{\rm in}, E_{\rm out})\, w(E_{\rm out})\, dE_{\rm out}`.

        Parameters
        ----------
        E_in : float or array_like
            True photon energies in keV, as a scalar or 1D array.

        Returns
        -------
        kernel : float or numpy.ndarray
            Band-weighted response at each energy. A scalar is returned for a
            single energy. For ROSAT and eROSITA response files the effective
            area is included in the matrix, so the kernel has units of the
            effective area (cm^2) times the bandpass weight.
        """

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
    """
    Response matrix read from an OGIP-format ROSAT response file.

    The file's first extension holds the matrix (``ENERG_LO``, ``ENERG_HI``,
    ``N_GRP``, ``F_CHAN``, ``N_CHAN``, ``MATRIX``) and the second holds the channel
    energy bounds (``E_MIN``, ``E_MAX``). The matrix is divided by the channel
    widths to turn it into a density in detected energy, and is then linearly
    interpolated on the grid of true and detected channel-center energies (zero
    outside it). Parameters are as in :class:`BaseResponseMatrix`.
    """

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
    """
    Response matrix read from an OGIP-format eROSITA response file.

    The file is read in the same way as in :class:`ROSATResponseMatrix`. A response
    file that includes the effective area can be made from the eROSITA RMF and ARF
    files with :func:`Vaanam.utils.erosita.make_erOSITA_rsp`.
    """
    pass

    #There is currently no need to modify the ROSAT methods to handle eROSITA.


class EffectiveArea:
    """
    Placeholder for a standalone effective-area model.

    Not implemented: creating an instance raises :class:`NotImplementedError`. For
    ROSAT and eROSITA, the effective area is included in the response matrix (see
    :class:`ROSATResponseMatrix` and :class:`eROSITAResponseMatrix`).
    """

    def __init__(self):
        raise NotImplementedError("We have not yet setup the Effective Area model. "
                                  "In ROSAT/eROSITA models, it is contained in the Response Matrix.")



class EnergyBandPass:
    """
    Energy bandpass given by tabulated weights.

    Parameters
    ----------
    E_kev : array_like
        Increasing energy grid in keV.
    w : array_like
        Bandpass weight at each energy, e.g. 1 inside the band and 0 outside.

    Attributes
    ----------
    E : array_like
        Energy grid in keV.
    w : array_like
        Bandpass weights.
    """

    def __init__(self, E_kev, w):

        self.E = E_kev
        self.w = w

    def kernel(self, E_kev_in):
        """
        Bandpass weight at the given energies.

        Parameters
        ----------
        E_kev_in : float or array_like
            Energies in keV.

        Returns
        -------
        w : float or numpy.ndarray
            Weights linearly interpolated from the tabulated values, and zero
            outside the tabulated energy range.
        """
        return np.interp(E_kev_in, self.E, self.w, left = 0, right = 0)

