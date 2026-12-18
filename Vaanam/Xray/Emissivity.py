"""
Band-integrated emissivity of hot plasma from the APEC atomic database.

:func:`download_apec_files` fetches the APEC tables, and
:class:`ConstructEmissivityAPEC` tabulates the emissivity in an observed band on a
grid of temperature, metallicity and redshift.
"""

import numpy as np
from astropy.io import fits
from tqdm import tqdm

import os, shutil, subprocess, tempfile

__all__ = ['download_apec_files', 'ConstructEmissivityAPEC']

#CODATA 2022 values
K_to_keV = 1.380649E-23 / 1.602176634E-19 * 1e-3


def download_apec_files(outdir):
    """
    Download the APEC plasma emission tables from AtomDB.

    Downloads the AtomDB APEC v3.1.3 release with ``wget``, extracts it with
    ``tar``, and copies the line and continuum tables (``apec_line.fits`` and
    ``apec_coco.fits``) into ``outdir``. Both ``wget`` and ``tar`` must be
    available on the system path, and the download needs internet access.

    Parameters
    ----------
    outdir : str
        Directory to copy the two files into. It is created if it does not exist.
        Pass the same directory as ``apec_dir`` to :class:`ConstructEmissivityAPEC`.
    """
    url = "http://www.atomdb.org/download_process?fname=apec_v3_1_3"

    # Make sure output directory exists
    os.makedirs(outdir, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        print(f"Using temporary directory: {tmpdir}")

        # Step 1: wget download
        subprocess.run(
            [
                "wget",
                "--content-disposition",
                url,
            ],
            cwd=tmpdir,
            check=True,
        )

        # Find the downloaded tar file (name comes from server)
        tar_files = [f for f in os.listdir(tmpdir) if f.endswith(".tar.bz2")]
        if not tar_files:
            raise RuntimeError("Download failed: no .tar.bz2 file found")

        tar_path = os.path.join(tmpdir, tar_files[0])
        print(f"Downloaded: {tar_path}")

        # Step 2: extract
        subprocess.run(
            ["tar", "-xjf", tar_path],
            cwd=tmpdir,
            check=True,
        )

        # Step 3: locate apec_coco.fits and apec_line.fits; they may be inside subdirectories.
        coco_path = None
        line_path = None
        for root, _, files in os.walk(tmpdir):
            if "apec_coco.fits" in files:
                coco_path = os.path.join(root, "apec_coco.fits")
            if "apec_line.fits" in files:
                line_path = os.path.join(root, "apec_line.fits")
            if coco_path is not None and line_path is not None:
                break

        if coco_path is None: raise RuntimeError("Could not find apec_coco.fits after extraction")
        if line_path is None: raise RuntimeError("Could not find apec_line.fits after extraction")

        # Step 4: copy to output directory
        dest_path = os.path.join(outdir, "apec_coco.fits")
        shutil.copy(coco_path, dest_path)
        print(f"Copied to: {dest_path}")

        dest_path = os.path.join(outdir, "apec_line.fits")
        shutil.copy(line_path, dest_path)
        print(f"Copied to: {dest_path}")


class ConstructEmissivityAPEC:
    """
    Tabulate the band-integrated emissivity of a hot plasma from the APEC tables.

    The emissivity is computed on a grid of temperature, metallicity and redshift
    (see :meth:`construct`) for use in X-ray maps of hot gas. The APEC tables can
    be downloaded with :func:`download_apec_files`.

    Parameters
    ----------
    apec_dir : str
        Directory containing ``apec_line.fits`` and ``apec_coco.fits``.
    pad_high_T : bool, optional
        If True, extend the temperature grid beyond the highest APEC temperature
        up to ``max_T`` with 20 log-spaced points, extrapolating the emissivity as
        a power law in temperature.
    max_T : float, optional
        Highest temperature of the padded grid, in K.
    n_der : int, optional
        Number of the highest-temperature APEC points used to estimate the
        power-law slope for the extrapolation.
    n_E_int : int, optional
        Number of energy-bin edges used to integrate the spectrum over the band.
    """

    def __init__(self, apec_dir, pad_high_T = True, max_T = 1e10, n_der = 5, n_E_int = 100):

        self.apec_dir   = apec_dir
        self.pad_high_T = pad_high_T
        self.max_T      = max_T
        self.n_der      = n_der
        self.n_E_int    = n_E_int


    def construct(self, Bandpass, metal_grid, z_grid):
        """
        Compute the emissivity grid in an observed-frame energy band.

        For each APEC temperature and each redshift, the line and continuum
        emission of the first 30 elements is binned on the rest-frame energies
        that redshift into the band (the bandpass energy range times ``1 + z``).
        Each bin is then weighted by ``Bandpass.kernel`` at the corresponding
        observed energy and the bins are summed. Hydrogen and helium are kept at
        their APEC (solar) abundances, and the heavier elements are scaled by the
        metallicity.

        Parameters
        ----------
        Bandpass : object
            Observed-frame band, with an energy grid ``Bandpass.E`` in keV and a
            ``Bandpass.kernel(E)`` method giving the weight at observed energy
            ``E``, e.g. an :class:`~Vaanam.Xray.Bandpass.EnergyBandPass` or a
            response matrix from :mod:`Vaanam.Xray.Bandpass`.
        metal_grid : array_like
            Metallicities in units of the solar abundance.
        z_grid : array_like
            Redshifts.

        Returns
        -------
        T_kelvin : numpy.ndarray
            Temperature grid in K, including any padded high temperatures.
        metal_grid : array_like
            The input metallicity grid.
        z_grid : array_like
            The input redshift grid.
        J_grid : numpy.ndarray
            Band-integrated emissivity with shape
            ``(len(T_kelvin), len(metal_grid), len(z_grid))``, in the APEC
            emissivity units (photons cm^3 s^-1) times the units of the bandpass
            weights.
        """

        line_file = os.path.join(self.apec_dir, 'apec_line.fits')
        cont_file = os.path.join(self.apec_dir, 'apec_coco.fits')

        # memmap=True avoids loading the whole huge APEC files at once. We copy
        # only the current HDU's needed columns into native NumPy arrays below.
        with fits.open(line_file, memmap=True) as line, fits.open(cont_file, memmap=True) as cont:
            kT_grid = _native_column(line[1].data, 'kT', dtype=float).ravel()

            n_T         = len(kT_grid)
            n_T_pad     = 20 if self.pad_high_T else 0
            T_kelvin    = kT_grid / K_to_keV
            E_min_obs   = np.min(Bandpass.E) #These are the min/max of the bandpass' energy grid
            E_max_obs   = np.max(Bandpass.E) #These are the min/max of the bandpass' energy grid
            n_Z    = len(metal_grid)
            n_z    = len(z_grid)
            n_elem = 30
            J_grid = np.zeros((n_T + n_T_pad, n_Z, n_z))

            print(f"Computing {n_Z} metallicities x {n_z} redshifts x {n_T} temperatures")


            #Compute the bandpass weights once. We don't need to repeat this many times
            #since the weights are defined with the observed energies, not rest-frame ones
            ebins_obs = np.linspace(E_min_obs, E_max_obs, self.n_E_int)
            emids_obs = (ebins_obs[:-1] + ebins_obs[1:])/2
            w_obs     = Bandpass.kernel(emids_obs)
        
            with tqdm(total=n_z * n_T * n_elem, desc="Computing spectra", unit = " elem") as pbar:

                for iT in range(n_T):
                    hdu_index = iT + 2 #First 2 hdus are utilities, rest are for each temp

                    line_elem, line_lambda, line_eps = _load_line_hdu(line, hdu_index)
                    cdat = _load_cont_hdu(cont, hdu_index)

                    # Pre-index the current temperature HDU by atomic number once.
                    line_by_Z = {}
                    cont_by_Z = {}
                    for Z in range(1, 1 + n_elem):
                        line_by_Z[Z] = np.where((line_elem == Z) & (line_lambda > 0))[0]
                        cont_by_Z[Z] = np.where(cdat['Z'] == Z)[0]

                    for iz, z in enumerate(z_grid):

                        # Rest-frame energy band shifts with redshift
                        # We set the limits based on the GRID of the energy bandpass
                        # The w_obs function actually determines what energy is the
                        # maximum or minimum contributing energy here.
                        E_lo = E_min_obs * (1 + z)
                        E_hi = E_max_obs * (1 + z)

                        # lin-spaced energy grid over rest-frame band
                        ebins = np.linspace(E_lo, E_hi, self.n_E_int)
                        emids = (ebins[:-1] + ebins[1:])/2
                        dE    = np.diff(ebins)

                        # Compute per-element spectra once, split light vs metals
                        # Epsilon already at solar abundance
                        spec_light  = np.zeros(len(emids)) # H + He (scale=1)
                        spec_metals = np.zeros(len(emids)) # metals at 1x solar (will scale by metallicity)

                        for Z in range(1, 1 + n_elem):
                            spec_Z = np.zeros(len(emids))

                            # Lines -- don't need dE factor since line amplitude is 
                            # A delta function integrated over energy
                            idx = line_by_Z[Z]
                            if idx.size:
                                e_keV = 12.398 / line_lambda[idx]
                                eps   = line_eps[idx]
                                inr   = (e_keV >= E_lo) & (e_keV <= E_hi)
                                if np.any(inr):
                                    ibins = np.searchsorted(ebins, e_keV[inr]) - 1
                                    valid = (ibins >= 0) & (ibins < len(spec_Z))
                                    np.add.at(spec_Z, ibins[valid], eps[inr][valid])

                            # Continuum --- this does get integrated over dE, so we
                            # include the factor
                            for row_i in cont_by_Z[Z]:
                                ec, c = _paired_vector_cells(
                                    cdat['E_Cont'], cdat['Continuum'], row_i, cdat['N_Cont'][row_i],
                                    'E_Cont', 'Continuum'
                                )
                                ep, p = _paired_vector_cells(
                                    cdat['E_Pseudo'], cdat['Pseudo'], row_i, cdat['N_Pseudo'][row_i],
                                    'E_Pseudo', 'Pseudo'
                                )

                                if ec.size > 1:
                                    spec_Z += np.interp(emids, ec, c, left=0, right=0) * dE
                                if ep.size > 1:
                                    spec_Z += np.interp(emids, ep, p, left=0, right=0) * dE

                            if Z <= 2: spec_light  += spec_Z
                            else:      spec_metals += spec_Z
                                
                            pbar.update(1)

                        # Apply each metallicity, just a scalar multiply
                        # Also include the bandpass weightings, that will
                        # incorporate a wide variety of effects
                        for iZ, met in enumerate(metal_grid):
                            J_grid[iT, iZ, iz] = np.sum((spec_light + met * spec_metals) * w_obs)


        if self.pad_high_T:

            #Build a consistent grid from Tmax, but drop Tmax since it already exists in the current grid
            T_pad_kelvin = np.geomspace(T_kelvin.max(), self.max_T, n_T_pad + 1)[1:]

            logT     = np.log(T_kelvin)
            logT_pad = np.log(T_pad_kelvin)

            for Zi in range(n_Z):
                for zi in range(n_z):
                    y = J_grid[:n_T, Zi, zi]
                    
                    # Use the last few points to estimate the asymptotic slope
                    n_use  = min(self.n_der, y.size)
                    
                    # Require positive values for log-log extrapolation
                    assert np.all(y[-n_use:] > 0), "Emissivity has zero or negative values at high T, can't log extrapolate further. Turn off pad_high_T."

                    with np.errstate(invalid = 'ignore', divide = 'ignore'):
                        logy = np.log(y)

                    x_tail = logT[-n_use:]
                    y_tail = logy[-n_use:]

                    # Mean slope over adjacent tail intervals
                    slopes = np.diff(y_tail) / np.diff(x_tail)
                    slope = np.mean(slopes)

                    # Anchor at the last valid point
                    x0 = logT[-1]
                    y0 = logy[-1]

                    logy_pad = y0 + slope * (logT_pad - x0)
                    J_grid[n_T:, Zi, zi] = np.exp(logy_pad)

            T_kelvin = np.concatenate([T_kelvin, T_pad_kelvin])
            
            
        return T_kelvin, metal_grid, z_grid, J_grid
    


def _native_column(data, name, dtype=None):
    """Return a FITS table column as a NumPy array with native byte order.

    Astropy exposes FITS table columns as big-endian arrays. Those can be much
    slower in NumPy arithmetic than native-endian arrays, so copy/cast once at
    HDU load time. Object columns are left as object arrays because they usually
    represent variable-length FITS vectors and must be handled cell-by-cell.
    """
    arr = np.asarray(data[name])

    if arr.dtype == object:
        return np.asarray(arr)

    if dtype is None:
        # copy=True is intentional: it detaches from the FITS_rec/memmap and
        # converts byte order for arithmetic-heavy operations below.
        return np.array(arr, copy=True)

    return np.array(arr, dtype=dtype, copy=True)


def _vector_cell(col, i, n, dtype=float):
    """Return the first n entries of a FITS vector cell as a 1D native array.

    This is the important fitsio -> astropy compatibility shim. fitsio returned
    row['E_Cont'] as a simple 1D vector, so row['E_Cont'][:N_Cont] worked. Astropy
    can expose vector cells with extra singleton dimensions or object wrappers,
    so we unwrap and flatten before slicing.
    """
    n = int(np.asarray(n).ravel()[0])
    if n <= 0:
        return np.empty(0, dtype=dtype)

    cell = col[i]

    # Unwrap object scalar / object singleton wrappers if Astropy produced them.
    arr = np.asarray(cell)
    while arr.dtype == object and arr.size == 1:
        arr = np.asarray(arr.ravel()[0])

    if arr.dtype == object:
        # Last-resort fallback for object arrays of Python scalars.
        arr = np.asarray(arr.tolist())

    arr = np.ravel(arr)[:n]
    return np.asarray(arr, dtype=dtype)


def _paired_vector_cells(xcol, ycol, i, n, xname, yname):
    """Return paired FITS vector cells and fail loudly if Astropy parsed oddly."""
    x = _vector_cell(xcol, i, n, dtype=float)
    y = _vector_cell(ycol, i, n, dtype=float)

    if x.size != y.size:
        raise ValueError(
            f"Astropy FITS vector length mismatch for row {i}: "
            f"{xname} has {x.size} entries, {yname} has {y.size} entries, "
            f"but requested n={int(np.asarray(n).ravel()[0])}."
        )

    return x, y


def _load_line_hdu(hdul, hdu_index):
    """Load one APEC line HDU into native NumPy arrays."""
    data = hdul[hdu_index].data
    element = _native_column(data, 'Element', dtype=np.int64).ravel()
    lamb    = _native_column(data, 'Lambda',  dtype=float).ravel()
    eps     = _native_column(data, 'Epsilon', dtype=float).ravel()
    return element, lamb, eps


def _load_cont_hdu(hdul, hdu_index):
    """Load one APEC continuum HDU into column arrays.

    Scalar columns are converted to native NumPy arrays. Vector columns are kept
    as whole columns and sliced with _vector_cell to reproduce the fitsio row-cell
    behavior without constructing slow Astropy row objects inside the hot loop.
    """
    data = hdul[hdu_index].data

    return {
        'Z':         _native_column(data, 'Z', dtype=np.int64).ravel(),
        'N_Cont':    _native_column(data, 'N_Cont', dtype=np.int64).ravel(),
        'E_Cont':    _native_column(data, 'E_Cont'),
        'Continuum': _native_column(data, 'Continuum'),
        'N_Pseudo':  _native_column(data, 'N_Pseudo', dtype=np.int64).ravel(),
        'E_Pseudo':  _native_column(data, 'E_Pseudo'),
        'Pseudo':    _native_column(data, 'Pseudo'),
    }
