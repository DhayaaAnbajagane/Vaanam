import numpy as np
import fitsio
from tqdm import tqdm

import os, shutil, subprocess, tempfile

#CODATA 2022 values
K_to_keV = 1.380649E-23 / 1.602176634E-19 * 1e-3

def download_apec_files(outdir):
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

        # Step 3: locate apec_coco.fits (may be inside subdirectory)
        coco_path = None
        for root, _, files in os.walk(tmpdir):
            if "apec_coco.fits" in files:
                coco_path = os.path.join(root, "apec_coco.fits")
                break

        for root, _, files in os.walk(tmpdir):
            if "apec_line.fits" in files:
                line_path = os.path.join(root, "apec_line.fits")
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

    def __init__(self, apec_dir, pad_high_T = True, max_T = 1e10, n_der = 5, n_E_int = 100):

        self.apec_dir   = apec_dir
        self.pad_high_T = pad_high_T
        self.max_T      = max_T
        self.n_der      = n_der
        self.n_E_int    = n_E_int


    def construct(self, Bandpass, metal_grid, z_grid):

        line    = fitsio.FITS(self.apec_dir + '/apec_line.fits')
        cont    = fitsio.FITS(self.apec_dir + '/apec_coco.fits')
        kT_grid = np.array(line[1].read()['kT'])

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
                ldat = line[hdu_index].read()
                cdat = cont[hdu_index].read()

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
                        mask = (ldat['Element'] == Z) & (ldat['Lambda'] > 0)
                        if np.any(mask):
                            e_keV = 12.398 / ldat['Lambda'][mask]
                            eps   = ldat['Epsilon'][mask]
                            inr   = (e_keV >= E_lo) & (e_keV <= E_hi)
                            if np.any(inr):
                                ibins = np.searchsorted(ebins, e_keV[inr]) - 1
                                valid = (ibins >= 0) & (ibins < len(spec_Z))
                                np.add.at(spec_Z, ibins[valid], eps[inr][valid])

                        # Continuum --- this does get integrated over dE, so we
                        # include the factor
                        cmask = (cdat['Z'] == Z)
                        if np.any(cmask):
                            for row in cdat[cmask]:
                                nc = row['N_Cont']
                                ec = row['E_Cont'][:nc]
                                c  = row['Continuum'][:nc]
                                np_ = row['N_Pseudo']
                                ep  = row['E_Pseudo'][:np_]
                                p   = row['Pseudo'][:np_]
                                if len(ec) > 1: spec_Z += np.interp(emids, ec, c, left=0, right=0) * dE
                                if len(ep) > 1: spec_Z += np.interp(emids, ep, p, left=0, right=0) * dE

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


