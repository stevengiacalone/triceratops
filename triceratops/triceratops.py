import lightkurve
import traceback
import warnings
from astroquery.mast import Catalogs, Tesscut
from astropy.coordinates import SkyCoord
from astropy import constants
from astropy.wcs import WCS
from astropy.wcs.utils import pixel_to_skycoord
import astropy.units as u
import numpy as np
from astroquery.vizier import Vizier
from scipy.special import ndtr
import pandas as pd
from pandas import DataFrame, read_csv
from math import floor, ceil
import matplotlib.pyplot as plt
from matplotlib import cm, ticker
from mpl_toolkits.axes_grid1.anchored_artists import (
    AnchoredDirectionArrows
    )

from .likelihoods import (simulate_TP_transit,
                         simulate_EB_transit)
from ._numerics import _normalize_probabilities
from .funcs import (save_trilegal,
                   query_TRILEGAL,
                   query_gaia_background,
                   renorm_flux,
                   stellar_relations,
                   estimate_stellar_parameters,
                   get_aperture)
from .marginal_likelihoods import *

Msun = constants.M_sun.cgs.value
Rsun = constants.R_sun.cgs.value
Rearth = constants.R_earth.cgs.value
G = constants.G.cgs.value
au = constants.au.cgs.value
pi = np.pi
ln2pi = np.log(2*pi)


class target:
    def __init__(self, ID: int, sectors: np.ndarray,
                 search_radius: int = 10, mission: str = "TESS",
                 lightkurve_cache_dir = None, trilegal_fname = None,
                 ra: float=None, dec: float=None, verify_ssl: bool=True,
                 estimate_missing_params: bool=True,
                 background_population_source: str="gaia"):
        """Initializes TRICERATOPS.

        Queries TIC for sources near the target and obtains a cutout
        of the pixels enclosing the target.

        Args:
            ID (int): TIC ID of the target.
            sectors (numpy array): Sectors in which the target
                has been observed. If Kepler or K2 selected, sectors
                corresponds to quarter or campaign, respectively.
            search_radius (int): Number of pixels from the target
                star to search.
            mission (str): "TESS", "Kepler", or "K2".
            lightkurve_cache_dir (str): Path to lightkurve cache
                directory.
            trilegal_fname (str): Path to trilegal table.
            ra (float): right ascension of target.
            dec (float): declination of target.
            verify_ssl (bool): True to verify SSL certificates,
                False to ignore. ONLY SET TO FALSE IF ABSOLUTELY
                NECESSARY.
            estimate_missing_params (bool): If True (default), estimate
                any missing stellar mass, radius, and/or Teff in the
                .stars dataframe from the available photometry using
                main-sequence relations (see estimate_stellar_params).
            background_population_source (str): Where the field-star
                population for the blended-star scenarios (DTP, DEB,
                BTP, BEB, ...) comes from: "gaia" (default) queries real
                Gaia DR3 sources, "trilegal" runs a TRILEGAL simulation.
                Ignored if trilegal_fname is given.
        """
        self.ID = ID
        self.mission = mission
        if mission != "TESS" and mission != "Kepler" and mission != "K2":
            raise ValueError("Introduced invalid mission: " + mission)
        self.mission = mission
        self.sectors = sectors
        self.search_radius = search_radius
        self.N_pix = 2*search_radius+2
        # query TIC for nearby stars
        if mission == "TESS":
            pixel_size = 20.25*u.arcsec
        else:
            pixel_size = 4*u.arcsec
        if mission == 'TESS':
            ticid = ID
        else:
            if ra is None or dec is None:
                if mission == "Kepler":
                    columns = ["_RA", "_DE"]
                    result = (
                        Vizier(columns=columns)
                            .query_constraints(
                                KIC=str(ID),
                                catalog="J/ApJS/229/30/catalog"
                                )[0].as_array()
                    )
                    ra = result[0]["_RA"]
                    dec = result[0]["_DE"]
                elif mission == "K2":
                    result = (
                        Vizier(columns=["RAJ2000", "DEJ2000"])
                            .query_constraints(
                                ID=str(ID),
                                catalog="IV/34/epic"
                                )[0].as_array()
                    )
                    ra = result[0]["RAJ2000"]
                    dec = result[0]["DEJ2000"]
            ticid = Catalogs.query_region(
                SkyCoord(ra, dec, unit="deg"),
                radius=search_radius * pixel_size,
                catalog="TIC"
            )[0]["ID"]
        df = Catalogs.query_object(
            "TIC"+str(ticid),
            radius=search_radius*pixel_size,
            catalog="TIC"
            )
        new_df = df[
            "ID", "Tmag", "Vmag", "GAIAmag", "gaiabp", "gaiarp",
            "Jmag", "Hmag", "Kmag", "ebv",
            "ra", "dec", "mass", "rad", "Teff", "logg", "plx",
            # for spurious objects, etc.
            # see https://arxiv.org/abs/2108.04778 Section 3.1 for details
            "disposition", "duplicate_id"
            ]
        stars = new_df.to_pandas()

        # obtain the field-star population for the blended-star scenarios
        if background_population_source not in ("gaia", "trilegal"):
            raise ValueError(
                "background_population_source must be 'gaia' or "
                "'trilegal'."
                )
        self.background_population_source = background_population_source
        if trilegal_fname is not None:
            # user supplied a population file directly
            self.trilegal_fname = trilegal_fname
            self.trilegal_url = None
        elif background_population_source == "gaia":
            self.trilegal_url = None
            self.trilegal_fname = query_gaia_background(
                stars["ra"].values[0],
                stars["dec"].values[0],
                ID,
                verbose=0
                )
        else:
            self.trilegal_url = query_TRILEGAL(
                stars["ra"].values[0],
                stars["dec"].values[0],
                verbose=0,
                verify_ssl=verify_ssl
                )
            self.trilegal_fname = None

        TESS_images = []
        col0s, row0s = [], []
        pix_coords = []
        used_sectors = []
        Tmag = stars["Tmag"].values
        ra = stars["ra"].values
        dec = stars["dec"].values
        cutout_coord = SkyCoord(ra[0], dec[0], unit="deg")
        # for each sector, get FFI cutout and transform RA/Dec into
        # TESS pixel coordinates
        for j, sector in enumerate(sectors):
            try:
                if mission == "TESS":
                    print(f"Getting TessCut for sector {sector}")
                    tess_cuts = lightkurve.search_tesscut(target=cutout_coord, sector=sector) \
                        .download_all(cutout_size=(self.N_pix, self.N_pix))
                    cutout_hdu = tess_cuts[0].hdu
                    cutout_table = cutout_hdu[1].data
                    hdu = cutout_hdu[2].header
                    wcs = WCS(hdu)
                    n_cols_before = 0
                    n_rows_before = 0
                    image = np.nanmean(cutout_table["FLUX"], axis=0)
                    col0 = cutout_hdu[1].header["1CRV4P"]
                    row0 = cutout_hdu[1].header["2CRV4P"]
                elif mission == "Kepler":
                    print(f"Getting TPF for sector {sector}")
                    tpf = lightkurve.search_targetpixelfile(
                        "KIC " + str(ID),
                        mission="Kepler",
                        quarter=sector
                        ).download_all(download_dir=lightkurve_cache_dir)
                    cutout_table = tpf[0].hdu[1].data
                    hdu = tpf[0].hdu[2].header
                    wcs = WCS(hdu)
                    image = np.nanmean(cutout_table["FLUX"], axis=0)
                    n_rows_before = (self.N_pix - image.shape[0])//2
                    n_rows_after = ((self.N_pix - image.shape[0])
                        - (self.N_pix - image.shape[0])//2)
                    n_cols_before = (self.N_pix - image.shape[1])//2
                    n_cols_after = ((self.N_pix - image.shape[1])
                        - (self.N_pix - image.shape[1])//2)
                    npad = ((n_rows_before, n_rows_after),
                            (n_cols_before, n_cols_after))
                    image = np.pad(
                        image, npad, mode='constant', constant_values=(np.nan)
                        )
                    col0 = tpf[0].hdu[1].header["1CRV4P"] - n_cols_before
                    row0 = tpf[0].hdu[1].header["2CRV4P"] - n_rows_before
                elif mission == "K2":
                    print(f"Getting TPF for sector {sector}")
                    tpf = lightkurve.search_targetpixelfile(
                        "EPIC " + str(ID),
                        mission="K2",
                        campaign=sector
                        ).download_all(download_dir=lightkurve_cache_dir)
                    cutout_table = tpf[0].hdu[1].data
                    hdu = tpf[0].hdu[2].header
                    wcs = WCS(hdu)
                    image = np.nanmean(cutout_table["FLUX"], axis=0)
                    n_rows_before = (self.N_pix - image.shape[0])//2
                    n_rows_after = ((self.N_pix - image.shape[0])
                        - (self.N_pix - image.shape[0])//2)
                    n_cols_before = (self.N_pix - image.shape[1])//2
                    n_cols_after = ((self.N_pix - image.shape[1])
                        - (self.N_pix - image.shape[1])//2)
                    npad = ((n_rows_before, n_rows_after),
                            (n_cols_before, n_cols_after))
                    image = np.pad(
                        image, npad, mode='constant', constant_values=(np.nan)
                        )
                    col0 = tpf[0].hdu[1].header["1CRV4P"] - n_cols_before
                    row0 = tpf[0].hdu[1].header["2CRV4P"] - n_rows_before
            except Exception as e:
                print(f"Sector {sector} raised exception. Ignoring for validation.")
                print(traceback.format_exc())
                continue
            used_sectors.append(sector)
            TESS_images.append(image)
            col0s.append(col0)
            row0s.append(row0)

            pix_coord = np.zeros([len(ra), 2])
            for i in range(len(ra)):
                RApix = wcs.all_world2pix(ra[i], dec[i], 0)[0].item()
                Decpix = wcs.all_world2pix(ra[i], dec[i], 0)[1].item()
                pix_coord[i, 0] = col0+RApix + n_cols_before
                pix_coord[i, 1] = row0+Decpix + n_rows_before
            pix_coords.append(pix_coord)

        # for each star, get the separation and position angle
        # from the targets star
        sep = [0]
        pa = [0]
        c_target = SkyCoord(
            stars["ra"].values[0],
            stars["dec"].values[0],
            unit="deg"
            )
        for i in range(1,len(stars)):
            c_star = SkyCoord(
                stars["ra"].values[i],
                stars["dec"].values[i],
                unit="deg"
                )
            sep.append(
                np.round(
                    c_target.separation(c_star).to(u.arcsec).value,
                    3
                    )
                )
            pa.append(
                np.round(
                    c_target.position_angle(c_star).to(u.deg).value,
                    3
                    )
                )
        stars["sep (arcsec)"] = sep
        stars["PA (E of N)"] = pa

        self.stars = stars
        if estimate_missing_params:
            self.estimate_stellar_params()
        # sectors without images are ignored; keep .sectors aligned with the
        # per-sector lists below
        self.sectors = np.array(used_sectors)
        self.TESS_images = TESS_images
        self.col0s = col0s
        self.row0s = row0s
        self.pix_coords = pix_coords
        return

    def estimate_stellar_params(self, overwrite: bool = False,
                                verbose: int = 1):
        """Estimates missing stellar parameters from photometry.

        Fills in any missing mass, radius, and/or Teff for stars in the
        .stars dataframe using the star's broadband photometry (Gaia,
        2MASS, Johnson V) and main-sequence relations, via
        triceratops.funcs.estimate_stellar_parameters. Adds a
        "params_estimated" column listing which parameters were
        estimated for each star ("" if none).

        Stars identified as evolved (from logg, or a radius/luminosity
        well above the main sequence) are assigned a nominal 1 M_Sun
        when they lack a mass, and their "params_estimated" entry is
        marked "(evolved)". An evolved star's radius is only estimated
        when a parallax is available.

        Args:
            overwrite (bool): If True, re-estimate mass/rad/Teff for
                every star, ignoring any values already present. If
                False (default), only fill in missing values.
            verbose (int): 1 to print a summary, 0 to print nothing.
        """
        phot_cols = {
            "Vmag": "Vmag", "Gmag": "GAIAmag", "BPmag": "gaiabp",
            "RPmag": "gaiarp", "Jmag": "Jmag", "Hmag": "Hmag",
            "Kmag": "Kmag", "plx": "plx", "ebv": "ebv", "logg": "logg",
            }
        flags = []
        for idx in self.stars.index:
            row = self.stars.loc[idx]
            known = {
                "mass": np.nan if overwrite else row.get("mass", np.nan),
                "rad": np.nan if overwrite else row.get("rad", np.nan),
                "Teff": np.nan if overwrite else row.get("Teff", np.nan),
                }
            if all(np.isfinite(pd.to_numeric(v, errors="coerce"))
                   for v in known.values()):
                flags.append("")
                continue
            phot = {
                key: pd.to_numeric(row.get(col, np.nan), errors="coerce")
                for key, col in phot_cols.items()
                }
            phot["ebv"] = phot["ebv"] if np.isfinite(phot["ebv"]) else 0.0
            res = estimate_stellar_parameters(**phot, **known)
            for param in res["estimated"]:
                self.stars.loc[idx, param] = res[param]
            flag = ",".join(res["estimated"])
            if flag and res["evolved"]:
                flag += " (evolved)"
            flags.append(flag)
        self.stars["params_estimated"] = flags
        n_est = int(np.sum([f != "" for f in flags]))
        n_evo = int(np.sum(["evolved" in f for f in flags]))
        if verbose and n_est > 0:
            msg = (
                f"Estimated missing stellar parameters for {n_est} of "
                f"{len(self.stars)} stars from photometry. See the "
                f"'params_estimated' column of the .stars dataframe."
                )
            if n_evo > 0:
                msg += (
                    f" {n_evo} appear evolved and were assigned a "
                    f"nominal 1 M_Sun."
                    )
            print(msg)
        return

    def add_star(self, ID: int, Tmag: float, bound: bool):
        """For adding newly identified stars.

        Adds an additional star (e.g., an unresolved star identified
        with follow up) to the .stars dataframe.

        Args:
            ID (int): Arbitrary ID for the new star.
            Tmag (float): Estimated TESS magnitude of the new star.
            bound (bool): True if new star is physically bound to
                target star, False if new star is unbound.
        """
        # if bound, use same parallax as target star
        if bound:
            plx = self.stars['plx'].values[0]
            new_star = DataFrame(
                [[str(ID), Tmag, plx]], columns=["ID", "Tmag", "plx"]
                )
        else:
            new_star = DataFrame(
                [[str(ID), Tmag]], columns=["ID", "Tmag"]
                )
        # MUST reset_index of the concatenated data frame
        # to ensure the indices of each row is unique.
        # Otherwise update_star() might produce incorrect result
        # (updating multiple rows with the same index)
        self.stars = pd.concat([self.stars, new_star]).reset_index(drop=True)

        # for each set of pixel coordinates (corresponding to
        # each sector), append a row for the new star with the same
        # coordinates as the target star
        for i in range(len(self.pix_coords)):
            self.pix_coords[i] = np.append(
                self.pix_coords[i],
                self.pix_coords[i][0]
                ).reshape(
                len(self.pix_coords[i])+1, 2
                )
        return

    def remove_star(self, drop_stars: np.ndarray):
        """For removing stars ruled out from being NTPs or NEBs.

        Drops stars from .stars dataframe so that they are
        excluded from validation analysis.

        Args:
            drop_stars (numpy array): Array of (int) TIC IDs
                for stars to drop.
        """
        # convert drop_stars to an array of str for actual matching
        if np.isscalar(drop_stars):
            drop_stars = [drop_stars]
        drop_stars = [str(s) for s in drop_stars]
        keep = ~self.stars["ID"].isin(drop_stars).values
        self.stars = self.stars[keep]
        # keep the pixel coordinates aligned with the .stars dataframe
        self.pix_coords = [pix_coord[keep] for pix_coord in self.pix_coords]
        return

    def remove_nearby_stars(self):
        """For excluding all nearby stars from the analysis.

        Drops every star except the target from the .stars dataframe, so
        that no NEB or NTP scenarios are considered by calc_probs(). Use
        this when follow-up observations (e.g. seeing-limited ground-based
        photometry) have shown that the transit occurs on-target, ruling
        out nearby stars as the source of the signal.

        Run this after calc_depths(). calc_probs() still needs the
        'fluxratio' and 'tdepth' columns it produces, and if you pass
        dilution_corrected=False the target flux ratio must be known to
        correct the light curve.
        """
        if "tdepth" not in self.stars.columns:
            print(
                "WARNING: remove_nearby_stars() is being run before "
                + "calc_depths(). The target light curve will not be "
                + "corrected for dilution by nearby stars. Run "
                + "calc_depths() first to account for this."
                )
        n_removed = len(self.stars) - 1
        self.stars = self.stars.iloc[:1].reset_index(drop=True)
        self.pix_coords = [
            pix_coord[:1] for pix_coord in self.pix_coords
            ]
        if n_removed > 0:
            print(
                "Removed " + str(n_removed) + " nearby star(s). Only the "
                + "target will be considered by calc_probs() (NFPP = 0)."
                )
        else:
            print("No nearby stars to remove.")
        return

    def update_star(self, ID: int, param: str, value: float):
        """For updating the properties of a star.

        Updates parameters of a star in .stars dataframe.

        Args:
            ID (int): ID of star to edit.
            param (str): Name of parameter to edit
                         (i.e., the header of .stars dataframe)
            value (float): Value to update the parameter to.
        """
        idx = self.stars[self.stars.ID == str(ID)].index
        self.stars.loc[idx, [param]] = value
        return

    def get_spoc_apertures(self):
        """
        Returns the SPOC optimal photometric aperture for each of the
        target's sectors, ready to pass to calc_depths(all_ap_pixels=).

        The returned list always has one entry per sector, in the same
        order as self.sectors. Sectors for which no SPOC aperture could
        be retrieved (e.g. FFI-only sectors, or a failed archive query)
        get a None entry and are reported; supply an aperture for those
        sectors yourself, or drop them, before calling calc_depths().

        Returns:
            aps (list): List of aperture-pixel arrays (or None), one per
                        sector.
        """
        if self.mission != "TESS":
            print("SPOC apertures are only available for TESS targets.")
            return [None for _ in self.sectors]

        aps = []
        failed = []
        for sector in self.sectors:
            try:
                aps.append(get_aperture(self.ID, sector))
            except Exception as e:
                aps.append(None)
                failed.append(sector)
                print(
                    "Could not get SPOC aperture for sector "
                    + str(sector) + ": " + str(e)
                    )
        if failed:
            warnings.warn(
                "No SPOC aperture for sector(s) "
                + ", ".join(str(s) for s in failed)
                + ". The returned list has None for these; provide an "
                + "aperture for them or drop those sectors before "
                + "calling calc_depths().",
                RuntimeWarning,
                stacklevel=2,
                )
        return aps

    def plot_field(self, sector: int = None, ap_pixels = None,
                   ap_color: str = "red", save: bool = False,
                   fname: str = None):
        """For visualizing the field of stars.

        Plots the field of stars and pixels around the target to
        show their positions relative to the TESS pixels.

        Args:
            sector (int): Sector to plot.
            ap_pixels (numpy array): Aperture used to
                extract light curve.
            ap_color (str): Color of aperture outline.
            save (bool): Whether or not to save plot as pdf.
            fname (str): File name of pdf.
        """
        if len(self.sectors) > 1:
            idx = np.argwhere(self.sectors == sector)[0, 0]
        else:
            idx = 0

        corners = np.arange(-0.5, self.N_pix+0.5, 1)
        centers = np.arange(0, self.N_pix, 1)
        fig, ax = plt.subplots(1, 2, figsize=(13, 5.5))
        plt.subplots_adjust(right=0.9)
        # aperture
        if ap_pixels is not None:
            for i in range(len(ap_pixels)):
                ax[0].plot(
                    [ap_pixels[i][0]-0.5, ap_pixels[i][0]+0.5],
                    [ap_pixels[i][1]-0.5, ap_pixels[i][1]-0.5],
                    color=ap_color, zorder=1
                    )
                ax[0].plot(
                    [ap_pixels[i][0]-0.5, ap_pixels[i][0]+0.5],
                    [ap_pixels[i][1]+0.5, ap_pixels[i][1]+0.5],
                    color=ap_color, zorder=1
                    )
                ax[0].plot(
                    [ap_pixels[i][0]-0.5, ap_pixels[i][0]-0.5],
                    [ap_pixels[i][1]-0.5, ap_pixels[i][1]+0.5],
                    color=ap_color, zorder=1
                    )
                ax[0].plot(
                    [ap_pixels[i][0]+0.5, ap_pixels[i][0]+0.5],
                    [ap_pixels[i][1]-0.5, ap_pixels[i][1]+0.5],
                    color=ap_color, zorder=1
                    )
        # pixel grid
        for i in corners:
            ax[0].plot(
                np.full_like(corners, self.col0s[idx]+i),
                self.row0s[idx]+corners, "k-", lw=0.5,
                zorder=0
                )
            ax[0].plot(
                self.col0s[idx]+corners,
                np.full_like(corners, self.row0s[idx]+i), "k-", lw=0.5,
                zorder=0
                )
        # search radius
        ax[0].plot(
            (
                self.pix_coords[idx][0, 0]
                + self.search_radius
                * np.cos(np.linspace(0, 2*pi, 100))
            ),
            (
                self.pix_coords[idx][0, 1]
                + self.search_radius
                * np.sin(np.linspace(0, 2*pi, 100))
            ),
            "k--", alpha=0.5, zorder=0)
        # N and E arrows
        if len(self.pix_coords[idx]) > 1:
            v1 = np.array([0, 1])
            v2 = self.pix_coords[idx][1] - self.pix_coords[idx][0]
            sign = np.sign(v2[0])
            angle1 = sign * (
                np.arccos(np.dot(v1, v2)
                / np.sqrt((np.dot(v1, v1)) * np.dot(v2, v2))) * 180/np.pi
                )
            angle2 = self.stars["PA (E of N)"].values[1]
            rot = angle1-angle2
            rotated_arrow = AnchoredDirectionArrows(
                                ax[0].transAxes,
                                "E", "N",
                                loc="upper left",
                                color="k",
                                angle=-rot,
                                length=0.1,
                                fontsize=0.05,
                                back_length=0,
                                head_length=5,
                                head_width=5,
                                tail_width=1
                                )
            ax[0].add_artist(rotated_arrow)
        # stars
        sc = ax[0].scatter(
            self.pix_coords[idx][1:, 0],
            self.pix_coords[idx][1:, 1],
            c=self.stars["Tmag"].values[1:], s=75,
            edgecolors="k",
            cmap=cm.viridis_r,
            vmin=floor(min(self.stars["Tmag"])),
            vmax=ceil(max(self.stars["Tmag"])),
            zorder=2,
            rasterized=True
            )
        ax[0].scatter(
            [self.pix_coords[idx][0, 0]],
            [self.pix_coords[idx][0, 1]],
            c=[self.stars["Tmag"].values[0]], s=250,
            marker="*",
            edgecolors="k",
            cmap=cm.viridis_r,
            vmin=floor(min(self.stars["Tmag"])),
            vmax=ceil(max(self.stars["Tmag"])),
            zorder=2
            )
        cb1 = fig.colorbar(sc, ax=ax[0], pad=0.02)
        cb1.ax.set_ylabel(
            "TESS mag", rotation=270, fontsize=12, labelpad=18
            )
        ax[0].set_ylim([
            min(self.row0s[idx]+corners),
            max(self.row0s[idx]+corners)
            ])
        ax[0].set_xlim([
            min(self.col0s[idx]+corners),
            max(self.col0s[idx]+corners)
            ])
        ax[0].set_yticks(self.row0s[idx]+centers)
        ax[0].set_xticks(self.col0s[idx]+centers)
        ax[0].tick_params(width=0)
        ax[0].tick_params(axis='x', labelrotation=90)
        ax[0].set_ylabel("pixel row number", fontsize=12)
        ax[0].set_xlabel("pixel column number", fontsize=12)
        # TESS FFI
        im = ax[1].imshow(
            self.TESS_images[idx],
            extent=[
                min(self.col0s[idx]+corners),
                max(self.col0s[idx]+corners),
                max(self.row0s[idx]+corners),
                min(self.row0s[idx]+corners)
            ])
        cb2 = fig.colorbar(im, ax=ax[1], pad=0.02)
        cb2.ax.set_ylabel(
            "flux [e$^-$ s$^{-1}$]",
            rotation=270, fontsize=12, labelpad=18)
        ax[1].set_ylim([
            min(self.row0s[idx]+corners),
            max(self.row0s[idx]+corners)
            ])
        ax[1].set_xlim([
            min(self.col0s[idx]+corners),
            max(self.col0s[idx]+corners)
            ])
        ax[1].set_yticks(self.row0s[idx]+centers)
        ax[1].set_xticks(self.col0s[idx]+centers)
        ax[1].tick_params(width=0)
        ax[1].tick_params(axis='x', labelrotation=90)
        ax[1].set_ylabel("pixel row number", fontsize=12)
        ax[1].set_xlabel("pixel column number", fontsize=12)
        # aperture
        if ap_pixels is not None:
            for i in range(len(ap_pixels)):
                ax[1].plot(
                    [ap_pixels[i][0]-0.5, ap_pixels[i][0]+0.5],
                    [ap_pixels[i][1]-0.5, ap_pixels[i][1]-0.5],
                    color=ap_color, zorder=2
                    )
                ax[1].plot(
                    [ap_pixels[i][0]-0.5, ap_pixels[i][0]+0.5],
                    [ap_pixels[i][1]+0.5, ap_pixels[i][1]+0.5],
                    color=ap_color, zorder=2
                    )
                ax[1].plot(
                    [ap_pixels[i][0]-0.5, ap_pixels[i][0]-0.5],
                    [ap_pixels[i][1]-0.5, ap_pixels[i][1]+0.5],
                    color=ap_color, zorder=2
                    )
                ax[1].plot(
                    [ap_pixels[i][0]+0.5, ap_pixels[i][0]+0.5],
                    [ap_pixels[i][1]-0.5, ap_pixels[i][1]+0.5],
                    color=ap_color, zorder=2
                    )
        if save is False:
            plt.tight_layout()
            plt.show()
        elif (save is True) & (fname is None):
            plt.tight_layout()
            target_star = self.stars.ID.values[0]
            plt.savefig("TIC"+str(target_star)+"_sector"+str(sector)+".pdf")
        else:
            plt.tight_layout()
            plt.savefig(fname+".pdf")
        return

    def calc_depths(self, tdepth: float, all_ap_pixels = None,
                    dilution_corrected: bool = True):
        """Calculates required transit depth of each star.

        Calculates the transit depth each source near the target would
        have if it were the source of the transit.
        This is done by modeling the PSF of each source as a circular
        Gaussian with a standard deviation of 0.75 pixels.

        Args:
            tdepth (float): Transit depth as it appears in the light
                curve (fractional, not ppm).
            all_ap_pixels (list of numpy arrays): Apertures used to
                extract light curve.
            dilution_corrected (bool): Whether the light curve the depth
                was measured from has already been corrected for dilution
                by nearby stars (e.g. SPOC PDCSAP flux). If True
                (default), tdepth is the on-target depth. If False, it is
                the depth in the raw aperture (SAP) light curve. Use the
                same value here as in calc_probs().
        """
        if all_ap_pixels is not None and any(
                ap is None for ap in all_ap_pixels
                ):
            raise ValueError(
                "all_ap_pixels contains None for one or more sectors "
                "(e.g. from get_spoc_apertures() when an aperture could "
                "not be retrieved). Provide an aperture for every sector, "
                "or restrict the target to the sectors that have one."
                )
        if all_ap_pixels is None:
            print("No apertures provided, assuming 5x5 centered on target.")
            all_ap_pixels = []
            for i in range(len(self.pix_coords)):
                target_pixel = np.round(self.pix_coords[i][0])
                this_ap = np.array([
                    np.repeat(
                        np.arange(
                            target_pixel[0] - 2, target_pixel[0] + 3, 1
                            ), 5
                        ),
                    np.tile(
                        np.arange(
                            target_pixel[1] - 2, target_pixel[1] + 3, 1
                            ), 5
                        )
                    ]).T
                all_ap_pixels.append(this_ap)
        if len(all_ap_pixels) != len(self.pix_coords):
            raise ValueError(
                "all_ap_pixels has {0} apertures, but images are available "
                "for {1} sector(s): {2}.".format(
                    len(all_ap_pixels), len(self.pix_coords),
                    list(self.sectors)
                    )
                )
        # for each aperture, calculate contribution due to each star
        rel_flux_per_aperture = np.zeros([
            len(all_ap_pixels),
            len(self.stars)
            ])
        flux_ratio_per_aperture = np.zeros([
            len(all_ap_pixels),
            len(self.stars)
            ])
        for k in range(len(all_ap_pixels)):
            pixels = np.array(all_ap_pixels[k])
            sigma = 0.75
            for i in range(len(self.stars)):
                # location of star in pixel space for aperture k
                mu_x = self.pix_coords[k][i, 0]
                mu_y = self.pix_coords[k][i, 1]
                # star's flux normalized to brightest star
                A = 10**((
                    np.min(self.stars.Tmag.values)
                    - self.stars.Tmag.values[i]
                    )/2.5)
                # analytic PSF integral over aperture pixels using the
                # closed-form solution for a 2D Gaussian over a pixel box.
                # The integral is separable: Phi((x1-mu)/s) - Phi((x0-mu)/s)
                # where Phi = ndtr (standard normal CDF), s = sigma.
                this_flux = A * np.sum(
                    (ndtr((pixels[:, 0] + 0.5 - mu_x) / sigma)
                     - ndtr((pixels[:, 0] - 0.5 - mu_x) / sigma))
                    * (ndtr((pixels[:, 1] + 0.5 - mu_y) / sigma)
                     - ndtr((pixels[:, 1] - 0.5 - mu_y) / sigma))
                )
                rel_flux_per_aperture[k, i] = this_flux
            # calculate flux ratios for this aperture
            flux_ratio_per_aperture[k, :] = (
                rel_flux_per_aperture[k, :]
                / np.sum(rel_flux_per_aperture[k])
                )

        # take average of flux ratios across all apertures and append
        # to stars dataframe
        flux_ratios = np.mean(flux_ratio_per_aperture, axis=0)
        self.stars["fluxratio"] = flux_ratios
        # depth of the dip in the raw aperture light curve. If tdepth is
        # already dilution-corrected it is the on-target depth, so the
        # aperture dip is smaller by the target flux ratio.
        if dilution_corrected:
            aperture_depth = tdepth * flux_ratios[0]
        else:
            aperture_depth = tdepth
        # transit depth each star would need to host to produce that dip
        tdepths = np.zeros(len(self.stars))
        for i in range(len(flux_ratios)):
            if flux_ratios[i] != 0:
                tdepths[i] = aperture_depth / flux_ratios[i]
        tdepths[tdepths > 1] = 0
        self.stars["tdepth"] = tdepths

        # check target and possible NFPs for missing properties
        filtered_stars = self.stars[self.stars["tdepth"] > 0]
        for i, ID in enumerate(filtered_stars["ID"].values):
            M_s = filtered_stars["mass"].values[i]
            R_s = filtered_stars["rad"].values[i]
            Teff = filtered_stars["Teff"].values[i]
            Tmag = filtered_stars["Tmag"].values[i]
            plx = filtered_stars["plx"].values[i]
            if i == 0:
                if (np.isnan(M_s) or np.isnan(R_s)
                    or np.isnan(Teff) or np.isnan(plx)):
                    print(
                        "WARNING: " + str(ID)
                        + " is missing stellar properties required "
                        + "for validation."
                        + "Please ensure a stellar "
                        + "mass (in M_Sun), radius (in R_Sun), "
                        + "Teff (in K), and plx (in mas) "
                        + "are provided in the .stars dataframe."
                        )
            else:
                if (np.isnan(M_s) or np.isnan(R_s)
                    or np.isnan(Teff)):
                    print(
                        "WARNING: " + str(ID)
                        + " is missing stellar properties. "
                        + "If a mass (in M_Sun), "
                        + "radius (in R_Sun), and/or Teff (in K) "
                        + "are not added to the .stars dataframe, "
                        + "Solar values will be assumed."
                        )
        return

    def calc_probs(self, time: np.ndarray, flux_0: np.ndarray,
                   flux_err_0: float, P_orb,
                   contrast_curve_file=None, filt="TESS",
                   N: int = 1000000, parallel: bool = False,
                   drop_scenario: list = [],
                   verbose: int = 1, flatpriors: bool = False,
                   exptime: float = 0.00139, nsamples: int = 20,
                   molusc_file: str = None,
                   dilution_corrected: bool = True):
        """Run to calculate FPP and NFPP.

        Calculates the relative probability of each scenario.

        Args:
            time (numpy array): Time of each data point
                [days from transit midpoint].
            flux_0 (numpy array): Normalized flux of each data point.
                By default this is assumed to already be corrected for
                dilution by nearby stars, i.e. normalized so the
                out-of-transit target flux is 1 (e.g. SPOC PDCSAP flux).
                See dilution_corrected.
            flux_err_0 (float): Uncertainty of flux.
            P_orb (float or numpy array): Orbital period [days] OR
                min and max periods to consider (i.e., [P_min, P_max]).
            contrast_curve_file (str or list of str): Path to contrast
                curve text file, or a list of paths to use more than one
                contrast curve in the analysis. Each file should contain
                a column with separations (in arcsec) followed by a
                column with Delta_mags. When multiple curves are given, a
                simulated companion is ruled out if any single curve
                rules it out (the tightest constraint is adopted).
            filt (str or list of str): Photometric filter of the contrast
                curve(s). Options are TESS, Vis, J, H, and K. If a list of
                contrast curves is given, this may be a single filter
                (applied to all curves) or a list of filters matching
                contrast_curve_file.
            N (int): Number of draws for MC.
            parallel (bool): Whether or not to simulate light curves
                in parallel.
            drop_scenario (list of strings): Scenarios to ignore
                (e.g., ["TEB", "PEB"]).
            verbose (int): 1 to print progress, 0 to print nothing.
            exptime (float): Exposure time of observations [days].
            nsamples (int): Sampling rate for supersampling.
            molusc_file (str): Path to MOLUSC output with stellar
                binary properties.
            dilution_corrected (bool): Whether flux_0 has already been
                corrected for dilution by nearby stars (e.g. SPOC PDCSAP
                flux). If True (default), the target light curve is used
                as-is and each nearby star's light curve is derived from
                it. If False, flux_0 is treated as the raw aperture (SAP)
                light curve and is dilution-corrected internally. Use the
                same value here as in calc_depths().
        """
        # remove nans from light curve
        mask = ~np.isnan(time) & ~np.isnan(flux_0)
        time = time[mask]
        flux_0 = flux_0[mask]
        self.dilution_corrected = dilution_corrected
        # target flux ratio, used to relate the target and nearby-star
        # light curves (always the first row of .stars)
        fluxratio_target = self.stars["fluxratio"].values[0]
        if not dilution_corrected:
            # convert the raw aperture light curve to the on-target
            # (dilution-corrected) convention used below
            flux_0, flux_err_0 = renorm_flux(
                flux_0, flux_err_0, fluxratio_target
                )
        # construct a new dataframe that gives the values of lnL, best
        # fit parameters, lnprior, and relative probability of
        # each scenario considered
        # (the target itself, in the first row, is always kept)
        keep = self.stars["tdepth"].values > 0
        keep[0] = True
        filtered_stars = self.stars[keep]
        N_scenarios = 3*len(filtered_stars) + 12
        targets = np.zeros(N_scenarios, dtype=np.dtype("i8"))
        star_num = np.zeros(N_scenarios, dtype=np.dtype("i8"))
        scenarios = np.zeros(N_scenarios, dtype=np.dtype('U6'))
        best_M_host = np.zeros(N_scenarios)
        best_R_host = np.zeros(N_scenarios)
        best_u1 = np.zeros(N_scenarios)
        best_u2 = np.zeros(N_scenarios)
        best_P_orb = np.zeros(N_scenarios)
        best_i = np.zeros(N_scenarios)
        best_b = np.zeros(N_scenarios)
        best_R_p = np.zeros(N_scenarios)
        best_ecc = np.zeros(N_scenarios)
        best_argp = np.zeros(N_scenarios)
        best_M_EB = np.zeros(N_scenarios)
        best_R_EB = np.zeros(N_scenarios)
        best_fluxratio_EB = np.zeros(N_scenarios)
        best_fluxratio_comp = np.zeros(N_scenarios)
        lnZ = np.zeros(N_scenarios)

        # get the field-star population file used by the blended-star
        # scenarios (downloading the TRILEGAL result now if that source
        # was chosen and deferred; the Gaia file is written in __init__)
        if self.trilegal_fname is None and self.trilegal_url is not None:
            # cache it for future calc_probs() calls to avoid repeated
            # downloads and HTTP 400 errors from TRILEGAL expiring the
            # result on long-lived target instances
            self.trilegal_fname = save_trilegal(self.trilegal_url, self.ID)
        trilegal_fname = self.trilegal_fname
        # if there is no field-star population (the query failed), the
        # scenarios that need one are skipped (handled like drop_scenario)
        trilegal_missing = not isinstance(trilegal_fname, str)
        if trilegal_missing and verbose == 1:
            print(
                "No field-star population available; skipping the "
                "DTP, DEB, DEBx2P, BTP, BEB, and BEBx2P scenarios."
                )

        for i, ID in enumerate(filtered_stars["ID"].values):
            # derive this star's light curve from the on-target light
            # curve: re-dilute by the target flux ratio, then undilute by
            # this star's. For the target (fluxratio == fluxratio_target)
            # this leaves flux_0 unchanged.
            fluxratio_i = filtered_stars["fluxratio"].values[i]
            flux = 1.0 + (fluxratio_target/fluxratio_i)*(flux_0 - 1.0)
            flux_err = flux_err_0 * fluxratio_target/fluxratio_i

            M_s = filtered_stars["mass"].values[i]
            R_s = filtered_stars["rad"].values[i]
            Teff = filtered_stars["Teff"].values[i]
            Tmag = filtered_stars["Tmag"].values[i]
            Jmag = filtered_stars["Jmag"].values[i]
            Hmag = filtered_stars["Hmag"].values[i]
            Kmag = filtered_stars["Kmag"].values[i]
            plx = filtered_stars["plx"].values[i]
            Z = 0.0
            ra = filtered_stars["ra"].values[i]
            dec = filtered_stars["dec"].values[i]

            # target star
            if i == 0:

                # check to see if there are any missing stellar
                # parameters and, if there are, ask for input
                if (np.isnan(M_s) or np.isnan(R_s)
                    or np.isnan(Teff) or np.isnan(plx)):
                    print(
                        "Insufficient information to validate "
                        + str(ID)
                        + ". Please ensure a stellar "
                        + "mass (in M_Sun), radius (in R_Sun), "
                        + "Teff (in K), and plx (in mas) "
                        + "are provided in the .stars dataframe."
                        )
                    # no scenario was evaluated: flag the result as
                    # degenerate below
                    lnZ[:] = np.nan
                    break

                else:
                    if "TP" in drop_scenario:
                        j = 0
                        targets[j] = ID
                        star_num[j] = 1
                        scenarios[j] = "TP"
                        lnZ[j] = -np.inf
                    else:
                        if verbose == 1:
                            print(
                                "Calculating TP scenario "
                                + "probabilitiey for " + str(ID) + "."
                                )

                        res = lnZ_TTP(
                            time, flux, flux_err, P_orb,
                            M_s, R_s, Teff, Z,
                            N, parallel, self.mission,
                            flatpriors,
                            exptime, nsamples
                            )
                        # self.res_TTP = res
                        j = 0
                        targets[j] = ID
                        star_num[j] = 1
                        scenarios[j] = "TP"
                        best_M_host[j] = res["M_s"][0]
                        best_R_host[j] = res["R_s"][0]
                        best_u1[j] = res["u1"][0]
                        best_u2[j] = res["u2"][0]
                        best_P_orb[j] = res["P_orb"][0]
                        best_i[j] = res["inc"][0]
                        best_b[j] = res["b"][0]
                        best_R_p[j] = res["R_p"][0]
                        best_ecc[j] = res["ecc"][0]
                        best_argp[j] = res["argp"][0]
                        best_M_EB[j] = res["M_EB"][0]
                        best_R_EB[j] = res["R_EB"][0]
                        best_fluxratio_EB[j] = res["fluxratio_EB"][0]
                        best_fluxratio_comp[j] = res["fluxratio_comp"][0]
                        lnZ[j] = res["lnZ"]

                    if "EB" in drop_scenario:
                        j = 1
                        targets[j] = ID
                        star_num[j] = 1
                        scenarios[j] = "EB"
                        lnZ[j] = -np.inf
                        j = 2
                        targets[j] = ID
                        star_num[j] = 1
                        scenarios[j] = "EBx2P"
                        lnZ[j] = -np.inf
                    else:
                        if verbose == 1:
                            print(
                                "Calculating EB and EBx2P scenario "
                                + "probabilities for " + str(ID) + "."
                                )

                        res, res_twin = lnZ_TEB(
                            time, flux, flux_err, P_orb,
                            M_s, R_s, Teff, Z,
                            N, parallel, self.mission,
                            flatpriors,
                            exptime, nsamples
                            )
                        # self.res_TEB = res
                        j = 1
                        targets[j] = ID
                        star_num[j] = 1
                        scenarios[j] = "EB"
                        best_M_host[j] = res["M_s"][0]
                        best_R_host[j] = res["R_s"][0]
                        best_u1[j] = res["u1"][0]
                        best_u2[j] = res["u2"][0]
                        best_P_orb[j] = res["P_orb"][0]
                        best_i[j] = res["inc"][0]
                        best_b[j] = res["b"][0]
                        best_R_p[j] = res["R_p"][0]
                        best_ecc[j] = res["ecc"][0]
                        best_argp[j] = res["argp"][0]
                        best_M_EB[j] = res["M_EB"][0]
                        best_R_EB[j] = res["R_EB"][0]
                        best_fluxratio_EB[j] = res["fluxratio_EB"][0]
                        best_fluxratio_comp[j] = res["fluxratio_comp"][0]
                        lnZ[j] = res["lnZ"]
                        # self.res_TEBx2P = res_twin
                        j = 2
                        targets[j] = ID
                        star_num[j] = 1
                        scenarios[j] = "EBx2P"
                        best_M_host[j] = res_twin["M_s"][0]
                        best_R_host[j] = res_twin["R_s"][0]
                        best_u1[j] = res_twin["u1"][0]
                        best_u2[j] = res_twin["u2"][0]
                        best_P_orb[j] = res_twin["P_orb"][0]
                        best_i[j] = res_twin["inc"][0]
                        best_b[j] = res_twin["b"][0]
                        best_R_p[j] = res_twin["R_p"][0]
                        best_ecc[j] = res_twin["ecc"][0]
                        best_argp[j] = res_twin["argp"][0]
                        best_M_EB[j] = res_twin["M_EB"][0]
                        best_R_EB[j] = res_twin["R_EB"][0]
                        best_fluxratio_EB[j] = res_twin["fluxratio_EB"][0]
                        best_fluxratio_comp[j] = res_twin["fluxratio_comp"][0]
                        lnZ[j] = res_twin["lnZ"]

                    if "PTP" in drop_scenario:
                        j = 3
                        targets[j] = ID
                        star_num[j] = 1
                        scenarios[j] = "PTP"
                        lnZ[j] = -np.inf
                    else:
                        if verbose == 1:
                            print(
                                "Calculating PTP scenario "
                                + "probability for " + str(ID) + "."
                                )

                        res = lnZ_PTP(
                            time, flux, flux_err, P_orb,
                            M_s, R_s, Teff, Z,
                            plx, contrast_curve_file,
                            filt,
                            N, parallel, self.mission,
                            flatpriors,
                            exptime, nsamples,
                            molusc_file
                            )
                        # self.res_PTP = res
                        j = 3
                        targets[j] = ID
                        star_num[j] = 1
                        scenarios[j] = "PTP"
                        best_M_host[j] = res["M_s"][0]
                        best_R_host[j] = res["R_s"][0]
                        best_u1[j] = res["u1"][0]
                        best_u2[j] = res["u2"][0]
                        best_P_orb[j] = res["P_orb"][0]
                        best_i[j] = res["inc"][0]
                        best_b[j] = res["b"][0]
                        best_R_p[j] = res["R_p"][0]
                        best_ecc[j] = res["ecc"][0]
                        best_argp[j] = res["argp"][0]
                        best_M_EB[j] = res["M_EB"][0]
                        best_R_EB[j] = res["R_EB"][0]
                        best_fluxratio_EB[j] = res["fluxratio_EB"][0]
                        best_fluxratio_comp[j] = res["fluxratio_comp"][0]
                        lnZ[j] = res["lnZ"]

                    if "PEB" in drop_scenario:
                        j = 4
                        targets[j] = ID
                        star_num[j] = 1
                        scenarios[j] = "PEB"
                        lnZ[j] = -np.inf
                        j = 5
                        targets[j] = ID
                        star_num[j] = 1
                        scenarios[j] = "PEBx2P"
                        lnZ[j] = -np.inf
                    else:
                        if verbose == 1:
                            print(
                                "Calculating PEB and PEBx2P scenario "
                                + "probabilities for " + str(ID) + "."
                                )

                        res, res_twin = lnZ_PEB(
                            time, flux, flux_err, P_orb,
                            M_s, R_s, Teff, Z,
                            plx, contrast_curve_file,
                            filt,
                            N, parallel, self.mission,
                            flatpriors,
                            exptime, nsamples,
                            molusc_file
                            )
                        # self.res_PEB = res
                        j = 4
                        targets[j] = ID
                        star_num[j] = 1
                        scenarios[j] = "PEB"
                        best_M_host[j] = res["M_s"][0]
                        best_R_host[j] = res["R_s"][0]
                        best_u1[j] = res["u1"][0]
                        best_u2[j] = res["u2"][0]
                        best_P_orb[j] = res["P_orb"][0]
                        best_i[j] = res["inc"][0]
                        best_b[j] = res["b"][0]
                        best_R_p[j] = res["R_p"][0]
                        best_ecc[j] = res["ecc"][0]
                        best_argp[j] = res["argp"][0]
                        best_M_EB[j] = res["M_EB"][0]
                        best_R_EB[j] = res["R_EB"][0]
                        best_fluxratio_EB[j] = res["fluxratio_EB"][0]
                        best_fluxratio_comp[j] = res["fluxratio_comp"][0]
                        lnZ[j] = res["lnZ"]
                        # self.res_PEBx2P = res_twin
                        j = 5
                        targets[j] = ID
                        star_num[j] = 1
                        scenarios[j] = "PEBx2P"
                        best_M_host[j] = res_twin["M_s"][0]
                        best_R_host[j] = res_twin["R_s"][0]
                        best_u1[j] = res_twin["u1"][0]
                        best_u2[j] = res_twin["u2"][0]
                        best_P_orb[j] = res_twin["P_orb"][0]
                        best_i[j] = res_twin["inc"][0]
                        best_b[j] = res_twin["b"][0]
                        best_R_p[j] = res_twin["R_p"][0]
                        best_ecc[j] = res_twin["ecc"][0]
                        best_argp[j] = res_twin["argp"][0]
                        best_M_EB[j] = res_twin["M_EB"][0]
                        best_R_EB[j] = res_twin["R_EB"][0]
                        best_fluxratio_EB[j] = res_twin["fluxratio_EB"][0]
                        best_fluxratio_comp[j] = res_twin["fluxratio_comp"][0]
                        lnZ[j] = res_twin["lnZ"]

                    if "STP" in drop_scenario:
                        j = 6
                        targets[j] = ID
                        star_num[j] = 2
                        scenarios[j] = "STP"
                        lnZ[j] = -np.inf
                    else:
                        if verbose == 1:
                            print(
                                "Calculating STP scenario "
                                + "probability for " + str(ID) + "."
                                )

                        res = lnZ_STP(
                            time, flux, flux_err, P_orb,
                            M_s, R_s, Teff, Z,
                            plx, contrast_curve_file,
                            filt,
                            N, parallel, self.mission,
                            flatpriors,
                            exptime, nsamples,
                            molusc_file
                            )
                        # self.res_STP = res
                        j = 6
                        targets[j] = ID
                        star_num[j] = 2
                        scenarios[j] = "STP"
                        best_M_host[j] = res["M_s"][0]
                        best_R_host[j] = res["R_s"][0]
                        best_u1[j] = res["u1"][0]
                        best_u2[j] = res["u2"][0]
                        best_P_orb[j] = res["P_orb"][0]
                        best_i[j] = res["inc"][0]
                        best_b[j] = res["b"][0]
                        best_R_p[j] = res["R_p"][0]
                        best_ecc[j] = res["ecc"][0]
                        best_argp[j] = res["argp"][0]
                        best_M_EB[j] = res["M_EB"][0]
                        best_R_EB[j] = res["R_EB"][0]
                        best_fluxratio_EB[j] = res["fluxratio_EB"][0]
                        best_fluxratio_comp[j] = res["fluxratio_comp"][0]
                        lnZ[j] = res["lnZ"]

                    if "SEB" in drop_scenario:
                        j = 7
                        targets[j] = ID
                        star_num[j] = 2
                        scenarios[j] = "SEB"
                        lnZ[j] = -np.inf
                        j = 8
                        targets[j] = ID
                        star_num[j] = 2
                        scenarios[j] = "SEBx2P"
                        lnZ[j] = -np.inf
                    else:
                        if verbose == 1:
                            print(
                                "Calculating SEB and SEBx2P scenario "
                                + "probabilities for " + str(ID) + "."
                                )

                        res, res_twin = lnZ_SEB(
                            time, flux, flux_err, P_orb,
                            M_s, R_s, Teff, Z,
                            plx, contrast_curve_file,
                            filt,
                            N, parallel, self.mission,
                            flatpriors,
                            exptime, nsamples,
                            molusc_file
                            )
                        # self.res_SEB = res
                        j = 7
                        targets[j] = ID
                        star_num[j] = 2
                        scenarios[j] = "SEB"
                        best_M_host[j] = res["M_s"][0]
                        best_R_host[j] = res["R_s"][0]
                        best_u1[j] = res["u1"][0]
                        best_u2[j] = res["u2"][0]
                        best_P_orb[j] = res["P_orb"][0]
                        best_i[j] = res["inc"][0]
                        best_b[j] = res["b"][0]
                        best_R_p[j] = res["R_p"][0]
                        best_ecc[j] = res["ecc"][0]
                        best_argp[j] = res["argp"][0]
                        best_M_EB[j] = res["M_EB"][0]
                        best_R_EB[j] = res["R_EB"][0]
                        best_fluxratio_EB[j] = res["fluxratio_EB"][0]
                        best_fluxratio_comp[j] = res["fluxratio_comp"][0]
                        lnZ[j] = res["lnZ"]
                        # self.res_SEBx2P = res_twin
                        j = 8
                        targets[j] = ID
                        star_num[j] = 2
                        scenarios[j] = "SEBx2P"
                        best_M_host[j] = res_twin["M_s"][0]
                        best_R_host[j] = res_twin["R_s"][0]
                        best_u1[j] = res_twin["u1"][0]
                        best_u2[j] = res_twin["u2"][0]
                        best_P_orb[j] = res_twin["P_orb"][0]
                        best_i[j] = res_twin["inc"][0]
                        best_b[j] = res_twin["b"][0]
                        best_R_p[j] = res_twin["R_p"][0]
                        best_ecc[j] = res_twin["ecc"][0]
                        best_argp[j] = res_twin["argp"][0]
                        best_M_EB[j] = res_twin["M_EB"][0]
                        best_R_EB[j] = res_twin["R_EB"][0]
                        best_fluxratio_EB[j] = res_twin["fluxratio_EB"][0]
                        best_fluxratio_comp[j] = res_twin["fluxratio_comp"][0]
                        lnZ[j] = res_twin["lnZ"]

                    if "DTP" in drop_scenario or trilegal_missing:
                        j = 9
                        targets[j] = ID
                        star_num[j] = 1
                        scenarios[j] = "DTP"
                        lnZ[j] = -np.inf
                    else:
                        if verbose == 1:
                            print(
                                "Calculating DTP scenario "
                                + "probability for " + str(ID) + "."
                                )

                        res = lnZ_DTP(
                            time, flux, flux_err, P_orb,
                            M_s, R_s, Teff, Z,
                            Tmag, Jmag, Hmag, Kmag,
                            trilegal_fname,
                            contrast_curve_file, filt,
                            N, parallel, self.mission,
                            flatpriors,
                            exptime, nsamples
                            )
                        # self.res_DTP = res
                        j = 9
                        targets[j] = ID
                        star_num[j] = 1
                        scenarios[j] = "DTP"
                        best_M_host[j] = res["M_s"][0]
                        best_R_host[j] = res["R_s"][0]
                        best_u1[j] = res["u1"][0]
                        best_u2[j] = res["u2"][0]
                        best_P_orb[j] = res["P_orb"][0]
                        best_i[j] = res["inc"][0]
                        best_b[j] = res["b"][0]
                        best_R_p[j] = res["R_p"][0]
                        best_ecc[j] = res["ecc"][0]
                        best_argp[j] = res["argp"][0]
                        best_M_EB[j] = res["M_EB"][0]
                        best_R_EB[j] = res["R_EB"][0]
                        best_fluxratio_EB[j] = res["fluxratio_EB"][0]
                        best_fluxratio_comp[j] = res["fluxratio_comp"][0]
                        lnZ[j] = res["lnZ"]

                    if "DEB" in drop_scenario or trilegal_missing:
                        j = 10
                        targets[j] = ID
                        star_num[j] = 1
                        scenarios[j] = "DEB"
                        lnZ[j] = -np.inf
                        j = 11
                        targets[j] = ID
                        star_num[j] = 1
                        scenarios[j] = "DEBx2P"
                        lnZ[j] = -np.inf
                    else:
                        if verbose == 1:
                            print(
                                "Calculating DEB and DEBx2P scenario "
                                + "probabilities for " + str(ID) + "."
                                )
                        res, res_twin = lnZ_DEB(
                            time, flux, flux_err, P_orb,
                            M_s, R_s, Teff, Z,
                            Tmag, Jmag, Hmag, Kmag,
                            trilegal_fname,
                            contrast_curve_file, filt,
                            N, parallel, self.mission,
                            flatpriors,
                            exptime, nsamples
                            )
                        # self.res_DEB = res
                        j = 10
                        targets[j] = ID
                        star_num[j] = 1
                        scenarios[j] = "DEB"
                        best_M_host[j] = res["M_s"][0]
                        best_R_host[j] = res["R_s"][0]
                        best_u1[j] = res["u1"][0]
                        best_u2[j] = res["u2"][0]
                        best_P_orb[j] = res["P_orb"][0]
                        best_i[j] = res["inc"][0]
                        best_b[j] = res["b"][0]
                        best_R_p[j] = res["R_p"][0]
                        best_ecc[j] = res["ecc"][0]
                        best_argp[j] = res["argp"][0]
                        best_M_EB[j] = res["M_EB"][0]
                        best_R_EB[j] = res["R_EB"][0]
                        best_fluxratio_EB[j] = res["fluxratio_EB"][0]
                        best_fluxratio_comp[j] = res["fluxratio_comp"][0]
                        lnZ[j] = res["lnZ"]
                        # self.res_DEBx2P = res_twin
                        j = 11
                        targets[j] = ID
                        star_num[j] = 1
                        scenarios[j] = "DEBx2P"
                        best_M_host[j] = res_twin["M_s"][0]
                        best_R_host[j] = res_twin["R_s"][0]
                        best_u1[j] = res_twin["u1"][0]
                        best_u2[j] = res_twin["u2"][0]
                        best_P_orb[j] = res_twin["P_orb"][0]
                        best_i[j] = res_twin["inc"][0]
                        best_b[j] = res_twin["b"][0]
                        best_R_p[j] = res_twin["R_p"][0]
                        best_ecc[j] = res_twin["ecc"][0]
                        best_argp[j] = res_twin["argp"][0]
                        best_M_EB[j] = res_twin["M_EB"][0]
                        best_R_EB[j] = res_twin["R_EB"][0]
                        best_fluxratio_EB[j] = res_twin["fluxratio_EB"][0]
                        best_fluxratio_comp[j] = res_twin["fluxratio_comp"][0]
                        lnZ[j] = res_twin["lnZ"]

                    if "BTP" in drop_scenario or trilegal_missing:
                        j = 12
                        targets[j] = ID
                        star_num[j] = 2
                        scenarios[j] = "BTP"
                        lnZ[j] = -np.inf
                    else:
                        if verbose == 1:
                            print(
                                "Calculating BTP scenario "
                                + "probability for " + str(ID) + "."
                                )

                        res = lnZ_BTP(
                            time, flux, flux_err, P_orb,
                            M_s, R_s, Teff,
                            Tmag, Jmag, Hmag, Kmag,
                            trilegal_fname,
                            contrast_curve_file, filt,
                            N, parallel, self.mission,
                            flatpriors,
                            exptime, nsamples
                            )
                        # self.res_BTP = res
                        j = 12
                        targets[j] = ID
                        star_num[j] = 2
                        scenarios[j] = "BTP"
                        best_M_host[j] = res["M_s"][0]
                        best_R_host[j] = res["R_s"][0]
                        best_u1[j] = res["u1"][0]
                        best_u2[j] = res["u2"][0]
                        best_P_orb[j] = res["P_orb"][0]
                        best_i[j] = res["inc"][0]
                        best_b[j] = res["b"][0]
                        best_R_p[j] = res["R_p"][0]
                        best_ecc[j] = res["ecc"][0]
                        best_argp[j] = res["argp"][0]
                        best_M_EB[j] = res["M_EB"][0]
                        best_R_EB[j] = res["R_EB"][0]
                        best_fluxratio_EB[j] = res["fluxratio_EB"][0]
                        best_fluxratio_comp[j] = res["fluxratio_comp"][0]
                        lnZ[j] = res["lnZ"]

                    if "BEB" in drop_scenario or trilegal_missing:
                        j = 13
                        targets[j] = ID
                        star_num[j] = 2
                        scenarios[j] = "BEB"
                        lnZ[j] = -np.inf
                        j = 14
                        targets[j] = ID
                        star_num[j] = 2
                        scenarios[j] = "BEBx2P"
                        lnZ[j] = -np.inf
                    else:
                        if verbose == 1:
                            print(
                                "Calculating BEB and BEBx2P scenario "
                                + "probabilities for " + str(ID) + "."
                                )

                        res, res_twin = lnZ_BEB(
                            time, flux, flux_err, P_orb,
                            M_s, R_s, Teff,
                            Tmag, Jmag, Hmag, Kmag,
                            trilegal_fname,
                            contrast_curve_file, filt,
                            N, parallel, self.mission,
                            flatpriors,
                            exptime, nsamples
                            )
                        # self.res_BEB = res
                        j = 13
                        targets[j] = ID
                        star_num[j] = 2
                        scenarios[j] = "BEB"
                        best_M_host[j] = res["M_s"][0]
                        best_R_host[j] = res["R_s"][0]
                        best_u1[j] = res["u1"][0]
                        best_u2[j] = res["u2"][0]
                        best_P_orb[j] = res["P_orb"][0]
                        best_i[j] = res["inc"][0]
                        best_b[j] = res["b"][0]
                        best_R_p[j] = res["R_p"][0]
                        best_ecc[j] = res["ecc"][0]
                        best_argp[j] = res["argp"][0]
                        best_M_EB[j] = res["M_EB"][0]
                        best_R_EB[j] = res["R_EB"][0]
                        best_fluxratio_EB[j] = res["fluxratio_EB"][0]
                        best_fluxratio_comp[j] = res["fluxratio_comp"][0]
                        lnZ[j] = res["lnZ"]
                        # self.res_BEBx2P = res_twin
                        j = 14
                        targets[j] = ID
                        star_num[j] = 2
                        scenarios[j] = "BEBx2P"
                        best_M_host[j] = res_twin["M_s"][0]
                        best_R_host[j] = res_twin["R_s"][0]
                        best_u1[j] = res_twin["u1"][0]
                        best_u2[j] = res_twin["u2"][0]
                        best_P_orb[j] = res_twin["P_orb"][0]
                        best_i[j] = res_twin["inc"][0]
                        best_b[j] = res_twin["b"][0]
                        best_R_p[j] = res_twin["R_p"][0]
                        best_ecc[j] = res_twin["ecc"][0]
                        best_argp[j] = res_twin["argp"][0]
                        best_M_EB[j] = res_twin["M_EB"][0]
                        best_R_EB[j] = res_twin["R_EB"][0]
                        best_fluxratio_EB[j] = res_twin["fluxratio_EB"][0]
                        best_fluxratio_comp[j] = res_twin["fluxratio_comp"][0]
                        lnZ[j] = res_twin["lnZ"]

            # nearby stars
            else:
                # if a property is unknown, assume solar value
                if np.isnan(Teff):
                    Teff = 5777
                if np.isnan(M_s):
                    M_s = 1.0
                if np.isnan(R_s):
                    R_s = 1.0
                if verbose == 1:
                    print(
                        "Calculating NTP, NEB, and NEB2xP scenario "
                        + "probabilities for " + str(ID) + "."
                        )

                res = lnZ_TTP(
                    time, flux, flux_err, P_orb,
                    M_s, R_s, Teff, Z,
                    N, parallel, self.mission,
                    flatpriors,
                    exptime, nsamples
                    )
                j = 15 + 3*(i-1)
                targets[j] = ID
                star_num[j] = 1
                scenarios[j] = "NTP"
                best_M_host[j] = res["M_s"][0]
                best_R_host[j] = res["R_s"][0]
                best_u1[j] = res["u1"][0]
                best_u2[j] = res["u2"][0]
                best_P_orb[j] = res["P_orb"][0]
                best_i[j] = res["inc"][0]
                best_b[j] = res["b"][0]
                best_R_p[j] = res["R_p"][0]
                best_ecc[j] = res["ecc"][0]
                best_argp[j] = res["argp"][0]
                best_M_EB[j] = res["M_EB"][0]
                best_R_EB[j] = res["R_EB"][0]
                best_fluxratio_EB[j] = res["fluxratio_EB"][0]
                best_fluxratio_comp[j] = res["fluxratio_comp"][0]
                lnZ[j] = res["lnZ"]

                res, res_twin = lnZ_TEB(
                    time, flux, flux_err, P_orb,
                    M_s, R_s, Teff, Z,
                    N, parallel, self.mission,
                    flatpriors,
                    exptime, nsamples
                    )
                j = 16 + 3*(i-1)
                targets[j] = ID
                star_num[j] = 1
                scenarios[j] = "NEB"
                best_M_host[j] = res["M_s"][0]
                best_R_host[j] = res["R_s"][0]
                best_u1[j] = res["u1"][0]
                best_u2[j] = res["u2"][0]
                best_P_orb[j] = res["P_orb"][0]
                best_i[j] = res["inc"][0]
                best_b[j] = res["b"][0]
                best_R_p[j] = res["R_p"][0]
                best_ecc[j] = res["ecc"][0]
                best_argp[j] = res["argp"][0]
                best_M_EB[j] = res["M_EB"][0]
                best_R_EB[j] = res["R_EB"][0]
                best_fluxratio_EB[j] = res["fluxratio_EB"][0]
                best_fluxratio_comp[j] = res["fluxratio_comp"][0]
                lnZ[j] = res["lnZ"]
                j = 17 + 3*(i-1)
                targets[j] = ID
                star_num[j] = 1
                scenarios[j] = "NEBx2P"
                best_M_host[j] = res_twin["M_s"][0]
                best_R_host[j] = res_twin["R_s"][0]
                best_u1[j] = res_twin["u1"][0]
                best_u2[j] = res_twin["u2"][0]
                best_P_orb[j] = res_twin["P_orb"][0]
                best_i[j] = res_twin["inc"][0]
                best_b[j] = res_twin["b"][0]
                best_R_p[j] = res_twin["R_p"][0]
                best_ecc[j] = res_twin["ecc"][0]
                best_argp[j] = res_twin["argp"][0]
                best_M_EB[j] = res_twin["M_EB"][0]
                best_R_EB[j] = res_twin["R_EB"][0]
                best_fluxratio_EB[j] = res_twin["fluxratio_EB"][0]
                best_fluxratio_comp[j] = res_twin["fluxratio_comp"][0]
                lnZ[j] = res_twin["lnZ"]

        # calculate the relative probability of each scenario
        relative_probs, _norm_status = _normalize_probabilities(lnZ)
        if _norm_status == 'anomaly':
            warnings.warn(
                "NaN or +inf in scenario log-evidences. This indicates "
                "missing stellar parameters or a numerical anomaly "
                "unrelated to geometric exclusions. Inspect self.lnZ for diagnostics.",
                RuntimeWarning,
                stacklevel=2,
            )
            self.FPP_degenerate = True
        elif _norm_status == 'all_neginf':
            warnings.warn(
                "All scenario log-evidences are -inf: every MC draw was "
                "geometrically invalid. FPP=1.0 reflects a failed "
                "computation, not a confident false positive. "
                "Inspect self.lnZ for diagnostics.",
                RuntimeWarning,
                stacklevel=2,
            )
            self.FPP_degenerate = True
        else:
            self.FPP_degenerate = False

        # now save all of the arrays as a dataframe
        prob_df = DataFrame({
            "ID": targets,
            "scenario": scenarios,
            "M_s": best_M_host,
            "R_s": best_R_host,
            "P_orb": best_P_orb,
            "inc": best_i,
            "b": best_b,
            "ecc": best_ecc,
            "w": best_argp,
            "R_p": best_R_p,
            "M_EB": best_M_EB,
            "R_EB": best_R_EB,
            "prob": relative_probs
            })
        self.probs = prob_df
        self.lnZ = lnZ
        self.star_num = star_num
        self.u1 = best_u1
        self.u2 = best_u2
        self.fluxratio_EB = best_fluxratio_EB
        self.fluxratio_comp = best_fluxratio_comp

        # calculate the FPP and EBP
        self.FPP = 1-(prob_df.prob[0]+prob_df.prob[3]+prob_df.prob[9])
        if len(prob_df.prob) > 15:
            self.NFPP = np.sum(prob_df.prob[15:])
        else:
            self.NFPP = 0.0

        return

    def plot_fits(self, time: np.ndarray,
                  flux_0: np.ndarray, flux_err_0: float,
                  save: bool = False, fname: str = None):
        """Visualize best-fit for each scenarios.

        Plots light curve for best-fit instance of each scenario.

        Args:
            time (numpy array): Time of each data point
                [days from transit midpoint].
            flux_0 (numpy array): Normalized flux of each data point,
                using the same convention as calc_probs() (see its
                dilution_corrected argument).
            flux_err_0 (float): Uncertainty of flux.
            save (bool): Whether or not to save plot as pdf.
            fname (str): File name of pdf.
        """
        scenario_idx = self.probs[self.probs["ID"] != 0].index.values
        df = self.probs[self.probs["ID"] != 0]
        star_num = self.star_num[self.probs["ID"] != 0]
        u1s = self.u1[self.probs["ID"] != 0]
        u2s = self.u2[self.probs["ID"] != 0]
        fluxratios_EB = self.fluxratio_EB[self.probs["ID"] != 0]
        fluxratios_comp = self.fluxratio_comp[self.probs["ID"] != 0]

        # match the light-curve handling used in calc_probs()
        fluxratio_target = self.stars["fluxratio"].values[0]
        if not getattr(self, "dilution_corrected", True):
            flux_0, flux_err_0 = renorm_flux(
                flux_0, flux_err_0, fluxratio_target
                )

        model_time = np.linspace(min(time), max(time), 100)

        f, ax = plt.subplots(
            len(df)//3, 3, figsize=(12, len(df)//3*4), sharex=True
            )
        for i in range(len(df)//3):
            for j in range(3):
                if i == 0:
                    k = j
                else:
                    k = 3*i+j
                # derive this star's light curve from the on-target one
                idx = np.argwhere(
                    self.stars["ID"].values == str(df["ID"].values[k])
                    )[0, 0]
                fluxratio_i = self.stars["fluxratio"].values[idx]
                flux = 1.0 + (fluxratio_target/fluxratio_i)*(flux_0 - 1.0)
                flux_err = flux_err_0 * fluxratio_target/fluxratio_i
                # all TPs
                if j == 0:
                    if star_num[k] == 1:
                        comp = False
                    else:
                        comp = True
                    a = (
                        (G*df["M_s"].values[k]*Msun)/(4*pi**2)
                        * (df['P_orb'].values[k]*86400)**2
                        )**(1/3)
                    u1, u2 = u1s[k], u2s[k]
                    # if scenario was not skipped, calculate best-fit lc
                    if df["M_s"].values[k] != 0.0:
                        best_model = simulate_TP_transit(
                            model_time,
                            df['R_p'].values[k], df['P_orb'].values[k],
                            df['inc'].values[k], a, df["R_s"].values[k],
                            u1, u2,
                            df["ecc"].values[k], df["w"].values[k],
                            fluxratios_comp[k], comp
                            )
                    else:
                        best_model = np.ones(len(model_time))
                # all small EBs
                elif j == 1:
                    if star_num[k] == 1:
                        comp = False
                    else:
                        comp = True
                    mass = df["M_s"].values[k] + df["M_EB"].values[k]
                    a = (
                        (G*mass*Msun)/(4*pi**2)
                        * (df['P_orb'].values[k]*86400)**2
                        )**(1/3)
                    u1, u2 = u1s[k], u2s[k]
                    # if scenario was not skipped, calculate best-fit lc
                    if df["M_s"].values[k] != 0.0:
                        best_model = simulate_EB_transit(
                            model_time,
                            df["R_EB"].values[k], fluxratios_EB[k],
                            df['P_orb'].values[k], df['inc'].values[k],
                            a, df["R_s"].values[k], u1, u2,
                            df["ecc"].values[k], df["w"].values[k],
                            fluxratios_comp[k], comp
                            )[0]
                    else:
                        best_model = np.ones(len(model_time))
                # all twin EBs
                elif j == 2:
                    if star_num[k] == 1:
                        comp = False
                    else:
                        comp = True
                    mass = df["M_s"].values[k] + df["M_EB"].values[k]
                    a = (
                        (G*mass*Msun)/(4*pi**2)
                        * (df['P_orb'].values[k]*86400)**2
                        )**(1/3)
                    u1, u2 = u1s[k], u2s[k]
                    # if scenario was not skipped, calculate best-fit lc
                    if df["M_s"].values[k] != 0.0:
                        best_model = simulate_EB_transit(
                            model_time,
                            df["R_EB"].values[k], fluxratios_EB[k],
                            df['P_orb'].values[k], df['inc'].values[k],
                            a, df["R_s"].values[k], u1, u2,
                            df["ecc"].values[k], df["w"].values[k],
                            fluxratios_comp[k], comp
                            )[0]
                    else:
                        best_model = np.ones(len(model_time))

                y_formatter = ticker.ScalarFormatter(useOffset=False)
                ax[i, j].yaxis.set_major_formatter(y_formatter)
                ax[i, j].errorbar(
                    time, flux, flux_err, fmt=".",
                    color="blue", alpha=0.25, zorder=0,
                    rasterized=True
                    )
                ax[i, j].plot(
                    model_time, best_model, "k-", lw=3, zorder=2
                    )
                ax[i, j].set_ylabel("normalized flux", fontsize=12)
                ax[i, j].annotate(
                    str(df["ID"].values[k]), xy=(0.05, 0.92),
                    xycoords="axes fraction", fontsize=12
                    )
                ax[i, j].annotate(
                    str(df["scenario"].values[k]), xy=(0.05, 0.05),
                    xycoords="axes fraction", fontsize=12
                    )
        ax[len(df)//3-1, 0].set_xlabel(
            "days from transit center", fontsize=12
            )
        ax[len(df)//3-1, 1].set_xlabel(
            "days from transit center", fontsize=12
            )
        ax[len(df)//3-1, 2].set_xlabel(
            "days from transit center", fontsize=12
            )
        if save is False:
            plt.tight_layout()
            plt.show()
        elif (save is True) & (fname is None):
            plt.tight_layout()
            target_star = self.stars.ID.values[0]
            plt.savefig("TIC"+str(target_star)+"_fits.pdf")
        else:
            plt.tight_layout()
            plt.savefig(fname+".pdf")
        return
