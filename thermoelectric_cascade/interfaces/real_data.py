"""
interfaces.real_data
====================
Drop-in replacements for surrogate models that accept actual DFT/DMFT outputs.
"""

from __future__ import annotations
import numpy as np
import warnings
from pathlib import Path
from typing import Optional
from ..surrogates.electronic import BandStructureResult, TransportResult
from ..surrogates.phonon import PhononResult


class DFPTBandInterface:
    """
    Replace the cDFPT surrogate with actual band structure data.
    
    Reads a CSV with columns: T_K, Eg_eV [, m_e_eff, m_h_eff, Z_qp]
    """
    def __init__(self, csv_path, material):
        self.csv_path = Path(csv_path)
        self.material = material
        self._data = np.loadtxt(csv_path, delimiter=",", comments="#")
        if self._data.ndim == 1:
            self._data = self._data.reshape(1, -1)

    def __call__(self, material, T, xc_delta=0.0, U_delta=0.0):
        from scipy.interpolate import interp1d
        T = np.atleast_1d(T)
        Eg_interp = interp1d(self._data[:,0], self._data[:,1]+xc_delta,
                             fill_value="extrapolate")
        Eg_T = np.maximum(Eg_interp(T), 0.05)
        m_e_T = (interp1d(self._data[:,0], self._data[:,2],
                          fill_value="extrapolate")(T)
                 if self._data.shape[1] >= 4 else np.full_like(T, material.m_e_eff))
        m_h_T = (interp1d(self._data[:,0], self._data[:,3],
                          fill_value="extrapolate")(T)
                 if self._data.shape[1] >= 4 else np.full_like(T, material.m_h_eff))
        Z_T   = (np.clip(interp1d(self._data[:,0], self._data[:,4],
                         fill_value="extrapolate")(T), 0.05, 1.0)
                 if self._data.shape[1] >= 5 else np.ones_like(T))
        kB = 8.617333e-5
        return BandStructureResult(T=T, band_gap=Eg_T, m_e_eff=m_e_T,
                                   m_h_eff=m_h_T, Z_qp=Z_T,
                                   seebeck_energy_scale=kB*T,
                                   uncertainty_gap=np.full_like(T,0.05),
                                   source=str(self.csv_path.name))


class DMFTTransportInterface:
    """
    Replace the Kubo-DMFT surrogate with actual DMFT transport data.
    
    Reads a CSV with columns: T_K, S_uVK, sigma_Scm, kappa_e_WmK
    """
    def __init__(self, csv_path):
        self.csv_path = Path(csv_path)
        self._data = np.loadtxt(csv_path, delimiter=",", comments="#")
        if self._data.ndim == 1:
            self._data = self._data.reshape(1, -1)

    def __call__(self, material, band_result, n_carrier=None, tau_imp_factor=1.0):
        from scipy.interpolate import interp1d
        T = band_result.T
        make = lambda col: interp1d(self._data[:,0], self._data[:,col],
                                    fill_value="extrapolate")(T)
        S, sig, ke = make(1), make(2)*tau_imp_factor, make(3)
        pf = (S*1e-6)**2 * (sig*100) * 1e6
        return TransportResult(T=T, seebeck=S, sigma=sig, kappa_e=ke,
                               power_factor=pf,
                               seebeck_uncertainty=0.10*np.abs(S),
                               sigma_uncertainty=0.15*sig,
                               source=str(self.csv_path.name))


class SCPHPhononInterface:
    """
    Replace the SCPH surrogate with actual ALAMODE/ShengBTE kappa_L data.
    
    Reads a CSV with columns: T_K, kappa_L_WmK
    """
    def __init__(self, csv_path):
        self.csv_path = Path(csv_path)
        self._data = np.loadtxt(csv_path, delimiter=",", comments="#")
        if self._data.ndim == 1:
            self._data = self._data.reshape(1, -1)

    def __call__(self, material, T, grain_size_nm=1e6,
                 gruneisen_delta=0.0, disorder_factor=1.0):
        from scipy.interpolate import interp1d
        T = np.atleast_1d(T)
        kL_fn = interp1d(self._data[:,0], self._data[:,1],
                         kind="cubic", fill_value="extrapolate")
        kL = np.maximum(kL_fn(T), 0.05)
        if grain_size_nm < 1e5:
            mfp_est = 200.0 * (300.0/T)
            kL *= grain_size_nm / (grain_size_nm + mfp_est)
        kB = 8.617333e-5
        omega_D = kB * material.debye_temperature / 4.136e-3
        omega_grid = np.linspace(0.05, 1.0, 30) * omega_D
        mfp_shape = (omega_D/3.0/omega_grid)**2
        mfp_spectrum = np.outer(200*300/T, mfp_shape/mfp_shape.max())
        return PhononResult(T=T, kappa_L=kL, kappa_L_min=np.ones_like(T)*0.1,
                            gruneisen_eff=np.ones_like(T)*(
                                material.gruneisen_parameter+gruneisen_delta),
                            mfp_spectrum=mfp_spectrum, omega_grid=omega_grid,
                            klemens_gamma=0.0,
                            kappa_L_uncertainty=0.20*kL,
                            source=str(self.csv_path.name))
