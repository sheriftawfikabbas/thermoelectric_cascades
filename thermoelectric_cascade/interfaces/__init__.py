"""interfaces — real-data drop-ins for surrogate models."""
from .real_data import DFPTBandInterface, DMFTTransportInterface, SCPHPhononInterface
from .materials_project import MaterialsProjectBandgap

__all__ = [
    "DFPTBandInterface",
    "DMFTTransportInterface",
    "SCPHPhononInterface",
    "MaterialsProjectBandgap",
]
