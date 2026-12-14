from typing import ClassVar

import numpy as np

from geometry.base import Base

R = 287.058
GAMMA = 1.4
G0 = 9.80665
ISA_T0 = 288.15  # K
ISA_P0 = 101325.0  # Pa
ISA_LAPSE = 0.0065  # K/m, troposphere
ISA_TROPOPAUSE = 11000.0  # m


def get_rho(pressure, temperature):
    return pressure / (R * temperature)


class Air(Base):
    cols: ClassVar[list[str]] = ["P", "T", "rho"]

    @staticmethod
    def iso_sea_level(length: int):
        return Air(101325, 288.15, get_rho(101325, 288.15)).tile(length)

    @staticmethod
    def from_pt(pressure, temperature):
        return Air(pressure, temperature, get_rho(pressure, temperature))

    @staticmethod
    def isa(height, temperature_offset=0.0, sea_level_pressure=ISA_P0):
        """The standard atmosphere at geopotential heights (m) up to 20 km, with
        the temperature shifted by temperature_offset (K) at every height.

        Pressure follows from the hydrostatic equation with the shifted
        temperature and sea_level_pressure (Pa) at height 0, so a warm day has a
        higher pressure aloft than the standard day: the density at a height
        changes less than the temperature alone would say.
        """
        h = np.atleast_1d(np.asarray(height, float))
        if np.any(h > 20000):
            raise ValueError("Air.isa covers heights up to 20 km")
        T0 = ISA_T0 + temperature_offset
        n = G0 / (R * ISA_LAPSE)
        ht = np.minimum(h, ISA_TROPOPAUSE)
        T = T0 - ISA_LAPSE * ht
        p = sea_level_pressure * (T / T0) ** n
        above = h > ISA_TROPOPAUSE  # isothermal to 20 km
        p = np.where(above, p * np.exp(-G0 * (h - ISA_TROPOPAUSE) / (R * T)), p)
        return Air.from_pt(p, T)
