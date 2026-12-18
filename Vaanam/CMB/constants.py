"""
Physical constants used often in CMB work, in SI units.

These are used by the SED and ILC routines, e.g. to evaluate the Planck function
and to convert between intensity and CMB temperature units.
"""

#: Speed of light in vacuum, in m/s (exact SI value).
c = 299_792_458

#: Planck constant, in J s (exact SI value).
h = 6.626_070_15 * 1e-34

#: Boltzmann constant, in J/K (exact SI value).
k = 1.380649 * 1e-23

#: Mean CMB temperature today, in K (Fixsen 2009).
Tcmb = 2.7255
