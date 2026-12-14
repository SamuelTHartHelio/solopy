#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Dec 14 11:09:31 2026

@author: shart
"""

#--------imports--------#
import os
import sys
import glob
import time
import sunpy.map
import numpy as np
import pandas as pd
import matplotlib.colors
import astropy.units as u
from datetime import datetime
import spacepy.pycdf as pycdf
from datetime import timedelta
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.colors as mcolors
from astropy.coordinates import SkyCoord
from matplotlib.patches import FancyArrowPatch

plt.rcParams["font.family"] = "Helvetica"
np.seterr(divide='ignore', invalid='ignore')

#required line to import shared solopy package
if os.path.dirname(os.getcwd()) not in sys.path: sys.path.insert(0,os.path.dirname(os.getcwd())) 
from solopy import read_solo
from solopy import spectral_analysis as SA
from solopy import general_funcs as gf
from solopy import ephemeris as ephem