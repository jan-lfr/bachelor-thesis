# %% Imports
import sys
from pathlib import Path
import pandas as pd
from IPython.display import display


import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import time

from algorithms.selective_refinement import (
    selective_refinement_vectorised
    )
from models.corroded_beam import G, G_k, sample

from algorithms.mlmc import mlmc_sr

from algorithms.monte_carlo import MC_Pilot,MC

n=10**7
rng = np.random.default_rng(12345)

stepwidth = 0.1
T = 20

timegrid = np.arange(0,T+stepwidth,stepwidth)

w = sample(n,rng)


g = G(*w,0)
check = g < 0

for t in timegrid:
    print(f"t = {t}")
    idx = np.nonzero(check)[0]
    g[idx] = G(*w[idx],t)
    check = g < 0



