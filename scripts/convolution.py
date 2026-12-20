#!/usr/bin/env python
# coding: utf-8

# # Convolution

# In[1]:


import numpy as np
from numpy.fft import fft, ifft

# ## Algorithm

# In[2]:


def convolution(signalX: list, filterH: list):
    N = len(signalX) + len(filterH) - 1
    # go to frequency domain
    X = fft(signalX, n=N)
    H = fft(filterH, n=N)

    Y = X * H

    # return to time domain
    return np.real_if_close(ifft(Y))

# ---
