#!/usr/bin/env python
# coding: utf-8

# # Frequency Domain

# In[1]:


import numpy as np
from numpy.fft import fft, ifft

# ## Algorithms

# In[2]:


def fourier(signal: list):
    X = fft(signal)

    amplitudes = np.abs(X)
    phases = np.angle(X)

    return np.array(amplitudes), np.array(phases)

def remove_dc_component(signal: list):
    X = fft(signal)
    X[0] = 0

    return np.real_if_close(X)

def modify_signal_component(
    indices: list,
    frequencies: list,
    signal: list,
    frequency: int | float,
    amplitude: int | float,
    phase_shift: int | float,
):
    X = fft(signal)

    N = len(X)
    frequencies = np.array(frequencies)

    idx = np.argmin(np.abs(frequencies - frequency))
    opposite_idx = np.argmin(np.abs(frequencies + frequency))

    X[idx] = amplitude * np.exp(1j * phase_shift)
    if idx != opposite_idx:
        X[opposite_idx] = np.conjugate(X[idx])

    return np.array(ifft(X))

def inverse_fourier(signal: list):
    x = ifft(signal)
    return np.real_if_close(x)

# ---
