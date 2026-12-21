#!/usr/bin/env python
# coding: utf-8

# # Time Domain

# In[1]:


import numpy as np
import scipy.signal as signal
from numpy.fft import fft, ifft

# ## Algotithms

# General Algorithms

# In[2]:


def smoothing(signal: list, window: int):
    smothed_signal = []

    for i in range(len(signal) - window + 1):
        values = signal[i : i + window]
        average = np.mean(values)
        smothed_signal.append(average)

    return np.array(smothed_signal)


def sharpning(signal: list):
    first_derivative = []
    second_derivative = []

    for i in range(1, len(signal) - 1):
        value = signal[i] - signal[i - 1]
        first_derivative.append(value)

    for i in range(1, len(signal) - 2):
        value = signal[i + 1] - (2 * signal[i]) + signal[i - 1]
        second_derivative.append(value)

    return np.array(first_derivative), np.array(second_derivative)


def folding(indices: list):
    return -indices[::-1]


def delay(indices: list, k: int):
    return [idx + k for idx in indices]


def advance(indices: list, k: int):
    return [idx - k for idx in indices]


def remove_shift(indices: list, k: int):
    return [idx - k for idx in indices]


def remove_dc_component(signal: list):
    signal = np.asarray(signal)
    return signal - np.mean(signal)

# Filters

# In[ ]:


filters = {
    "Low Pass": "lowpass",
    "High Pass": "highpass",
    "Band Pass": "bandpass",
    "Band Reject": "bandstop",
}

windows = {
    "Hamming Window": "hamming",
    "Hann Window": "han",
    "Blackman Window": "black",
}

# In[4]:


def fir(
    noisy_signal: list,
    n: int,
    cutoff: int | float,
    sampling_frequency: int | float,
    width: int | float | None = None,
    window: str = "hamming",
    filter_type: str = "lowpass",
):
    # design filter with firwin
    filter_signal = signal.firwin(
        numtaps=n,
        cutoff=cutoff,
        width=width,
        window=windows[window],
        pass_zero=filters[filter_type],
        fs=sampling_frequency,
    )

    # apply filter
    filterd = signal.lfilter(b=filter_signal, a=1.0, x=noisy_signal)

    return np.real_if_close(filterd)

# Resambling

# In[5]:


def upsampling(signal: list, L: int):
    x = np.asarray(signal)
    result = np.zeros(len(signal) + (((len(signal) - 1) * (L - 1))))

    result[::L] = x

    return result


def down_sampling(signal: list, M: int):
    return [signal[::M]]


def rational_sampling(
    signal: list,
    L: int,
    M: int,
    sampling_frequency: int,
):
    # up sampling
    upsampled = upsampling(signal, L)

    # low pass filter
    new_fs = sampling_frequency * L
    cutoff = new_fs / (2 * max(L, M))
    n = 10 * max(L, M) + 1

    filterd = fir(
        noisy_signal=upsampled,
        n=n,
        cutoff=cutoff,
        sampling_frequency=new_fs,
    )

    # downsampling
    downsampled = down_sampling(filterd, M)

    return down_sampling

# ---
