#!/usr/bin/env python
# coding: utf-8

# # Correlation

# In[1]:


import numpy as np
from numpy.fft import fft, ifft

# ## Algorithms

# In[2]:


def cross_correlation(signalX: list, signalY: list):
    N = len(signalX) + len(signalY) - 1
    X = np.pad(signalX, (0, N - len(signalX)))
    Y = np.pad(signalY, (0, N - len(signalY)))

    # go to frequency domain
    X = fft(X)
    X = np.conjugate(X)
    # X = X.real -1j * X.imag

    Y = fft(Y)

    R = X * Y

    result = ifft(R)
    # Arrange lags from -(len(Y)-1) to len(X)-1
    result = np.concatenate((result[-(len(signalY) - 1) :], result[: len(signalX)]))

    # return to time domain
    return np.real_if_close(result)


def normalized_cross_correlation(signalX: list, singalY: list):
    X = np.asarray(signalX)
    Y = np.asarray(singalY)

    denominator = np.sqrt(np.sum(X**2) * np.sum(Y**2))
    numerator = cross_correlation(signalX, singalY)

    return numerator / denominator


def time_analysis(signalX: list, singalY: list, sampling_rate: int | float):
    R = cross_correlation(signalX, singalY)
    lags = np.arange(-(len(singalY) - 1), len(signalX))

    idx = np.argmax(R)

    lag = lags[idx]
    time_delay = -lag / sampling_rate

    return {
        "Lag": lag,
        "Time Delay": time_delay,
        "Best Correlation": R[idx],
    }

# ---
