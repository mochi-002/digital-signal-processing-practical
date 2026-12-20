#!/usr/bin/env python
# coding: utf-8

# # Arithmetic Operation

# In[1]:


import numpy as np # type: ignore

# ## Algorithms

# In[2]:


def add(signalX: list, signalY: list):
    return np.array(signalX) + np.array(signalY)

def subtract(signalX: list, signalY: list):
    return np.array(signalX) - np.array(signalY)

def multiply(signal: list, constant: int | float):
    return np.array(signal) * constant

def square(signal: list):
    return np.array(signal) ** 2

def normalization(signal: list, start: int, end: int):
    values = np.array(signal, dtype=float)
    minimum = values.min()
    maximum = values.max()
    normalized = (values - minimum) / (maximum - minimum)
    if start == -1 and end == 1:
        normalized = 2 * normalized - 1
    return np.array(normalized)

def accuminlation(signal: list):
    if len(signal) == 0:
        return np.array([])

    prefix = [signal[0]]
    for i in range(1, len(signal)):
        prefix.append(prefix[i - 1] + signal[i])
    return np.array(prefix)

# ---
