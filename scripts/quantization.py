#!/usr/bin/env python
# coding: utf-8

# # Quantization

# In[1]:


import numpy as np
import math

# ## Algorithm

# In[2]:


def quantization(signal: list, levels: int):
    minimum = min(signal)
    maximum = max(signal)
    delta = (maximum - minimum) / levels
    bits = int(math.log2(levels))

    quantized = []
    errors = []
    codes = []

    for x in signal:
        level = (x - minimum) / delta
        if level >= levels:
            level = levels - 1

        midpoint = minimum + (level + 0.5) * delta
        error = x - midpoint
        code = format(int(level), f"0{bits}b")

        quantized.append(midpoint)
        errors.append(error)
        codes.append(code)

    return quantized, errors, codes

# ---
