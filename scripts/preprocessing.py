import pandas as pd
import numpy as np


def fft_denoise(series: pd.Series, filter_frequency=0.1) -> pd.Series:
    n = series.shape[0]
    frequency = np.fft.fft(series, n)
    psd = frequency * np.conj(frequency) / n
    frequency *= (psd > filter_frequency)
    denoised_signal = np.fft.ifft(frequency)
    return pd.Series(denoised_signal, index=series.index)


def iqr_outlier_removal(series: pd.Series, threshold=1.5) -> pd.Series:
    copy = series.copy()
    q1 = copy.quantile(0.25)
    q2 = copy.quantile(0.75)
    iqr = q2 - q1
    lower_bound = q1 - threshold * iqr
    upper_bound = q2 + threshold * iqr
    copy.iloc[(lower_bound > copy) | (copy > upper_bound)] = np.nan
    return copy.ffill()


def zscore_outlier_removal(series: pd.Series, threshold=6) -> pd.Series:
    copy = series.copy()
    mu = copy.mean()
    std = copy.std()
    filt = ((copy - mu) / std) > threshold
    copy.iloc[filt] = np.nan
    return copy.ffill()