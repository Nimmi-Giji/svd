import numpy as np

def calculate_mse(original, reconstructed):
    """
    Computes Mean Squared Error
    Formula: MSE = (1/mn) * ΣΣ (A - Ak)^2
    """
    # MSE is the average of the squared differences between pixels 
    mse = np.mean((original - reconstructed) ** 2) 
    return mse

def calculate_psnr(mse, max_pixel=255.0):
    """
    Computes Peak Signal-to-Noise Ratio.
    Formula: PSNR = 10 * log10(Max_f^2 / MSE)
    """
    if mse == 0: return float('inf')
    # PSNR measures the quality of reconstruction in decibels 
    return 10 * np.log10((max_pixel ** 2) / mse) 

def calculate_compression_ratio(m, n, k):
    """
    Calculates ratio of original elements to truncated elements.
    Original: m * n
    Truncated: k * (m + n + 1)
    """
    original_size = m * n 
    # Truncated size includes Uk (m*k), Sk (k), and VkT (k*n) 
    compressed_size = k * (m + n + 1) 
    return original_size / compressed_size 