# SVD Image Compression & Analysis

This project implements **Singular Value Decomposition (SVD)** to perform low-rank approximation for image compression. It evaluates the trade-off between visual fidelity (PSNR) and storage efficiency.
[View the Report (PDF)](./docs/SVD.pdf)

## Key Features
- **Matrix Decomposition:** Truncates $U, \Sigma, V^T$ matrices to reduce data footprint.
- **Quantitative Evaluation:** Calculates Peak Signal-to-Noise Ratio (PSNR) and storage savings.
- **Binary Serialization:** Uses `float32` `.npz` compression for optimized storage.

## Performance Metrics (225x225 Image)

| Rank ($k$) | PSNR (dB) | File Size (KB) | Savings % |
| :--- | :--- | :--- | :--- |
| 5 | 26.17 | 8.71 | 79.0% |
| 10 | 29.22 | 16.91 | 59.3% |
| **15** | **30.86** | **25.11** | **39.6%** |
| 20 | 32.15 | 33.38 | 19.6% |
| 25 | 33.21 | 41.54 | 0.0% |
|40  | 36.24 | 66.14 | -59.2% |

### The "Sweet Spot" ($k=15$)
In image processing, **30 dB** is generally considered the threshold for good quality where the human eye perceives minimal distortion. At **Rank 15**, this project achieves a PSNR of **30.86 dB**, maintaining high fidelity while reducing the raw data footprint by **~40%**.

###  The Breakeven Point ($k=25$)
SVD is not always "free" compression. Because we must store the singular vectors ($U$ and $V^T$), there is a mathematical overhead.
- For a square image of size $N$, the storage cost is $k(2N + 1)$. 
- In this project, the **Breakeven Point** occurs at **Rank 25**. Beyond this rank, the cost of storing the high-precision mathematical components exceeds the cost of storing the raw pixel grid.

##  Mathematical Analysis
The project generates a **Singular Value Decay** plot. The elbow of this curve confirms that the majority of the image's energy or structural information is concentrated in the first few singular values, justifying the use of low-rank approximation.



##  Setup
1. Create a virtual environment: `python -m venv venv`
2. Activate it: `.\venv\Scripts\activate`
3. Install dependencies: `pip install numpy opencv-python matplotlib`
4. Run the script: `python main.py`