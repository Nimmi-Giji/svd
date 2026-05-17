import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
from numpy.linalg import svd
from utils.metrics import calculate_mse, calculate_psnr, calculate_compression_ratio

def main():
    output_dir = 'output'
    inputs_dir = 'inputs'
    os.makedirs(output_dir, exist_ok=True)

    img_path = os.path.join(inputs_dir, 'input.jpg')
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"Error: Could not find image at {img_path}")
        return

    image_matrix = img.astype(np.float64)
    m, n = image_matrix.shape

    np.savez_compressed(f'{output_dir}/original_raw.npz', data=image_matrix)
    original_size = os.path.getsize(f'{output_dir}/original_raw.npz') / 1024

    U, S, Vt = svd(image_matrix, full_matrices=False)

    plt.figure(figsize=(8, 5))
    plt.plot(S, color='blue', linewidth=2)
    plt.title("Singular Value Decay: Energy Distribution")
    plt.xlabel("Singular Value Index")
    plt.ylabel("Magnitude")
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.savefig(f'{output_dir}/singular_value_decay.png')
    print("Energy decay graph saved to output folder.")

    ranks = [5, 10, 15, 20, 25, 40] #  adjust these ranks based on the image size and desired compression levels  - image here is 225x225
    plt.figure(figsize=(20, 6))
    
    print(f"{'Rank (k)':<10} | {'PSNR (dB)':<12} | {'File Size (KB)':<15} | {'Savings %':<10}")
    print("-" * 55)

    for i, k in enumerate(ranks):
        Uk = U[:, :k]
        Sk = S[:k]
        Vtk = Vt[:k, :]

        npz_path = f'{output_dir}/compressed_rank_{k}.npz'
        np.savez_compressed(npz_path, U=Uk.astype(np.float32), S=Sk.astype(np.float32), Vt=Vtk.astype(np.float32))
        
        comp_size = os.path.getsize(npz_path) / 1024
        savings = (1 - (comp_size / original_size)) * 100

        reconstructed = np.dot(Uk, np.dot(np.diag(Sk), Vtk))
        mse = calculate_mse(image_matrix, reconstructed)
        psnr = calculate_psnr(mse)

        save_ready = np.clip(reconstructed, 0, 255).astype(np.uint8)
        cv2.imwrite(f'{output_dir}/reconstructed_k{k}.jpg', save_ready)

        print(f"{k:<10} | {psnr:<12.2f} | {comp_size:<15.2f} | {savings:<10.1f}%")

        plt.subplot(1, len(ranks), i+1)
        plt.imshow(reconstructed, cmap='gray')
        plt.title(f"Rank {k}\nPSNR: {psnr:.1f}dB\nSize: {comp_size:.1f}KB")
        plt.axis('off')

    plt.tight_layout()
    summary_path = f'{output_dir}/compression_summary_report.png'
    plt.savefig(summary_path)
    print(f"\nSummary report saved to: {summary_path}")
    plt.show()

if __name__ == "__main__":
    main()