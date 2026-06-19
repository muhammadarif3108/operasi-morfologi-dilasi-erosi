import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

# ================================================================
#  BAGIAN 1 : FUNGSI-FUNGSI DASAR
# ================================================================

def load_grayscale(path):
    """
    Membaca file citra dan mengonversinya ke grayscale.
    Return: array 2D (tinggi x lebar) dengan nilai 0-255
    """
    img = Image.open(path).convert('L')
    return np.array(img, dtype=np.uint8)


def thresholding_manual(gray, threshold=127):
    """
    Mengubah citra grayscale menjadi citra biner.
    - Piksel >= threshold -> 255 (putih / background)
    - Piksel < threshold  -> 0   (hitam / foreground / objek)
    """
    rows, cols = gray.shape
    biner = np.zeros((rows, cols), dtype=np.uint8)
    for i in range(rows):
        for j in range(cols):
            biner[i][j] = 255 if gray[i][j] >= threshold else 0
    return biner


# ================================================================
#  BAGIAN 2 : STRUCTURING ELEMENT (KERNEL)
# ================================================================

def buat_kernel(bentuk='kotak', ukuran=5):
    """
    Membuat structuring element (SE) secara manual.
    Bentuk yang didukung:
      - 'kotak'  : seluruh elemen bernilai 1
      - 'silang' : hanya baris & kolom tengah bernilai 1
      - 'elips'  : elemen di dalam elips bernilai 1
    """
    k = np.zeros((ukuran, ukuran), dtype=np.uint8)
    mid = ukuran // 2

    if bentuk == 'kotak':
        k = np.ones((ukuran, ukuran), dtype=np.uint8)

    elif bentuk == 'silang':
        for i in range(ukuran):
            k[mid][i] = 1   # baris tengah
            k[i][mid] = 1   # kolom tengah

    elif bentuk == 'elips':
        for i in range(ukuran):
            for j in range(ukuran):
                if ((i - mid)**2 / (mid + 0.5)**2 +
                    (j - mid)**2 / (mid + 0.5)**2) <= 1:
                    k[i][j] = 1

    return k


# ================================================================
#  BAGIAN 3 : OPERASI MORFOLOGI
# ================================================================

def erosi_manual(biner, kernel):
    """
    EROSI (Erosion) untuk Foreground Hitam (0)
    -------------------------------------------------
    Aturan : piksel output = 0 (hitam) hanya jika
             SEMUA piksel di bawah kernel == 0
    Efek   : objek hitam mengecil, noise hitam kecil hilang
    """
    rows, cols = biner.shape
    kh, kw = kernel.shape
    pad_h = kh // 2
    pad_w = kw // 2
    hasil = np.full((rows, cols), 255, dtype=np.uint8)

    for i in range(pad_h, rows - pad_h):
        for j in range(pad_w, cols - pad_w):
            cocok = True
            for ki in range(kh):
                for kj in range(kw):
                    if kernel[ki][kj] == 1:
                        ni = i + ki - pad_h
                        nj = j + kj - pad_w
                        if biner[ni][nj] != 0:
                            cocok = False
                            break
                if not cocok:
                    break
            hasil[i][j] = 0 if cocok else 255

    return hasil


def dilasi_manual(biner, kernel):
    """
    DILASI (Dilation) untuk Foreground Hitam (0)
    -------------------------------------------------
    Aturan : piksel output = 0 (hitam) jika
             MINIMAL SATU piksel di bawah kernel == 0
    Efek   : objek hitam membesar, celah hitam kecil tertutup
    """
    rows, cols = biner.shape
    kh, kw = kernel.shape
    pad_h = kh // 2
    pad_w = kw // 2
    hasil = np.full((rows, cols), 255, dtype=np.uint8)

    for i in range(pad_h, rows - pad_h):
        for j in range(pad_w, cols - pad_w):
            ada = False
            for ki in range(kh):
                for kj in range(kw):
                    if kernel[ki][kj] == 1:
                        ni = i + ki - pad_h
                        nj = j + kj - pad_w
                        if biner[ni][nj] == 0:
                            ada = True
                            break
                if ada:
                    break
            hasil[i][j] = 0 if ada else 255

    return hasil


# ================================================================
#  BAGIAN 4 : ANALISIS PIKSEL
# ================================================================

def hitung_piksel_objek(biner):
    """Menghitung jumlah piksel hitam (objek/foreground) secara manual"""
    count = 0
    for i in range(biner.shape[0]):
        for j in range(biner.shape[1]):
            if biner[i][j] == 0:
                count += 1
    return count


# ================================================================
#  BAGIAN 5 : VISUALISASI HASIL
# ================================================================

def tampilkan_hasil(gray, biner, hasil_erosi, hasil_dilasi,
                    bentuk_se, ukuran_se, output_path):
    """Membuat plot perbandingan dan menyimpannya sebagai gambar"""

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    data_plot = [
        (gray,         'Citra Grayscale (Original)'),
        (biner,        f'Citra Biner (Thresholded)\nSE: {bentuk_se} {ukuran_se}x{ukuran_se}'),
        (hasil_erosi,  f'Hasil Erosi\nSE: {bentuk_se} {ukuran_se}x{ukuran_se}'),
        (hasil_dilasi, f'Hasil Dilasi\nSE: {bentuk_se} {ukuran_se}x{ukuran_se}'),
    ]

    for ax, (img_arr, judul) in zip(axes.ravel(), data_plot):
        ax.imshow(img_arr, cmap='gray')
        ax.set_title(judul, fontsize=11)
        ax.axis('off')

    plt.suptitle('Perbandingan Citra Grayscale, Citra Biner, Erosi, & Dilasi',
                 fontsize=14, fontweight='bold', y=0.96)
    plt.tight_layout()
    plt.subplots_adjust(top=0.88, hspace=0.25, wspace=0.15)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.show()


def cetak_tabel_analisis(p_ori, p_erosi, p_dilasi, kernel):
    """Mencetak tabel analisis perbandingan piksel ke console"""
    print("\n" + "=" * 55)
    print("          ANALISIS PERBANDINGAN PIKSEL")
    print("=" * 55)
    print(f"  {'Citra':<12} {'Piksel':>10}   {'Perubahan':>20}")
    print("-" * 55)
    print(f"  {'Original':<12} {p_ori:>10,}   {'(referensi)':>20}")
    print(f"  {'Erosi':<12} {p_erosi:>10,}   "
          f"{'turun ' + f'{p_ori - p_erosi:,}':>10} "
          f"({-(p_ori - p_erosi) / p_ori * 100:+.2f}%)")
    print(f"  {'Dilasi':<12} {p_dilasi:>10,}   "
          f"{'naik ' + f'{p_dilasi - p_ori:,}':>10} "
          f"({(p_dilasi - p_ori) / p_ori * 100:+.2f}%)")
    print("=" * 55)
    print("\n  Kernel (Structuring Element) yang digunakan:")
    print(kernel)


# ================================================================
#  BAGIAN 6 : PROGRAM UTAMA
# ================================================================

def main():
    # --- Konfigurasi ---
    PATH_GAMBAR = 'dataset/Rabbit_WBC_compilation_I.png'
    THRESHOLD   = 127
    UKURAN_SE   = 3             # ukuran structuring element (ganjil)
    BENTUK_SE   = 'kotak'       # 'kotak' | 'silang' | 'elips'
    OUTPUT_PATH = 'output/hasil_morfologi.png'

    print("=" * 55)
    print("  PROGRAM MORFOLOGI CITRA - EROSI & DILASI")
    print("=" * 55)

    # Langkah 1 : Load citra grayscale
    print("\n[Langkah 1] Membaca citra grayscale...")
    gray = load_grayscale(PATH_GAMBAR)
    print(f"            File   : {PATH_GAMBAR}")
    print(f"            Ukuran : {gray.shape[1]} x {gray.shape[0]} piksel")

    # Langkah 2 : Thresholding -> citra biner
    print(f"\n[Langkah 2] Thresholding manual (threshold = {THRESHOLD})...")
    biner = thresholding_manual(gray, threshold=THRESHOLD)
    print(f"            Piksel >= {THRESHOLD} -> 255 (background / putih)")
    print(f"            Piksel < {THRESHOLD}  -> 0   (objek/foreground / hitam)")

    # Langkah 3 : Buat structuring element (kernel)
    print(f"\n[Langkah 3] Membuat kernel '{BENTUK_SE}' {UKURAN_SE}x{UKURAN_SE}...")
    kernel = buat_kernel(bentuk=BENTUK_SE, ukuran=UKURAN_SE)
    print("            Kernel:")
    for row in kernel:
        print("            ", row)

    # Langkah 4 : Proses erosi
    print("\n[Langkah 4] Menjalankan EROSI manual...")
    hasil_erosi = erosi_manual(biner, kernel)
    print("            Selesai.")

    # Langkah 5 : Proses dilasi
    print("\n[Langkah 5] Menjalankan DILASI manual...")
    hasil_dilasi = dilasi_manual(biner, kernel)
    print("            Selesai.")

    # Langkah 6 : Visualisasi & simpan hasil
    print(f"\n[Langkah 6] Menampilkan dan menyimpan visualisasi...")
    tampilkan_hasil(gray, biner, hasil_erosi, hasil_dilasi,
                    BENTUK_SE, UKURAN_SE, OUTPUT_PATH)
    print(f"            Tersimpan -> {OUTPUT_PATH}")

    print("\n[SELESAI] Program selesai.\n")


if __name__ == '__main__':
    main()