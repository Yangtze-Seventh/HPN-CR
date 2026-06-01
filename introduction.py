import numpy as np
import matplotlib.pyplot as plt
import rasterio

def radial_profile(power_spectrum):
    """计算径向平均功率谱"""
    y, x = np.indices(power_spectrum.shape)
    center = np.array([power_spectrum.shape[0] // 2, power_spectrum.shape[1] // 2])
    r = np.sqrt((x - center[1]) ** 2 + (y - center[0]) ** 2)
    r = r.astype(np.int32)

    tbin = np.bincount(r.ravel(), power_spectrum.ravel())
    nr = np.bincount(r.ravel())
    radial_prof = tbin / (nr + 1e-8)
    return radial_prof

def compute_radial_power(img, rgb_idx=(3, 2, 1)):
    """计算径向平均功率谱（加 log 缩放）"""
    # 提取 RGB
    rgb = img[:, :, list(rgb_idx)]
    # 转灰度
    gray = np.mean(rgb, axis=-1)

    # 傅里叶变换
    f = np.fft.fftshift(np.fft.fft2(gray))
    power_spectrum = np.abs(f) ** 2

    # log 缩放
    power_spectrum = np.log1p(power_spectrum)

    # 径向平均
    radial = radial_profile(power_spectrum)
    return radial

def read_tiff(path):
    """读取多通道 tiff，返回 (H, W, C) 格式"""
    with rasterio.open(path) as src:
        img = src.read()  # (C, H, W)
        img = np.transpose(img, (1, 2, 0))  # -> (H, W, C)
    return img

if __name__ == "__main__":
    # 读取图片
    img_path1 = "SEN12MS-CR/test/s2_cloudy/ROIs2017_winter_108_p389.tif"
    img_path2 = "SEN12MS-CR/test/s2_cloudfree/ROIs2017_winter_108_p389.tif"
    img1 = read_tiff(img_path1)
    img2 = read_tiff(img_path2)

    # 计算径向平均功率谱
    radial1 = compute_radial_power(img1)
    radial2 = compute_radial_power(img2)

    # 横坐标归一化 [0,1]
    freqs = np.linspace(0, 1, len(radial1))

    plt.rcParams.update({
        "font.size": 16,          # 全局字体
        "axes.labelsize": 18,     # 坐标轴标签
        "axes.titlesize": 20,     # 标题
        "xtick.labelsize": 14,    # x轴刻度
        "ytick.labelsize": 14,    # y轴刻度
        "legend.fontsize": 14     # 图例
    })

    # 画图
    plt.figure(figsize=(6, 6))
    plt.plot(freqs, radial1, label="Cloudy", lw=2)
    plt.plot(freqs, radial2, label="Cloud-free", lw=2)
    plt.xlabel("Normalized Radial Frequency")
    plt.ylabel("Log Power")
    plt.title("Radial Average Power Spectrum")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig("radial_power.png", dpi=300)
    plt.show()