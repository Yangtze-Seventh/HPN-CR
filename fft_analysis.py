import os
from typing import List

import numpy as np
from PIL import Image
import matplotlib
import matplotlib.pyplot as plt

# Use common Latin fonts to ensure English labels render consistently
matplotlib.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial']
matplotlib.rcParams['axes.unicode_minus'] = False
# Make plot annotations large for paper-ready figures
matplotlib.rcParams['axes.titlesize'] = 24
matplotlib.rcParams['axes.labelsize'] = 20
matplotlib.rcParams['xtick.labelsize'] = 16
matplotlib.rcParams['ytick.labelsize'] = 16
matplotlib.rcParams['legend.fontsize'] = 18


# 固定路径模式（不变）
CLOUDY_PATTERN = \
    "/remote-home/shr/HPN-CR-main/groundtruth/cloudy/ROIs1158_spring_140_p{num}_rgb.png"
CLOUDFREE_PATTERN = \
    "/remote-home/shr/HPN-CR-main/groundtruth/cloudfree/ROIs1158_spring_140_p{num}_rgb.png"

# 总输出目录（可按需修改）
OUTPUT_ROOT = "/remote-home/shr/HPN-CR-main/output_fft_analysis"


def load_image_grayscale(path: str) -> np.ndarray:
    img = Image.open(path).convert('L')
    arr = np.asarray(img, dtype=np.float32)
    if arr.max() > 0:
        arr = arr / 255.0
    return arr


def fft_magnitude(img: np.ndarray) -> np.ndarray:
    f = np.fft.fft2(img)
    fshift = np.fft.fftshift(f)
    mag = np.abs(fshift)
    return mag


def to_log_image(mag: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    log_mag = np.log1p(mag + eps)
    log_mag -= log_mag.min()
    maxv = log_mag.max()
    if maxv > 0:
        log_mag = log_mag / maxv
    img = (log_mag * 255.0).clip(0, 255).astype(np.uint8)
    return img


def save_color_image(array_uint8: np.ndarray, save_path: str, title: str = None, cmap: str = 'viridis'):
    plt.figure(figsize=(6, 6))
    plt.imshow(array_uint8, cmap=cmap)
    plt.axis('off')
    if title:
        plt.title(title, fontsize=24)
    plt.tight_layout(pad=0.4)
    plt.savefig(save_path, dpi=200)
    plt.close()


def radial_energy_profile(mag: np.ndarray) -> np.ndarray:
    h, w = mag.shape
    cy, cx = h // 2, w // 2
    y, x = np.ogrid[:h, :w]
    r = np.sqrt((y - cy) ** 2 + (x - cx) ** 2)
    r_int = r.astype(np.int32)

    energy = (mag ** 2)
    r_max = r_int.max()

    sum_energy = np.bincount(r_int.ravel(), weights=energy.ravel(), minlength=r_max + 1)
    count = np.bincount(r_int.ravel(), minlength=r_max + 1)

    count[count == 0] = 1
    profile = sum_energy / count
    return profile


def plot_radial_profiles(curve_cloudy: np.ndarray, curve_cloudfree: np.ndarray, save_path: str, r_nyquist: float):
    # 仅绘制到归一化径向频率 0..1
    n = int(r_nyquist)
    x = np.arange(n + 1) / float(r_nyquist)

    # 线性功率曲线截取到 Nyquist 半径
    c_c = curve_cloudy[:n + 1]
    c_f = curve_cloudfree[:n + 1]

    # 转换为对数功率（dB），避免对数负无穷
    eps = 1e-12
    c_c_db = 10.0 * np.log10(c_c + eps)
    c_f_db = 10.0 * np.log10(c_f + eps)

    # 自适应纵轴范围，留一定边距以完整显示
    y_min = float(min(c_c_db.min(), c_f_db.min()))
    y_max = float(max(c_c_db.max(), c_f_db.max()))
    if y_max - y_min < 1e-6:
        y_min -= 1.0
        y_max += 1.0
    margin = 0.05 * (y_max - y_min)

    # 输出正方形图像，提升论文插图版式一致性
    plt.figure(figsize=(6, 6))
    plt.plot(x, c_c_db, label='Cloudy', color='steelblue', linewidth=1.8)
    plt.plot(x, c_f_db, label='Cloud-free', color='seagreen', linewidth=1.8)
    # 用淡色填充强调两曲线差异（非第三条曲线）
    try:
        plt.fill_between(x, c_c_db, c_f_db, color='gray', alpha=0.18, linewidth=0)
    except Exception:
        pass
    plt.xlabel('Normalized Radial Frequency', fontsize=20)
    plt.ylabel('Radial Average Power Spectrum (dB)', fontsize=20)
    plt.title('Radial Frequency Energy Curves', fontsize=24)
    plt.xlim(0, 1)
    plt.ylim(y_min - margin, y_max + margin)
    plt.legend(fontsize=18)
    plt.tick_params(axis='both', which='major', labelsize=16)
    plt.grid(True, alpha=0.3)
    # 轴域设置为正方形（不仅是整张画布），确保曲线面板为 1:1
    ax = plt.gca()
    try:
        ax.set_box_aspect(1)
    except Exception:
        pass
    # 防止中文标签或标题被裁剪
    plt.subplots_adjust(bottom=0.22)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def pair_name_from_path(path: str) -> str:
    base = os.path.basename(path)
    name, _ = os.path.splitext(base)
    return name


def process_range(start: int, end: int):
    os.makedirs(OUTPUT_ROOT, exist_ok=True)

    for num in range(start, end + 1):
        cloudy_path = CLOUDY_PATTERN.format(num=num)
        cloudfree_path = CLOUDFREE_PATTERN.format(num=num)

        if not os.path.exists(cloudy_path):
            print(f'[WARN] 未找到有云图像: {cloudy_path}，跳过编号 {num}')
            continue
        if not os.path.exists(cloudfree_path):
            print(f'[WARN] 未找到无云图像: {cloudfree_path}，跳过编号 {num}')
            continue

        pair_folder_name = pair_name_from_path(cloudy_path)
        out_dir = os.path.join(OUTPUT_ROOT, pair_folder_name)
        os.makedirs(out_dir, exist_ok=True)

        try:
            img_cloudy = load_image_grayscale(cloudy_path)
            img_cloudfree = load_image_grayscale(cloudfree_path)

            if img_cloudy.shape != img_cloudfree.shape:
                print(f'[WARN] 尺寸不一致 p{num}: {img_cloudy.shape} vs {img_cloudfree.shape}，将无云图像重采样匹配。')
                cf_img = Image.open(cloudfree_path).convert('L')
                cf_img = cf_img.resize((img_cloudy.shape[1], img_cloudy.shape[0]), Image.BILINEAR)
                img_cloudfree = np.asarray(cf_img, dtype=np.float32) / 255.0

            mag_c = fft_magnitude(img_cloudy)
            mag_f = fft_magnitude(img_cloudfree)

            spec_c = to_log_image(mag_c)
            spec_f = to_log_image(mag_f)
            save_color_image(spec_c, os.path.join(out_dir, 'cloudy_spectrum.png'), title='Cloudy Spectrum', cmap='viridis')
            save_color_image(spec_f, os.path.join(out_dir, 'cloudfree_spectrum.png'), title='Cloud-free Spectrum', cmap='viridis')

            log_c = np.log1p(mag_c + 1e-8)
            log_f = np.log1p(mag_f + 1e-8)
            diff = np.abs(log_c - log_f)
            diff_img = to_log_image(diff)
            save_color_image(diff_img, os.path.join(out_dir, 'spectrum_diff.png'), title='Spectrum Difference', cmap='viridis')

            prof_c = radial_energy_profile(mag_c)
            prof_f = radial_energy_profile(mag_f)
            r_nyquist = min(mag_c.shape[0] // 2, mag_c.shape[1] // 2)
            plot_radial_profiles(prof_c, prof_f,
                                 os.path.join(out_dir, 'radial_energy_curve.png'), r_nyquist)

            print(f'[OK] 已保存 p{num} 的结果到 {out_dir}')

        except Exception as e:
            print(f'[ERROR] 处理 p{num} 失败: {e}')


if __name__ == '__main__':
    try:
        start = int(input('请输入开始编号（含）: ').strip())
        end = int(input('请输入结束编号（含）: ').strip())
        if start > end:
            start, end = end, start
        print(f'开始处理编号区间: p{start} 到 p{end}')
        process_range(start, end)
        print('全部处理完成。')
    except Exception as e:
        print(f'[ERROR] 输入有误或处理失败: {e}')