#把一个文件夹中的所有tif文件转换为RGB格式
import rasterio
import numpy as np
import matplotlib.pyplot as plt
import os
from glob import glob

input_dir = "output_images_all/osfnet_ReARConv_add_noASPP"  # 输入tif文件夹
output_dir = "output_images_all/osfnet_ReARConv_add_noASPP_RGB"    # 输出RGB图片文件夹
os.makedirs(output_dir, exist_ok=True)

tif_files = glob(os.path.join(input_dir, "*.tif"))

for tif_path in tif_files:
    with rasterio.open(tif_path) as src:
        img = src.read()  # shape: (13, H, W)

    #print("处理文件:", tif_path, "原始shape:", img.shape)

    # 提取B4/B3/B2作为RGB
    rgb = np.stack([
        img[3],  # B4 (红)
        img[2],  # B3 (绿)
        img[1],  # B2 (蓝)
    ], axis=-1)  # shape: (H, W, 3)

    # 归一化到0-1
    rgb_min = np.nanmin(rgb)
    rgb_max = np.nanmax(rgb)
    if rgb_max > rgb_min:
        rgb_norm = (rgb - rgb_min) / (rgb_max - rgb_min)
    else:
        rgb_norm = np.zeros_like(rgb)

    # 保存RGB图片
    from PIL import Image
    base_name = os.path.splitext(os.path.basename(tif_path))[0]
    save_path = os.path.join(output_dir, f"{base_name}_rgb.png")
    Image.fromarray((rgb_norm * 255).astype(np.uint8)).save(save_path)
    #print(f"已保存: {save_path}")