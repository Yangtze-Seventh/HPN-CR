#读取单张训练集或者测试集的多光谱tif文件
import rasterio
import numpy as np
import matplotlib.pyplot as plt

img_path = "/remote-home/shr/HPN-CR-main/output_images_all/hpn_ReARConv_FA_noASPP/ROIs1158_spring_106_p807.tif.tif"

with rasterio.open(img_path) as src:
    # 读取所有13个通道，shape为(13, H, W)
    img = src.read()

# 检查shape
print("原始shape:", img.shape)  # (13, H, W)

# 选择常用的B4/B3/B2作为RGB（假设B4=4，B3=3，B2=2，实际根据数据顺序调整）
# 注意rasterio读取的波段索引从1开始，numpy索引从0开始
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

plt.imshow(rgb_norm)
plt.title("多光谱伪彩色合成（B4/B3/B2）")
plt.axis('off')
plt.show()
plt.imsave("show_multispectral_rgb_output.png", (rgb_norm * 255).astype(np.uint8))