import rasterio
import numpy as np
import matplotlib.pyplot as plt

img_path = "SEN12MS-CR/test/s1/ROIs2017_winter_108_p147.tif"
with rasterio.open(img_path) as src:
    img_np = src.read(2)  # 读取第一个通道（波段）

# 归一化到0-255
img_min, img_max = np.nanmin(img_np), np.nanmax(img_np)
if img_max > img_min:
    img_np = (img_np - img_min) / (img_max - img_min) * 255
else:
    img_np = np.zeros_like(img_np)
img_np = img_np.astype(np.uint8)

plt.imshow(img_np, cmap='viridis')
plt.axis('off')
plt.show()
plt.imsave("show_tmp.png", img_np, cmap='viridis')