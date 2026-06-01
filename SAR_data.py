import rasterio
import numpy as np
import matplotlib.pyplot as plt

def analyze_image(image_path):
    # 打开图像文件
    with rasterio.open(image_path) as src:
        # 读取数据
        data = src.read()
        # 获取元数据
        meta = src.meta

        # 打印图像大小和通道数
        print(f"图像路径: {image_path}")
        print(f"图像大小: {meta['width']}x{meta['height']}")
        print(f"通道数: {meta['count']}")
        print(f"数据类型: {meta['dtype']}")

        # 计算每个通道的统计信息
        for i in range(meta['count']):
            band = data[i]
            print(f"通道 {i+1} 的统计信息:")
            print(f"  最小值: {np.min(band)}")
            print(f"  最大值: {np.max(band)}")
            print(f"  平均值: {np.mean(band)}")
            print(f"  标准差: {np.std(band)}")

        # 绘制每个通道的直方图
        plt.figure(figsize=(12, 8))
        for i in range(meta['count']):
            band = data[i]
            plt.subplot(1, meta['count'], i+1)
            plt.hist(band.ravel(), bins=50, alpha=0.75, color='blue')
            plt.title(f"通道 {i+1} 的直方图")
            plt.xlabel("像素值")
            plt.ylabel("频率")
        plt.tight_layout()
        plt.show()

#检测SAR图像
sar_image_path = '/remote-home/shr/HPN-CR-main/CRcontest/data/train/s1_VH/ROIs1158_spring_1_p268.tif'
print("检测SAR图像:")
analyze_image(sar_image_path)

sar_image_path = '/remote-home/shr/HPN-CR-main/CRcontest/data/train/s1/ROIs1158_spring_1_p268_rgb.png'
print("检测SAR图像:")
analyze_image(sar_image_path)


# 检测光学图像
optical_image_path = '/remote-home/shr/HPN-CR-main/CRcontest/outputimages_SEN12MS_RGB/HPN-CR_png5/weight_5/ROIs1158_spring_31_p31_rgb.png.png'
print("\n检测光学图像:")
analyze_image(optical_image_path)