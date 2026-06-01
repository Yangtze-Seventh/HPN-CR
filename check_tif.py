import rasterio

def check_single_tiff(tif_path, expected_channels=6):
    """
    检查单张 TIFF 文件的核心元信息：
    - Photometric
    - SamplesPerPixel
    - ExtraSamples
    - 实际通道数 vs 期望通道数

    Args:
        tif_path (str): TIFF 文件路径
        expected_channels (int): 期望的通道数
    """
    with rasterio.open(tif_path) as src:
        profile = src.profile
        tags = src.tags(ns='IMAGE_STRUCTURE')

        actual_channels = src.count
        photometric = tags.get('PHOTOMETRIC')
        extrasamples = tags.get('EXTRASAMPLES')

        print(f"✅ 文件名: {tif_path}")
        print(f"  ➜ 实际通道数 (SamplesPerPixel): {actual_channels}")
        print(f"  ➜ 期望通道数: {expected_channels}")
        print(f"  ➜ Photometric: {photometric}")
        print(f"  ➜ ExtraSamples: {extrasamples}")

        # 判断 Photometric 是否是 RGB
        if photometric == 'RGB':
            base_channels = 3
        elif photometric in ('MINISBLACK', 'MINISWHITE'):
            base_channels = 1
        else:
            base_channels = None

        if base_channels is not None:
            # 如果 Photometric 有定义，再看 ExtraSamples
            extra_count = 0
            if extrasamples:
                extra_count = len(extrasamples.split(','))

            expected_by_meta = base_channels + extra_count

            print(f"  ➜ Photometric 推断的基础通道数: {base_channels}")
            print(f"  ➜ ExtraSamples 推断的附加通道数: {extra_count}")
            print(f"  ➜ TIFF 头期望总通道数: {expected_by_meta}")

            if expected_by_meta != actual_channels:
                print(f"  ⚠️ 警告: TIFF 头定义的 Photometric + ExtraSamples 和实际通道数不一致！")
            else:
                print(f"  ✅ Photometric + ExtraSamples 与实际通道数一致。")

        else:
            print(f"  ⚠️ Photometric 未定义或为未知值，无法自动校验基础颜色通道数。")

        # 与期望的逻辑通道数对比
        if actual_channels != expected_channels:
            print(f"  ⚠️ 警告: 实际通道数 {actual_channels} 与期望 {expected_channels} 不一致！")
        else:
            print(f"  ✅ 实际通道数与期望一致。")

if __name__ == "__main__":
    # === 修改为你的单张图片路径 ===
    tif_path = r"SMILE-CR/train/L8_cloudfree/City_Scene_4_4.tif"

    check_single_tiff(tif_path, expected_channels=6)
