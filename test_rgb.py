import os
import argparse
import torch
import torch.nn as nn
import numpy as np
import rasterio
import cv2
from model.hpn_ReARConv_FA_noASPP import hpn_cr_rgb

def read_tif(path):
    with rasterio.open(path, "r") as src:
        img = src.read()
    img[np.isnan(img)] = np.nanmean(img)
    return img.astype("float32")

def norm_sar(img):
    mins = [-25.0, -32.5]
    maxs = [0.0, 0.0]
    out = img.copy()
    for i in range(out.shape[0]):
        out[i] = np.clip(out[i], mins[i], maxs[i])
        out[i] = (out[i] - mins[i]) / (maxs[i] - mins[i])
    return out

def norm_opt(img):
    out = img.copy()
    for i in range(out.shape[0]):
        out[i] = np.clip(out[i], 0.0, 10000.0)
    out /= 10000.0
    return out

def ensure_same_size(opt, sar):
    _, H1, W1 = opt.shape
    _, H2, W2 = sar.shape
    H = min(H1, H2)
    W = min(W1, W2)
    if (H1, W1) != (H, W):
        top = (H1 - H) // 2
        left = (W1 - W) // 2
        opt = opt[:, top:top + H, left:left + W]
    if (H2, W2) != (H, W):
        top = (H2 - H) // 2
        left = (W2 - W) // 2
        sar = sar[:, top:top + H, left:left + W]
    return opt, sar

def pad_to_multiple(img, m=8):
    _, H, W = img.shape
    pad_h = (m - H % m) % m
    pad_w = (m - W % m) % m
    if pad_h == 0 and pad_w == 0:
        return img, (0, 0, 0, 0)
    top = pad_h // 2
    bottom = pad_h - top
    left = pad_w // 2
    right = pad_w - left
    padded = np.pad(img, ((0, 0), (top, bottom), (left, right)), mode="reflect")
    return padded, (top, bottom, left, right)

def crop_after_pad(img, pads):
    top, bottom, left, right = pads
    if top == 0 and bottom == 0 and left == 0 and right == 0:
        return img
    _, H, W = img.shape
    return img[:, top:H - bottom, left:W - right]

def select_rgb(img):
    c = img.shape[0]
    if c == 13:
        return img[[3, 2, 1], ...]
    elif c >= 3:
        return img[:3, ...]
    else:
        return img

def tone_uint8(img):
    vis = np.clip(img, 0, 1)
    vis = np.transpose(vis, (1, 2, 0))
    return (vis * 255.0).astype(np.uint8)

def test_folders_rgb(network, opt_folder, sar_folder, output_dir, device):
    os.makedirs(output_dir, exist_ok=True)
    exts = (".tif", ".tiff")
    opt_files = [f for f in os.listdir(opt_folder) if f.lower().endswith(exts)]
    sar_files = set([f for f in os.listdir(sar_folder) if f.lower().endswith(exts)])
    for fname in opt_files:
        if fname in sar_files:
            opt_path = os.path.join(opt_folder, fname)
            sar_path = os.path.join(sar_folder, fname)
            opt = read_tif(opt_path)
            sar = read_tif(sar_path)
            opt = norm_opt(opt)
            sar = norm_sar(sar)
            opt = select_rgb(opt)
            opt, sar = ensure_same_size(opt, sar)
            opt_pad, pads = pad_to_multiple(opt, m=8)
            sar_pad, _ = pad_to_multiple(sar, m=8)
            opt_t = torch.from_numpy(opt_pad).unsqueeze(0).to(device)
            sar_t = torch.from_numpy(sar_pad).unsqueeze(0).to(device)
            with torch.no_grad():
                out = network(opt_t, sar_t).clamp_(0, 1)
            out_np = out[0].detach().cpu().numpy()
            out_np = crop_after_pad(out_np, pads)
            out_u8 = tone_uint8(out_np)
            out_bgr = out_u8[:, :, ::-1]
            save_path = os.path.join(output_dir, os.path.splitext(fname)[0] + ".png")
            cv2.imwrite(save_path, out_bgr)

def main():
    weight_path = "/remote-home/shr/HPN-CR-main/backup/hpn_ReARConv_FA_noASPP_RGB/weight_3.pth"
    opt_folder = "/remote-home/shr/HPN-CR-main/SEN12MS-CR/test/s2_cloudy"
    sar_folder = "/remote-home/shr/HPN-CR-main/SEN12MS-CR/test/s1"
    output_dir = "/remote-home/shr/HPN-CR-main/web_rgb"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = hpn_cr_rgb()
    sd = torch.load(weight_path, map_location='cpu')
    from collections import OrderedDict
    if any(k.startswith('module.') for k in sd.keys()):
        nsd = OrderedDict()
        for k, v in sd.items():
            nk = k[7:] if k.startswith('module.') else k
            nsd[nk] = v
        sd = nsd
    try:
        net.load_state_dict(sd, strict=True)
    except Exception:
        net.load_state_dict(sd, strict=False)
    if torch.cuda.is_available() and torch.cuda.device_count() > 1:
        net = nn.DataParallel(net)
    net.eval()
    net.to(device)
    test_folders_rgb(net, opt_folder, sar_folder, output_dir, device)

if __name__ == '__main__':
    main()
