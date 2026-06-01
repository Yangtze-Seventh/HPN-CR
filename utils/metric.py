import math
import torch
import torch.nn.functional as F
from torch.autograd import Variable
import numpy as np
from math import exp

def gaussian(window_size, sigma):
    gauss = torch.Tensor([exp(-(x - window_size / 2) ** 2 / float(2 * sigma ** 2)) for x in range(window_size)])
    return gauss / gauss.sum()

def create_window(window_size, channel):
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = Variable(_2D_window.expand(channel, 1, window_size, window_size))
    return window

def Ssim(img1, img2):
    (_, channel, _, _) = img1.size()
    window_size = 11
    window = create_window(window_size, channel).to(img1.device)
    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel) - mu1_mu2

    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    return ssim_map.mean().item()

def Psnr(img1, img2):

    mse = torch.mean((img1 - img2) ** 2)

    if mse == 0:
        return 100
    PIXEL_MAX = 1
    return 20 * math.log10(PIXEL_MAX / math.sqrt(mse))

def Sam(img1, img2):
    B,N,_,_ = img1.shape
    x1_ = img1.reshape(B * N, -1)
    x2_ = img2.reshape(B * N, -1)

    A = torch.sum(x1_ * x2_, axis=0)/(
        torch.sqrt(torch.sum(x1_ ** 2, axis=0)) * torch.sqrt(torch.sum(x2_ ** 2, axis=0)))
    SAM = torch.acos(A) * 180 / math.pi

    return torch.mean(SAM).item()

def Mae(img1, img2):
    mae = torch.abs(img1 - img2)
    return torch.mean(mae).item()

def angle(a, b):
    vector = torch.mul(a, b)
    up = torch.sum(vector, dim=(-1, -2)) # Sum over spatial dimensions
    norm_a = torch.norm(a, dim=(-1, -2))
    norm_b = torch.norm(b, dim=(-1, -2))
    down = norm_a * norm_b
    # Add a small epsilon to avoid division by zero and acos(1.0000001) which results in NaN
    theta = torch.acos(torch.clamp(up / (down + 1e-8), -1.0, 1.0)) # 弧度制
    return theta

def ColorAngle(pred, target):
    c = pred.shape[1]
    channel_losses = [angle(pred[:, i:i+1, :, :], target[:, i:i+1, :, :]) for i in range(c)]
    color_angle_losses = torch.mean(torch.stack(channel_losses))
    return color_angle_losses.item()