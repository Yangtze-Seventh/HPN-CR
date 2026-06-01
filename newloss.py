#变动权重
import torch
import torch.nn as nn
import pytorch_msssim
import math

class sl1_ssim_loss(nn.Module):
    def __init__(self):
        super(sl1_ssim_loss, self).__init__()
        self.smooth_l1_loss = nn.SmoothL1Loss(reduction='mean')#取绝对误差，求平均值
        self.ssim_loss = pytorch_msssim.MS_SSIM(data_range=1, channel=13)
    def forward(self, loc_pred, loc_target):
        l1_loss = self.smooth_l1_loss(loc_pred, loc_target).reshape([-1, 1])
        ssim_loss = 1 - self.ssim_loss(loc_pred, loc_target)
        return 0.2 * l1_loss + 0.8 * ssim_loss

class sl1_ssim_sam_loss(nn.Module):
    def __init__(self, weights=None):
        super(sl1_ssim_sam_loss, self).__init__()
        self.smooth_l1_loss = nn.SmoothL1Loss(reduction='mean')
        self.ssim_loss = pytorch_msssim.MS_SSIM(data_range=1, channel=13)
        self.sam_loss = SAMLoss()
        self.color_loss = ColorAngleLoss()
        self.weights = weights if weights is not None else {'l1': 0.2, 'ssim': 0.8, 'sam': 0.005, 'color': 0.0}
    def set_weights(self, weights):
        self.weights = weights
        
    def forward(self, loc_pred, loc_target):
        l1_loss = self.smooth_l1_loss(loc_pred, loc_target).reshape([-1, 1])
        ssim_loss = 1 - self.ssim_loss(loc_pred, loc_target)
        sam_loss  = self.sam_loss(loc_pred, loc_target)
        color_loss = self.color_loss(loc_pred, loc_target)
        total = (
            self.weights['l1'] * l1_loss +
            self.weights['ssim'] * ssim_loss +
            self.weights['sam'] * sam_loss +
            self.weights['color'] * color_loss
        )
        return total

class LossScheduler:
    def __init__(self, strategy='three_phase'):
        self.strategy = strategy
        self.fixed_weights = {'l1': 0.2, 'ssim': 0.8, 'sam': 0.005}

    def get_weights(self, epoch):
        if self.strategy == 'three_phase':
            if epoch < 5:
                color = 0.0
            elif epoch < 10:
                color = 0.05
            else:
                color = 0.1
            weights = self.fixed_weights.copy()
            weights['color'] = color
            return weights
        else:
            raise NotImplementedError("Unknown strategy.")


def _sam(x1, x2):

    B,N,_,_ = x1.shape #B（批次大小） N（通道数） H W
    x1_ = x1.reshape(B * N, -1)
    x2_ = x2.reshape(B * N, -1)

    A = torch.sum(x1_ * x2_, axis=1)/(
        torch.sqrt(torch.sum(x1_ ** 2, axis=1)) * torch.sqrt(torch.sum(x2_ ** 2, axis=1)))
    SAM = torch.acos(A) * 180 / math.pi #计算余弦相似度，得到光谱角距离

    return torch.mean(SAM)

class SAMLoss(nn.Module):

    def __init__(self):
        super(SAMLoss, self).__init__()

    def forward(self, pred, target):
        return _sam(pred, target)
    
    
    
#------------color angle loss---------------
def angle(a, b):
    vector = torch.mul(a, b)
    up = torch.sum(vector)
    norm_a = torch.norm(a)
    norm_b = torch.norm(b)
    down = norm_a * norm_b
    theta = torch.acos(up / down)  # 弧度制
    return theta

class ColorAngleLoss (nn.Module):
    def __init__(self, loss_weight=1.0, reduction='mean'):
        super(ColorAngleLoss, self).__init__ ( )
        self.loss_weight = loss_weight
        self.reduction = reduction
    def forward(self, pred, target):
        # If = get_if_tensor(pred, target)
        c = pred.shape[1]
        channel_losses = [angle(pred[:, i, :, :], target[:, i, :, :]) for i in range(c)]
        color_angle_losses = torch.mean(torch.stack(channel_losses))

        if self.loss_weight is not None:
            color_angle_losses = color_angle_losses * self.loss_weight
        if self.reduction == 'mean':
            color_angle_losses = color_angle_losses.mean ( )
        elif self.reduction == 'sum':
            color_angle_losses = color_angle_losses.sum ( )

        return color_angle_losses