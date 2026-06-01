import torch
import torch.nn as nn

class ARConv(nn.Module):
    def __init__(self, inc, outc, kernel_size=3, padding=1, stride=1, l_max=9, w_max=9, flag=False, modulation=True, pool=True):
        super(ARConv, self).__init__()
        self.lmax = l_max
        self.wmax = w_max
        self.inc = inc
        self.outc = outc
        self.kernel_size = kernel_size
        self.padding = padding
        self.stride = stride
        self.zero_padding = nn.ZeroPad2d(padding)
        self.flag = flag
        self.modulation = modulation
        self.i_list = [33, 35, 53, 37, 73, 55, 57, 75, 77]
        self.convs = nn.ModuleList(
            [
                nn.Conv2d(inc, outc, kernel_size=(i // 10, i % 10), stride=(i // 10, i % 10), padding=0)
                for i in self.i_list
            ]
        )
        self.m_conv = nn.Sequential(
            nn.Conv2d(inc, outc, kernel_size=3, padding=1, stride=stride),
            nn.LeakyReLU(),
            nn.Dropout2d(0.3),
            nn.Conv2d(outc, outc, kernel_size=3, padding=1, stride=stride),
            nn.LeakyReLU(),
            nn.Dropout2d(0.3),
            nn.Conv2d(outc, outc, kernel_size=3, padding=1, stride=stride),
            nn.Tanh()#双曲正切激活函数，-1到1之间
        )
        self.b_conv = nn.Sequential(
            nn.Conv2d(inc, outc, kernel_size=3, padding=1, stride=stride),
            nn.LeakyReLU(),
            nn.Dropout2d(0.3),
            nn.Conv2d(outc, outc, kernel_size=3, padding=1, stride=stride),
            nn.LeakyReLU(),
            nn.Dropout2d(0.3),
            nn.Conv2d(outc, outc, kernel_size=3, padding=1, stride=stride)
        )
        self.p_conv = nn.Sequential(
            nn.Conv2d(inc, inc, kernel_size=3, padding=1, stride=stride),
            nn.BatchNorm2d(inc),
            nn.LeakyReLU(),
            nn.Dropout2d(0),
            nn.Conv2d(inc, inc, kernel_size=3, padding=1, stride=stride),
            nn.BatchNorm2d(inc),
            nn.LeakyReLU(),
        )
        self.l_conv = nn.Sequential(#HWL
            nn.Conv2d(inc, 1, kernel_size=3, padding=1, stride=stride),
            nn.BatchNorm2d(1),
            nn.LeakyReLU(),
            nn.Dropout2d(0),
            nn.Conv2d(1, 1, 1),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        self.w_conv = nn.Sequential(#HWL
            nn.Conv2d(inc, 1, kernel_size=3, padding=1, stride=stride),
            nn.BatchNorm2d(1),
            nn.LeakyReLU(),
            nn.Dropout2d(0),
            nn.Conv2d(1, 1, 1),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        self.dropout1 = nn.Dropout(0.3)
        self.dropout2 = nn.Dropout2d(0.3)
        self.hook_handles = []
        self.hook_handles.append(self.m_conv[0].register_full_backward_hook(self._set_lr))
        self.hook_handles.append(self.m_conv[1].register_full_backward_hook(self._set_lr))
        self.hook_handles.append(self.b_conv[0].register_full_backward_hook(self._set_lr))
        self.hook_handles.append(self.b_conv[1].register_full_backward_hook(self._set_lr))
        self.hook_handles.append(self.p_conv[0].register_full_backward_hook(self._set_lr))
        self.hook_handles.append(self.p_conv[1].register_full_backward_hook(self._set_lr))
        self.hook_handles.append(self.l_conv[0].register_full_backward_hook(self._set_lr))
        self.hook_handles.append(self.l_conv[1].register_full_backward_hook(self._set_lr))
        self.hook_handles.append(self.w_conv[0].register_full_backward_hook(self._set_lr))
        self.hook_handles.append(self.w_conv[1].register_full_backward_hook(self._set_lr))
 
        self.reserved_NXY = nn.Parameter(torch.tensor([3, 3], dtype=torch.int32), requires_grad=False)
        
        self.pool = nn.Sequential()
        if pool:
            self.pool = nn.Sequential(
                nn.AvgPool2d(2, 2, 0)
            )
        
        self.last_valid_NX = 3#添加临时变量，保存上一次的值防止出现nan
        self.last_valid_NY = 3
        
        ###为残差做准备
        if inc != outc:
            self.res_conv = nn.Conv2d(inc, outc, kernel_size=1)
        else:
            self.res_conv = nn.Identity()
            
    @staticmethod
    def _set_lr(module, grad_input, grad_output):
        grad_input = tuple(g * 0.1 if g is not None else None for g in grad_input)
        grad_output = tuple(g * 0.1 if g is not None else None for g in grad_output)
        return grad_input
 
    def remove_hooks(self):
        for handle in self.hook_handles:
            handle.remove()  # 移除钩子函数
        self.hook_handles.clear()  # 清空句柄列表
 
    def forward(self, x, epoch, hw_range):
        assert isinstance(hw_range, list) and len(hw_range) == 2, "hw_range should be a list with 2 elements, represent the range of h w"
        scale = hw_range[1] // 9
        if scale == 0:#防止scale=0
            scale = 1
        if hw_range[0] == 1 and hw_range[1] == 3:
            scale = 1
        if torch.isnan(x).any() or torch.isinf(x).any():
            print("输入 x 存在 nan 或 inf")
            raise ValueError("输入 x 存在 nan 或 inf")
        m = self.m_conv(x)
        bias = self.b_conv(x)
        offset = self.p_conv(x)#调整x的大小
        offset = torch.clamp(offset, -5, 5)#限制范围 5.6晚改动
        #print(f"offset mean: {offset.mean().item():.4f}")#监控均值
        if torch.isnan(offset).any() or torch.isinf(offset).any():
            print("offset 存在 nan 或 inf")
            raise ValueError("offset 存在 nan 或 inf")
        l = self.l_conv(offset) * (hw_range[1] - 1) + 1#把l,w的取值范围限制在1到hw_range[1]之间
        w = self.w_conv(offset) * (hw_range[1] - 1) + 1#每个输入特征图自适应地产生一个最优的卷积核大小
        if torch.isnan(l).any() or torch.isinf(l).any():
            print("l 存在 nan 或 inf")
            raise ValueError("l 存在 nan 或 inf")
        if torch.isnan(w).any() or torch.isinf(w).any():
            print("w 存在 nan 或 inf")
            raise ValueError("w 存在 nan 或 inf")
        mean_l = l.mean(dim=0).mean(dim=1).mean(dim=1)
        mean_w = w.mean(dim=0).mean(dim=1).mean(dim=1)
        if torch.isnan(mean_l).any() or torch.isinf(mean_l).any():
            print("mean_l 存在 nan 或 inf")
            raise ValueError("mean_l 存在 nan 或 inf")
        if torch.isnan(mean_w).any() or torch.isinf(mean_w).any():
            print("mean_w 存在 nan 或 inf")
            raise ValueError("mean_w 存在 nan 或 inf")
        if epoch <= 10:#原为100
            mean_l = l.mean(dim=0).mean(dim=1).mean(dim=1)#当前 batch 下，l 特征图的全局平均值；数据类型：torch.Tensor一维浮点张量
            mean_w = w.mean(dim=0).mean(dim=1).mean(dim=1)#当前 batch 下，w 特征图的全局平均值
            
            # nan保护，使用历史有效值
            if torch.isnan(mean_l).any():
                print(f"Warning: mean_l is nan at epoch {epoch}, 使用历史有效值 {self.last_valid_NX}")
                mean_l = float(self.last_valid_NX * scale)
            else:
                mean_l = float(mean_l)            
            if torch.isnan(mean_w).any():
                print(f"Warning: mean_w is nan at epoch {epoch}, 使用历史有效值 {self.last_valid_NY}")
                mean_w = float(self.last_valid_NY * scale)
            else:
                mean_w = float(mean_w)
            N_X = int(mean_l // scale)#卷积核在空间上的尺寸
            N_Y = int(mean_w // scale)
            def phi(x):
                if x % 2 == 0:
                    x -= 1
                return x
            N_X, N_Y = phi(N_X), phi(N_Y)
            N_X, N_Y = max(N_X, 3), max(N_Y, 3)
            N_X, N_Y = min(N_X, 7), min(N_Y, 7)
             # 记录本次有效值
            self.last_valid_NX = N_X
            self.last_valid_NY = N_Y
            
            if epoch == 10:
                self.reserved_NXY = self.reserved_NXY = nn.Parameter(
                    torch.tensor([N_X, N_Y], dtype=torch.int32, device=x.device),
                    requires_grad=False
                )
        else:
            N_X = self.reserved_NXY[0]
            N_Y = self.reserved_NXY[1]

        N = N_X * N_Y
        # print(N_X, N_Y)
        l = l.repeat([1, N, 1, 1])
        w = w.repeat([1, N, 1, 1])
        offset = torch.cat((l, w), dim=1)
        dtype = offset.data.type()
        if self.padding:
            x = self.zero_padding(x)
        p = self._get_p(offset, dtype, N_X, N_Y)  # (b, 2*N, h, w)生成采样点坐标
        p = p.contiguous().permute(0, 2, 3, 1)  # (b, h, w, 2*N)调整维度F
        q_lt = p.detach().floor()
        q_rb = q_lt + 1
        q_lt = torch.cat(
            [
                torch.clamp(q_lt[..., :N], 0, x.size(2) - 1),
                torch.clamp(q_lt[..., N:], 0, x.size(3) - 1),
            ],
            dim=-1,
        ).long()
        q_rb = torch.cat(
            [
                torch.clamp(q_rb[..., :N], 0, x.size(2) - 1),
                torch.clamp(q_rb[..., N:], 0, x.size(3) - 1),
            ],
            dim=-1,
        ).long()
        q_lb = torch.cat([q_lt[..., :N], q_rb[..., N:]], dim=-1)
        q_rt = torch.cat([q_rb[..., :N], q_lt[..., N:]], dim=-1)
        # clip p
        p = torch.cat(
            [
                torch.clamp(p[..., :N], 0, x.size(2) - 1),
                torch.clamp(p[..., N:], 0, x.size(3) - 1),
            ],
            dim=-1,
        )
        # bilinear kernel (b, h, w, N)这四个变量分别是左上、右下、左下、右上的双线性插值权重，依据采样点与四邻域整数点的距离计算
        g_lt = (1 + (q_lt[..., :N].type_as(p) - p[..., :N])) * (
                1 + (q_lt[..., N:].type_as(p) - p[..., N:])
        )
        g_rb = (1 - (q_rb[..., :N].type_as(p) - p[..., :N])) * (
                1 - (q_rb[..., N:].type_as(p) - p[..., N:])
        )
        g_lb = (1 + (q_lb[..., :N].type_as(p) - p[..., :N])) * (
                1 - (q_lb[..., N:].type_as(p) - p[..., N:])
        )
        g_rt = (1 - (q_rt[..., :N].type_as(p) - p[..., :N])) * (
                1 + (q_rt[..., N:].type_as(p) - p[..., N:])
        )
        # (b, c, h, w, N)
        x_q_lt = self._get_x_q(x, q_lt, N)#提取采样点像素值
        x_q_rb = self._get_x_q(x, q_rb, N)
        x_q_lb = self._get_x_q(x, q_lb, N)
        x_q_rt = self._get_x_q(x, q_rt, N)
        # (b, c, h, w, N)
        x_offset = (
                g_lt.unsqueeze(dim=1) * x_q_lt
                + g_rb.unsqueeze(dim=1) * x_q_rb
                + g_lb.unsqueeze(dim=1) * x_q_lb
                + g_rt.unsqueeze(dim=1) * x_q_rt
        )
        x_offset = self._reshape_x_offset(x_offset, N_X, N_Y)
        x_offset = self.dropout2(x_offset)
        x_offset = self.convs[self.i_list.index(N_X * 10 + N_Y)](x_offset)#整合来自不同采样点的信息并将特征映射到期望的输出通道数，将这个高维特征 ( inc * N_X * N_Y 通道) 映射到期望的输出通道数 outc
        out = x_offset * m + bias
        #残差链接
        out = self.pool(out)#池化对齐
        res = self.res_conv(x)
        # 池化后尺寸可能变化，需对齐
        if res.shape != out.shape:
            # 只对空间尺寸做自适应插值
            res = torch.nn.functional.interpolate(res, size=out.shape[2:], mode='bilinear', align_corners=False)
        out = out + res
        return out
 
    def _get_p_n(self, N, dtype, n_x, n_y):#位置矩阵 P
        p_n_x, p_n_y = torch.meshgrid(
            torch.arange(-(n_x - 1) // 2, (n_x - 1) // 2 + 1),
            torch.arange(-(n_y - 1) // 2, (n_y - 1) // 2 + 1),
        )
        p_n = torch.cat([torch.flatten(p_n_x), torch.flatten(p_n_y)], 0)
        p_n = p_n.view(1, 2 * N, 1, 1).type(dtype)
        return p_n
 
    def _get_p_0(self, h, w, N, dtype):#对应于原Z0
        p_0_x, p_0_y = torch.meshgrid(
            torch.arange(1, h * self.stride + 1, self.stride),
            torch.arange(1, w * self.stride + 1, self.stride),
        )
        p_0_x = torch.flatten(p_0_x).view(1, 1, h, w).repeat(1, N, 1, 1)
        p_0_y = torch.flatten(p_0_y).view(1, 1, h, w).repeat(1, N, 1, 1)
        p_0 = torch.cat([p_0_x, p_0_y], 1).type(dtype)
        return p_0
 
    def _get_p(self, offset, dtype, n_x, n_y):#得到中心点坐标周围的偏移矩阵
        N, h, w = offset.size(1) // 2, offset.size(2), offset.size(3)
        L, W = offset.split([N, N], dim=1)
        L = L / n_x
        W = W / n_y
        offsett = torch.cat([L, W], dim=1)
        p_n = self._get_p_n(N, dtype, n_x, n_y)
        p_n = p_n.repeat([1, 1, h, w])
        p_0 = self._get_p_0(h, w, N, dtype)
        p = p_0 + offsett * p_n
        return p
 
    def _get_x_q(self, x, q, N):
        b, h, w, _ = q.size()
        padded_w = x.size(3)
        c = x.size(1)
        x = x.contiguous().view(b, c, -1)
        index = q[..., :N] * padded_w + q[..., N:]
        index = (
            index.contiguous()
            .unsqueeze(dim=1)
            .expand(-1, c, -1, -1, -1)
            .contiguous()
            .view(b, c, -1)
        )
        x_offset = x.gather(dim=-1, index=index).contiguous().view(b, c, h, w, N)
        return x_offset
 
    @staticmethod
    def _reshape_x_offset(x_offset, n_x, n_y):
        b, c, h, w, N = x_offset.size()
        x_offset = torch.cat([x_offset[..., s:s + n_y].contiguous().view(b, c, h, w * n_y) for s in range(0, N, n_y)],
                             dim=-1)
        x_offset = x_offset.contiguous().view(b, c, h * n_x, w * n_y)
        return x_offset