import torch
import torch.nn.init


# 按调用者给定的 shape、设备和 dtype 分配可求梯度的张量，再用均值 0、标准差参数 std 的截断正态初始化。
# 调用方可以把它同时用于前向误差和反向梯度对照。随机种子由调用方安排。
# 模型/内核测试可用返回叶子张量比较前向与梯度；这里只初始化真实 tensor，设备可由调用者选择，未建立模型替身。
def norm_tensor(shape, device, dtype, std=0.02):
    t = torch.empty(shape, device=device, dtype=dtype, requires_grad=True)
    torch.nn.init.trunc_normal_(t, mean=0.0, std=std)
    return t
