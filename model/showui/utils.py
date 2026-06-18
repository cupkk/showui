import pdb
import torch

def get_select_mask(tensor, skip_ratio=0, rand=False):
    """
    根据 UI component 编号生成 token 保留掩码。

    tensor: 一维序列，长度等于完整 token 序列长度。
        -1 表示文本 token 或非视觉 token，必须全部保留。
        0/1/2/... 表示视觉 token 所属的 UI component。
    skip_ratio: 每个 component 内跳过多少比例的视觉 token。
    rand: True 时随机保留；False 时均匀抽样保留。

    直观理解：
    同一个按钮/区域可能对应多个视觉 patch。ShowUI 不希望每层都计算所有 patch，
    而是每个 UI component 至少保留一个代表 token，从而降低视觉 token 冗余。
    """
    retain_mask = (tensor == -1).clone()
    unique_vals, counts = torch.unique(tensor, return_counts=True)

    for i, (val, count) in enumerate(zip(unique_vals, counts)):
        if val == -1:
            continue
        positions = (tensor == val).nonzero(as_tuple=True)[0]
        num_positions = len(positions)
        
        if num_positions == 1:
            retain_mask[positions] = True
        else:
            num_to_skip = int(round(num_positions * skip_ratio))
            num_to_retain = max(1, num_positions - num_to_skip)
            if rand:
                # rand means random select subset of selective tokens for layer-wise
                perm = torch.randperm(num_positions, device=tensor.device)
                positions_to_retain = positions[perm[:num_to_retain]]
            else:
                indices = torch.linspace(0, num_positions - 1, steps=num_to_retain).long()
                positions_to_retain = positions[indices]
                
            retain_mask[positions_to_retain] = True
    return retain_mask
