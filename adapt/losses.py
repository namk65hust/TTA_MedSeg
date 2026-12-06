import torch


def selective_entropy(seg_logits, thresh):
    """Confident-pixel (entropy < thresh) entropy minimization. Returns (loss, ratio)."""
    prob = torch.softmax(seg_logits, dim=1)
    ent = -(prob * torch.log(prob + 1e-8)).sum(dim=1)            # (B,H,W)
    mask = (ent < thresh).detach()
    ratio = mask.float().mean()
    loss = (ent * mask).sum() / (mask.sum() + 1e-8)
    return loss, ratio


def sdf_seg_corr(seg_logits, sdf):
    """Transform the SDF back to a foreground map (sigmoid(-1500*sdf)) and tie it to
    the softmax segmentation (phase-2 dual-task consistency)."""
    if seg_logits.shape[1] != 2:
        return seg_logits.new_zeros(())
    dis_to_mask = torch.sigmoid(-1500.0 * sdf)                   # (B,1,H,W)
    two = torch.cat((1 - dis_to_mask, dis_to_mask), dim=1)
    return torch.mean((two - torch.softmax(seg_logits, dim=1)) ** 2)


def view_consistency(seg_logits):
    if seg_logits.shape[0] != 6:
        return seg_logits.new_zeros(())
    p = torch.softmax(seg_logits, dim=1)                         # (6,C,H,W)
    aligned = torch.stack([
        p[0],
        torch.rot90(p[1], 3, [1, 2]),
        torch.rot90(p[2], 2, [1, 2]),
        torch.rot90(p[3], 1, [1, 2]),
        torch.flip(p[4], [2]),
        torch.flip(p[5], [1]),
    ], dim=0)                                                    # (6,C,H,W) canonical frame
    teacher = aligned.mean(dim=0, keepdim=True).detach()
    return ((aligned - teacher) ** 2).mean()
