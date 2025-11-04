import torch
import torch.nn.functional as F

# Dice coefficient for binary masks or single-class slices
def dice_coeff(input: torch.Tensor,
               target: torch.Tensor,
               reduce_batch_first: bool = False,
               eps: float = 1e-7) -> torch.Tensor:
    """
    Dice:
      - input, target can be [B,1,H,W] or [B,H,W] (floats in [0,1])
      - Returns mean Dice over the batch
    """
    if input.ndim == 3:
        input = input.unsqueeze(1)
    if target.ndim == 3:
        target = target.unsqueeze(1)

    assert input.shape == target.shape, "Input and target shapes must match"

    if reduce_batch_first:
        # per-sample dice, then average
        B = input.size(0)
        dices = []
        for b in range(B):
            inp = input[b].reshape(-1)
            tgt = target[b].reshape(-1)
            inter = (inp * tgt).sum()
            denom = inp.sum() + tgt.sum()
            dices.append((2.0 * inter + eps) / (denom + eps))
        return torch.stack(dices).mean()
    else:
        inp = input.reshape(input.size(0), -1)
        tgt = target.reshape(target.size(0), -1)
        inter = (inp * tgt).sum(dim=1)
        denom = inp.sum(dim=1) + tgt.sum(dim=1)
        dice = (2.0 * inter + eps) / (denom + eps)
        return dice.mean()


# Multiclass Dice: average Dice over class channels
def multiclass_dice_coeff(input_onehot: torch.Tensor,
                          target_onehot: torch.Tensor,
                          reduce_batch_first: bool = False,
                          eps: float = 1e-7) -> torch.Tensor:
    """
    multiclass Dice:
      - input_onehot, target_onehot are [B, C, H, W] with 0/1 per class.
      - Caller decides whether to include/exclude background (e.g., [:,1:])
      - Returns mean Dice over classes and batch.
    """
    assert input_onehot.ndim == 4 and target_onehot.ndim == 4, "Expect [B,C,H,W]"
    assert input_onehot.shape == target_onehot.shape, "Input and target shapes must match"
    C = input_onehot.size(1)

    dices = []
    for c in range(C):
        dices.append(
            dice_coeff(input_onehot[:, c, ...],
                       target_onehot[:, c, ...],
                       reduce_batch_first=reduce_batch_first,
                       eps=eps)
        )
    return torch.stack(dices).mean()


# Dice loss (1 - Dice)
def dice_loss(input_probs: torch.Tensor,
              target: torch.Tensor,
              multiclass: bool = False,
              eps: float = 1e-7) -> torch.Tensor:
    """
    Dice loss:
      - Binary: input_probs [B,1,H,W] in [0,1]; target [B,1,H,W] or [B,H,W] in {0,1}
      - Multiclass: input_probs [B,C,H,W] softmax probs; target labels [B,H,W] or one-hot [B,C,H,W]
      - Returns scalar loss
    """
    if not multiclass:
        if input_probs.ndim == 3:
            input_probs = input_probs.unsqueeze(1)
        if target.ndim == 3:
            target = target.unsqueeze(1)
        target = target.float()

        inp = input_probs.reshape(input_probs.size(0), -1)
        tgt = target.reshape(target.size(0), -1)
        inter = (inp * tgt).sum(dim=1)
        denom = inp.sum(dim=1) + tgt.sum(dim=1)
        dice = (2.0 * inter + eps) / (denom + eps)
        return 1.0 - dice.mean()

    else:
        # target can be labels [B,H,W] or one-hot [B,C,H,W]
        if target.ndim == 3:
            C = input_probs.size(1)
            target = F.one_hot(target.long(), C).permute(0, 3, 1, 2).float()
        else:
            target = target.float()

        C = input_probs.size(1)
        dices = []
        for c in range(C):
            p = input_probs[:, c, ...].reshape(input_probs.size(0), -1)
            t = target[:, c, ...].reshape(target.size(0), -1)
            inter = (p * t).sum(dim=1)
            denom = p.sum(dim=1) + t.sum(dim=1)
            dice_c = (2.0 * inter + eps) / (denom + eps)
            dices.append(dice_c.mean())
        dice_mean = torch.stack(dices).mean()
        return 1.0 - dice_mean
