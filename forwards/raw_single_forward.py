"""DNF forwards for single-frame packed RAW restoration."""
import torch
import torch.nn.functional as F

from utils.registry import FORWARD_REGISTRY


def _run(model, raw):
    _, prediction = model(raw)
    if prediction is None or prediction.ndim != 4 or prediction.shape[1] != 4:
        raise ValueError("DNF RAW head must return Bx4xHxW packed RAW")
    return prediction


def _mu_view(raw, scale, mu):
    raw = torch.clamp(raw / scale, 0.0, 1.0)
    return torch.log1p(mu * raw) / torch.log1p(raw.new_tensor(mu))


@FORWARD_REGISTRY.register()
def raw_single_train_forward(config, model, data):
    device = next(model.parameters()).device
    lq = data["noisy_raw"].to(device, non_blocking=True)
    gt = data["clean_raw"].to(device, non_blocking=True)
    pred = _run(model, lq)
    if pred.shape != gt.shape:
        raise ValueError("DNF output/GT shapes differ: %s vs %s" %
                         (tuple(pred.shape), tuple(gt.shape)))
    raw_cfg = config["raw"]
    loss = F.l1_loss(_mu_view(pred, raw_cfg["hdr_scale"], raw_cfg["mu"]),
                     _mu_view(gt, raw_cfg["hdr_scale"], raw_cfg["mu"]))
    return {"raw": pred}, {"raw": gt}, loss


@FORWARD_REGISTRY.register()
def raw_single_test_forward(config, model, data):
    device = next(model.parameters()).device
    lq = data["noisy_raw"].to(device, non_blocking=True)
    gt = data["clean_raw"].to(device, non_blocking=True)
    return {"raw": _run(model, lq)}, {"raw": gt}, data["img_file"], data["meta"], data["subset"]
