"""DS detector v1 (DS_PORT_PLAN_v2.md section 2): terra/s10/perception.py owl_detect (0c7f376a, not changed; same model google/owlv2-base-patch16-ensemble, same processor call, same
224 crop input) extended to (1) return the best box's width and height with its centre, and (2) score a second prompt ('a house') in the same forward pass. New file.
detect(imgs_u8, dev) -> list per image of {"door": (score, u, v, w, h), "house": (score, u, v, w, h)} in 224-crop pixels, best box per prompt, no threshold (the caller applies
DET_THR / DET_KEEP / house rules fixed on training yards). range_r2(h_crop) = fy * H_DOOR / (h_crop * 360 / 256): monocular range from the door box height (Reviewer 1 R2)."""
import numpy as np
import torch

PROMPTS = ("a front door", "a house"); H_DOOR = 2.0; _M = {}


def detect(imgs_u8, dev="cuda"):
    from transformers import Owlv2Processor, Owlv2ForObjectDetection
    if "m" not in _M:
        _M["p"] = Owlv2Processor.from_pretrained("google/owlv2-base-patch16-ensemble")
        _M["m"] = Owlv2ForObjectDetection.from_pretrained("google/owlv2-base-patch16-ensemble").to(dev).eval()
    inp = _M["p"](text=[list(PROMPTS)] * len(imgs_u8), images=list(imgs_u8), return_tensors="pt").to(dev)
    with torch.no_grad():
        out = _M["m"](**inp)
    lg = out.logits.sigmoid().cpu().numpy(); bx = out.pred_boxes.cpu().numpy()   # (N, boxes, 2) scores; (N, boxes, 4) cx cy w h normalised (square input, as s10)
    res = []
    for i in range(len(imgs_u8)):
        r = {}
        for q, name in enumerate(("door", "house")):
            j = int(lg[i, :, q].argmax()); r[name] = (float(lg[i, j, q]), *[float(v) * 224 for v in bx[i, j]])
        res.append(r)
    return res


def range_r2(h_crop, fy):
    h_cam = max(h_crop, 1e-3) * 360.0 / 256.0
    return fy * H_DOOR / h_cam
