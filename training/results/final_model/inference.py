"""Segment one grayscale MRI image with an exported Trained model.

    model, ckpt = load_model("best.pt")
    mask = predict_mask(model, ckpt, gray_image)   # uint8 0/1, same size as the image
"""
import cv2
import numpy as np
import torch

from model_architectures import build_model


def load_model(path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = build_model(ckpt["arch"], ckpt["dropout"], pretrained=False, base=ckpt["base_channels"])
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt


@torch.no_grad()
def predict_probability(model, ckpt, gray):
    """Lesion probability of every pixel, at the size of the input image."""
    h, w = gray.shape
    x = cv2.resize(gray, (ckpt["img_w"], ckpt["img_h"]), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    x = (x - x.mean()) / (x.std() + 1e-6)
    device = next(model.parameters()).device
    prob = torch.sigmoid(model(torch.from_numpy(x)[None, None].to(device)))[0, 0].cpu().numpy()
    return cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR)


def predict_mask(model, ckpt, gray):
    return (predict_probability(model, ckpt, gray) >= ckpt["threshold"]).astype(np.uint8)
