import numpy as np
import torch
import torch.nn.functional as F
from scipy import linalg
from torchvision import models, transforms

def pixel_stats_comparison(real_images, fake_images):
    real_np = real_images.numpy().flatten()
    fake_np = fake_images.numpy().flatten()
    return {
        "real_mean": real_np.mean(),
        "real_std": real_np.std(),
        "fake_mean": fake_np.mean(),
        "fake_std": fake_np.std(),
    }

def get_inception_model(device):
    model = models.inception_v3(weights=models.Inception_V3_Weights.IMAGENET1K_V1)
    model.fc = torch.nn.Identity()
    model.eval()
    model.to(device)
    return model


def preprocess_for_inception(images):
    if images.size(1) == 1:
        images = images.repeat(1, 3, 1, 1)
    images = F.interpolate(images, size=(299, 299), mode="bilinear", align_corners=False)
    images = (images + 1) / 2
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    images = torch.stack([normalize(img) for img in images])
    return images


@torch.no_grad()
def get_activations(images, model, device, batch_size=50):
    activations = []
    for i in range(0, len(images), batch_size):
        batch = images[i:i + batch_size].to(device)
        batch = preprocess_for_inception(batch)
        feats = model(batch)
        activations.append(feats.cpu().numpy())
    return np.concatenate(activations, axis=0)


def calculate_fid(real_activations, fake_activations):
    mu1, sigma1 = real_activations.mean(axis=0), np.cov(real_activations, rowvar=False)
    mu2, sigma2 = fake_activations.mean(axis=0), np.cov(fake_activations, rowvar=False)

    diff = mu1 - mu2
    covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)

    if np.iscomplexobj(covmean):
        covmean = covmean.real

    fid = diff.dot(diff) + np.trace(sigma1 + sigma2 - 2 * covmean)
    return fid

