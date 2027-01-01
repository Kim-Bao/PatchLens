"""DINOv2 ViT-S/14 inference and cosine nearest-neighbour scoring."""
from pathlib import Path

import timm
import torch
import torch.nn.functional as F
from torchvision.transforms import Compose, Resize, ToTensor, Normalize, InterpolationMode


class Encoder:
    def __init__(self, device, weights=None, size=224):
        if size < 28 or size % 14:
            raise ValueError('size must be a multiple of 14 and >= 28')
        self.device = device
        self.side = size // 14
        cache = Path(torch.hub.get_dir()) / 'checkpoints/dinov2_vits14_pretrain.pth'
        path = Path(weights) if weights else cache
        local = weights is not None or cache.is_file()
        self.source = 'official-pth' if local else 'timm-lvd142m'
        self.net = timm.create_model('vit_small_patch14_dinov2.lvd142m',
                                     pretrained=not local, dynamic_img_size=True)
        if local:
            state = torch.load(path, map_location='cpu', weights_only=True)
            state.pop('mask_token', None)  # not used for unmasked inference
            self.net.load_state_dict(state, strict=True)
        self.net.to(device).eval()
        self.transform = Compose([Resize((size, size), InterpolationMode.BICUBIC),
                                  ToTensor(), Normalize((.485, .456, .406), (.229, .224, .225))])

    @torch.inference_mode()
    def __call__(self, images):
        batch = torch.stack([self.transform(im) for im in images]).to(self.device)
        tokens = F.normalize(self.net.forward_features(batch).float(), dim=-1)
        assert tokens.size(1) == 1 + self.side**2
        return tokens[:, 0], tokens[:, 1:]


def distance(query, bank, chunk=512):
    """Nearest cosine distance. Bound both axes of the similarity matrix."""
    if not bank.numel() or chunk < 1:
        raise ValueError('empty bank or invalid chunk')
    scores = []
    for q in query.split(chunk):
        best = q.new_full((len(q),), -1)
        for b in bank.split(8192):
            best = torch.maximum(best, (q @ b.T).amax(1))
        scores.append((1-best).clamp(0, 2))
    return torch.cat(scores)


def score(features, bank, k):
    cls, patches = features
    global_score = distance(cls, bank[0])
    local = distance(patches.flatten(0, 1), bank[1]).view(patches.shape[:2])
    return global_score, local.topk(k, dim=1).values.mean(1), local
