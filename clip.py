import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50


class ImageEncoder(nn.Module):
    def __init__(self, embed_dim=512):
        super().__init__()
        base = resnet50(weights=None)
        modules = list(base.children())[:-1]
        self.backbone = nn.Sequential(*modules)
        self.proj = nn.Linear(base.fc.in_features, embed_dim)

    def forward(self, x):
        x = self.backbone(x)
        x = torch.flatten(x, 1)
        x = self.proj(x)
        x = F.normalize(x, dim=-1)
        return x


class TextEncoder(nn.Module):
    def __init__(self, vocab_size=5000, embed_dim=512, n_heads=8, n_layers=6):
        super().__init__()
        self.token_embed = nn.Embedding(vocab_size, embed_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=n_heads
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=n_layers
        )
        self.proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, tokens):
        x = self.token_embed(tokens)
        x = self.transformer(x)
        x = x.mean(dim=0)
        x = self.proj(x)
        x = F.normalize(x, dim=-1)
        return x


class CLIP(nn.Module):
    def __init__(self, vocab_size=5000, embed_dim=512):
        super().__init__()
        self.image_encoder = ImageEncoder(embed_dim)
        self.text_encoder = TextEncoder(vocab_size, embed_dim)
        self.temperature = nn.Parameter(torch.ones([]) * 0.07)

    def forward(self, images, tokens):
        img_embeds = self.image_encoder(images)
        text_embeds = self.text_encoder(tokens)

        logits = img_embeds @ text_embeds.T / self.temperature.exp()

        labels = torch.arange(len(images))
        loss_i = F.cross_entropy(logits, labels)
        loss_t = F.cross_entropy(logits.T, labels)
        loss = (loss_i + loss_t) / 2
        return loss, logits
