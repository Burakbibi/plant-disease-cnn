"""Sıfırdan eğitilen CNN. Önceden eğitilmiş ağırlık KULLANILMAZ.

Girdi: [0,1] aralığında float tensör (B,3,128,128). Kanal bazlı standardizasyon
(ortalama/std, PlantVillage eğitim kümesinden hesaplanır) modelin içindedir, böylece
kaydedilen ağırlık dosyası demo'da ek ayar gerektirmeden kullanılabilir.
Çıkış: 38 sınıf için logit. Softmax, kayıp fonksiyonunun (CrossEntropyLoss) içinde
ve tahmin anında uygulanır.
"""
import torch
from torch import nn


def conv_block(cin, cout, bn: bool):
    layers = []
    for c_in in (cin, cout):  # blok başına iki 3x3 evrişim
        layers += [nn.Conv2d(c_in, cout, 3, padding=1, bias=not bn)]
        if bn:
            layers += [nn.BatchNorm2d(cout)]
        layers += [nn.ReLU(inplace=True)]
    layers += [nn.MaxPool2d(2)]
    return nn.Sequential(*layers)


class PlantCNN(nn.Module):
    """5 evrişim bloğu: 128 -> 64 -> 32 -> 16 -> 8 -> 4, ardından global ortalama havuzlama."""

    def __init__(self, num_classes: int = 38, widths=(32, 64, 128, 192, 256), batchnorm: bool = True,
                 dropout: float = 0.4, mean=(0.5, 0.5, 0.5), std=(0.25, 0.25, 0.25)):
        super().__init__()
        self.config = dict(num_classes=num_classes, widths=list(widths), batchnorm=batchnorm, dropout=dropout,
                           mean=list(map(float, mean)), std=list(map(float, std)))
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1))
        blocks, cin = [], 3
        for w in widths:
            blocks.append(conv_block(cin, w, batchnorm))
            cin = w
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(cin, 256), nn.ReLU(inplace=True),
                                  nn.Dropout(dropout), nn.Linear(256, num_classes))
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x):
        x = (x - self.mean) / self.std
        return self.head(self.pool(self.features(x)))


def count_params(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_model(model: PlantCNN, path, classes, extra: dict | None = None):
    torch.save({"config": model.config, "state_dict": model.state_dict(), "classes": list(classes),
                **(extra or {})}, path)


def load_model(path, map_location="cpu"):
    # weights_only=True: dosyada yalnızca tensör ve basit tipler (dict/list/str/float) olmalı
    ck = torch.load(path, map_location=map_location, weights_only=True)
    cfg = dict(ck["config"])
    model = PlantCNN(**cfg)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, ck["classes"], ck
