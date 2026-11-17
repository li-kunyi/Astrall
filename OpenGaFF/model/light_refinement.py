import torch
from torch import nn


class LightRefinement(nn.Module):
    embedding_dim = 64

    def __init__(self, num_cameras):
        super().__init__()
        self.light_embedding = nn.Embedding(num_cameras, self.embedding_dim)
        nn.init.zeros_(self.light_embedding.weight)
        self.cnn = nn.Sequential(
            nn.Conv2d(3 + self.embedding_dim, 16, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 16, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 3, kernel_size=3, padding=1),
        )
        nn.init.zeros_(self.cnn[-1].weight)
        nn.init.zeros_(self.cnn[-1].bias)

    def forward(self, rendered_image, camera_index):
        height, width = rendered_image.shape[-2:]
        embedding = self.light_embedding.weight[camera_index]
        embedding_map = embedding[:, None, None].expand(-1, height, width)
        cnn_input = torch.cat((rendered_image, embedding_map), dim=0).unsqueeze(0)
        residual = self.cnn(cnn_input).squeeze(0)
        return torch.clamp(rendered_image + residual, 0.0, 1.0)
