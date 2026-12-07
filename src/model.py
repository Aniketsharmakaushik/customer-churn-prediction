import torch.nn as nn
import config

class CustomerChurnModel(nn.Module):

    def __init__(self, num_features):
        super().__init__()

        self.layers = nn.Sequential(

            nn.Linear(num_features, config.HIDDEN_LAYER_1),
            nn.BatchNorm1d(config.HIDDEN_LAYER_1),
            nn.ELU(),

            nn.Linear(config.HIDDEN_LAYER_1, config.HIDDEN_LAYER_2),
            nn.ELU(),

            nn.Linear(config.HIDDEN_LAYER_2, 1)

        )

    def forward(self, x):
        return self.layers(x)