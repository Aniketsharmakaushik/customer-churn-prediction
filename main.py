import torch
import numpy as np
import torch.nn as nn
from src.model import CustomerChurnModel
from src.preprocessing import prepare_data
from src.train import train_model
import config

torch.manual_seed(config.RANDOM_SEED)
np.random.seed(config.RANDOM_SEED)

device = config.DEVICE
print(f"Using device: {device}")
    
batch_size = config.BATCH_SIZE
learning_rate = config.LEARNING_RATE
epochs = config.EPOCHS

train_loader, test_loader, input_features, pos_weight, preprocessor = prepare_data(dataset_path=config.DATA_PATH,batch_size=batch_size,device=device,)

model = CustomerChurnModel(input_features)
model.to(device)

loss_function = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
optimiser = torch.optim.Adam(model.parameters(),lr= learning_rate)

train_loss_history, val_loss_history, accuracy_history = train_model(
    model=model,
    train_loader=train_loader,
    test_loader=test_loader,
    loss_function=loss_function,
    optimiser=optimiser,
    epochs=epochs,
    device=device,
)