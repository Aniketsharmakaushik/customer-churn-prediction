import torch

DATA_PATH = "Dataset/CustomerData.csv"

MODEL_PATH = "Models/customer_churn_model.pth"
PREPROCESSOR_PATH = "Models/preprocessor.pkl"

LOSS_CURVE = "Results/loss_curve.png"
ACCURACY_CURVE = "Results/accuracy_curve.png"
CONFUSION_MATRIX = "Results/confusion_matrix.png"
ROC_CURVE = "Results/roc_curve.png"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

RANDOM_SEED = 42

BATCH_SIZE = 64
LEARNING_RATE = 0.0001
EPOCHS = 25
PATIENCE = 5

HIDDEN_LAYER_1 = 64
HIDDEN_LAYER_2 = 32

THRESHOLD = 0.5