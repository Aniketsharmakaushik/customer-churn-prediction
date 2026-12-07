import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder,OneHotEncoder,StandardScaler
from torch.utils.data import DataLoader
from src.dataset import CustomDataset
import joblib

def prepare_data(dataset_path, batch_size, device):

    df = pd.read_csv(dataset_path)
    df.drop(columns=["customerID"], inplace=True)
    df.drop_duplicates(inplace=True)

    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"],errors="coerce")
    df.dropna(inplace=True)

    X = df.drop(columns=["Churn"])
    y = df["Churn"]

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)

    num_negative = (y_train == 0).sum()
    num_positive = (y_train == 1).sum()

    pos_weight = torch.tensor([num_negative / num_positive],dtype=torch.float32,device=device)

    preprocessor = ColumnTransformer(
        [
            ("categorical",OneHotEncoder(handle_unknown="ignore",sparse_output=False),["gender","Partner","Dependents","PhoneService","MultipleLines","InternetService","OnlineSecurity","OnlineBackup","DeviceProtection","TechSupport","StreamingTV","StreamingMovies","Contract","PaperlessBilling","PaymentMethod"]),

            ("numerical",StandardScaler(),["tenure","MonthlyCharges","TotalCharges"]),
        ],
        remainder="passthrough",
    )

    X_train = preprocessor.fit_transform(X_train)
    X_test = preprocessor.transform(X_test)

    joblib.dump(preprocessor, "models/preprocessor.pkl")

    X_train = torch.tensor(X_train.astype("float32"))
    X_test = torch.tensor(X_test.astype("float32"))

    y_train = torch.tensor(y_train.astype("float32")).view(-1, 1)
    y_test = torch.tensor(y_test.astype("float32")).view(-1, 1)

    train_dataset = CustomDataset(X_train,y_train)
    test_dataset = CustomDataset(X_test,y_test)

    train_loader = DataLoader(train_dataset,batch_size=batch_size,shuffle=True)
    test_loader = DataLoader(test_dataset,batch_size=batch_size,shuffle=False)

    return (train_loader,test_loader,X_train.shape[1],
        pos_weight,
        preprocessor,
    )