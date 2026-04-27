# # import torch
# # from torch.utils.data import DataLoader
# # from torchvision import transforms
# # from dataset import MXFaceDataset
# # from backbones.timmfr import get_timmfrv2  # Correct function from your file
# # import torch.nn.functional as F
# # from sklearn.metrics import accuracy_score, f1_score
# # import os
# #
# # # Device setup
# # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# #
# # # Load the model using the correct wrapper
# # def load_model(model_path):
# #     print("Loading model...")
# #     model = get_timmfrv2(model_name="edgenext_x_small", featdim=512)
# #     model.load_state_dict(torch.load(model_path, map_location=device))
# #     model.to(device)
# #     model.eval()
# #     return model
# #
# # # Dataset loader
# # def get_test_loader(batch_size=64):
# #     transform = transforms.Compose([
# #         transforms.ToPILImage(),
# #         transforms.ToTensor(),
# #         transforms.Normalize([0.5]*3, [0.5]*3)
# #     ])
# #     dataset = MXFaceDataset(root_dir='data/test', local_rank=0)
# #     return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4)
# #
# # # Evaluation
# # def evaluate(model, dataloader):
# #     y_true, y_pred = [], []
# #     with torch.no_grad():
# #         for imgs, labels in dataloader:
# #             imgs = imgs.to(device)
# #             labels = labels.to(device)
# #             logits = model(imgs)
# #             preds = torch.argmax(logits, dim=1)
# #             y_true.extend(labels.cpu().numpy())
# #             y_pred.extend(preds.cpu().numpy())
# #     acc = accuracy_score(y_true, y_pred)
# #     f1 = f1_score(y_true, y_pred, average='weighted')
# #     return acc, f1
# #
# # # Path to saved model
# # model_path = "./edgeface_xs_gamma_06/model.pt"
# #
# # # Run test
# # if __name__ == "__main__":
# #     model = load_model(model_path)
# #     test_loader = get_test_loader()
# #     accuracy, f1 = evaluate(model, test_loader)
# #     print(f"Test Accuracy: {accuracy:.4f}")
# #     print(f"F1 Score: {f1:.4f}")
# #
# import torch
# from torch.utils.data import DataLoader
# from torchvision import transforms
# from dataset import MXFaceDataset
# from backbones.timmfr import get_timmfrv2
# import torch.nn.functional as F
# from sklearn.metrics import accuracy_score, f1_score
# from importlib import import_module
# import os
#
# # Load config
# config_module = import_module("configs.edgeface_xs_gamma_06")
# config = config_module.config
#
# # Device setup
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#
# # Load the model using the correct wrapper
# # def load_model(model_path):
# #     print("Loading model...")
# #     # model = get_timmfrv2(model_name=config.network.replace("edgeface_", "").replace("_gamma_06", ""), featdim=config.embedding_size)
# #     model = get_timmfrv2(model_name=config.network, featdim=config.embedding_size)
# #     model.load_state_dict(torch.load(model_path, map_location=device))
# #     model.to(device)
# #     model.eval()
# #     return model
# def load_model(model_path):
#     print("Loading model...")
#     model = get_timmfrv2(model_name=config.network, featdim=config.embedding_size)
#     state_dict = torch.load(model_path, map_location=device)
#     model.load_state_dict(state_dict)
#     model.to(device)
#     model.eval()
#     return model
#
# # Dataset loader
# def get_test_loader(batch_size=64):
#     transform = transforms.Compose([
#         transforms.ToPILImage(),
#         transforms.ToTensor(),
#         transforms.Normalize([0.5]*3, [0.5]*3)
#     ])
#     dataset = MXFaceDataset(root_dir='data/test', local_rank=0)
#     return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=config.num_workers)
#
# # Evaluation
# def evaluate(model, dataloader):
#     y_true, y_pred = [], []
#     with torch.no_grad():
#         for imgs, labels in dataloader:
#             imgs = imgs.to(device)
#             labels = labels.to(device)
#             logits = model(imgs)
#             preds = torch.argmax(logits, dim=1)
#             y_true.extend(labels.cpu().numpy())
#             y_pred.extend(preds.cpu().numpy())
#     acc = accuracy_score(y_true, y_pred)
#     f1 = f1_score(y_true, y_pred, average='weighted')
#     return acc, f1
#
# # Path to saved model
# # Path to saved model
# # model_path = os.path.join(config.output, "model_for_test.pt")  # <-- updated to use test-specific model
# model_path = os.path.join(config.output, "model_for_test.pt")
#
# # Run test
# if __name__ == "__main__":
#     model = load_model(model_path)
#     test_loader = get_test_loader(batch_size=config.batch_size)
#     accuracy, f1 = evaluate(model, test_loader)
#     print(f"Test Accuracy: {accuracy:.4f}")
#     print(f"F1 Score: {f1:.4f}")










# updated using the grok


import torch
from torch.utils.data import DataLoader
from dataset import get_test_dataloader
from backbones import get_model
from partial_fc_v2 import PartialFC_V2
from losses import CombinedMarginLoss
from importlib import import_module
from sklearn.metrics import accuracy_score, f1_score
import os

# Load config
config_module = import_module("configs.edgeface_xs_gamma_06")
config = config_module.config

# Device setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load the model
def load_model(model_path):
    print("Loading model...")
    model = get_model(
        config.network,
        dropout=0.0,
        fp16=config.fp16,
        num_features=config.embedding_size
    ).to(device)
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    return model

# Load PartialFC_V2 for classification
def load_partial_fc():
    margin_loss = CombinedMarginLoss(
        64,
        config.margin_list[0],
        config.margin_list[1],
        config.margin_list[2],
        config.interclass_filtering_threshold
    )
    partial_fc = PartialFC_V2(
        margin_loss,
        config.embedding_size,
        config.num_classes,
        config.sample_rate,
        False
    ).to(device)
    # Note: If PartialFC_V2 state dict is saved separately, load it here
    partial_fc.eval()
    return partial_fc

# Dataset loader
def get_test_loader(batch_size=config.batch_size):
    return get_test_dataloader(
        root_dir=os.path.join(config.rec, "test"),
        batch_size=batch_size,
        num_workers=config.num_workers,
        local_rank=0
    )

# Evaluation
def evaluate(model, partial_fc, dataloader):
    y_true, y_pred = [], []
    with torch.no_grad():
        for imgs, labels in dataloader:
            imgs = imgs.to(device)
            labels = labels.to(device)
            embeddings = model(imgs)
            logits = partial_fc(embeddings, labels)  # Compute logits
            preds = torch.argmax(logits, dim=1)
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average='weighted')
    return acc, f1

# Path to saved model
model_path = os.path.join(config.output, "model_for_test.pt")

# Run test
if __name__ == "__main__":
    model = load_model(model_path)
    partial_fc = load_partial_fc()
    test_loader = get_test_loader(batch_size=config.batch_size)
    accuracy, f1 = evaluate(model, partial_fc, test_loader)
    print(f"Test Accuracy: {accuracy:.4f}")
    print(f"F1 Score: {f1:.4f}")





