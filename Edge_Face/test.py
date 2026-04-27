#
#
# import argparse
# import logging
# import os
# import torch
# from torch import distributed
# from torch.utils.data import DataLoader
# from backbones import get_model
# from dataset import get_dataloader, get_test_dataloader
# from losses import CombinedMarginLoss
# from partial_fc_v2 import PartialFC_V2
# from utils.utils_config import get_config
# from utils.utils_logging import init_logging
# from utils.utils_distributed_sampler import setup_seed
#
#
# def init_distributed():
#     try:
#         rank = int(os.environ["RANK"])
#         local_rank = int(os.environ["LOCAL_RANK"])
#         world_size = int(os.environ["WORLD_SIZE"])
#         distributed.init_process_group("nccl")
#     except KeyError:
#         rank = 0
#         local_rank = 0
#         world_size = 1
#         distributed.init_process_group(
#             backend="nccl",
#             init_method="tcp://127.0.0.1:12584",
#             rank=rank,
#             world_size=world_size,
#         )
#     return rank, local_rank, world_size
#
#
# def evaluate_model(backbone, module_partial_fc, data_loader, device, world_size):
#     backbone.eval()
#     module_partial_fc.eval()
#     correct = 0
#     total = 0
#     with torch.no_grad():
#         for img, labels in data_loader:
#             img = img.to(device)
#             labels = labels.to(device)
#             embeddings = backbone(img)
#             # Pass labels to module_partial_fc
#             output = module_partial_fc(embeddings, labels)
#             # Debug: Log output shape
#             if isinstance(output, tuple):
#                 if world_size == 1:  # Only log for single process to avoid clutter
#                     logging.info(
#                         f"PartialFC_V2 output is tuple: {[x.shape if isinstance(x, torch.Tensor) else type(x) for x in output]}")
#                 logits = output[0]  # Assume first element is logits
#             else:
#                 if world_size == 1:
#                     logging.info(
#                         f"PartialFC_V2 output shape: {output.shape if isinstance(output, torch.Tensor) else type(output)}")
#                 # If output is a scalar loss, compute logits manually
#                 if output.dim() == 0:
#                     # Assume module_partial_fc has a weight attribute for classification
#                     weight = module_partial_fc.weight  # Shape: [num_classes, embedding_size]
#                     logits = torch.matmul(embeddings, weight.t())  # Shape: [batch_size, num_classes]
#                 else:
#                     logits = output  # Assume output is logits if not scalar
#
#             # Ensure logits has at least 2 dimensions
#             if logits.dim() == 1:
#                 logits = logits.unsqueeze(0)  # Add batch dimension if needed
#             elif logits.dim() > 2:
#                 logits = logits.squeeze()  # Remove extra dimensions if any
#
#             # Compute predictions
#             _, predicted = torch.max(logits, 1)
#             total += labels.size(0)
#             correct += (predicted == labels).sum().item()
#
#     # Aggregate results across all processes
#     correct_tensor = torch.tensor(correct).to(device)
#     total_tensor = torch.tensor(total).to(device)
#     distributed.all_reduce(correct_tensor)
#     distributed.all_reduce(total_tensor)
#
#     accuracy = correct_tensor.item() / total_tensor.item()
#     return accuracy
#
#
# def main(args):
#     # Initialize distributed training
#     rank, local_rank, world_size = init_distributed()
#
#     # Get config
#     cfg = get_config(args.config)
#
#     # Set random seed
#     setup_seed(seed=cfg.seed, cuda_deterministic=False)
#
#     # Set device
#     torch.cuda.set_device(local_rank)
#     device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
#
#     # Initialize logging
#     os.makedirs(cfg.output, exist_ok=True)
#     init_logging(rank, cfg.output)
#
#     # Load model
#     backbone = get_model(
#         cfg.network, dropout=0.0, fp16=cfg.fp16, num_features=cfg.embedding_size
#     ).to(device)
#
#     # Load saved weights
#     model_path = os.path.join(cfg.output, "backbone_final.pt")
#     if not os.path.exists(model_path):
#         model_path = os.path.join(cfg.output, "model.pt")
#     if not os.path.exists(model_path):
#         raise FileNotFoundError(f"Model weights not found in {cfg.output}")
#
#     state_dict = torch.load(model_path, map_location=device)
#     backbone.load_state_dict(state_dict)
#
#     # Wrap model with DistributedDataParallel
#     backbone = torch.nn.parallel.DistributedDataParallel(
#         module=backbone, device_ids=[local_rank], find_unused_parameters=True
#     )
#
#     # Initialize margin loss and partial FC layer
#     margin_loss = CombinedMarginLoss(
#         64,
#         cfg.margin_list[0],
#         cfg.margin_list[1],
#         cfg.margin_list[2],
#         cfg.interclass_filtering_threshold
#     )
#
#     module_partial_fc = PartialFC_V2(
#         margin_loss, cfg.embedding_size, cfg.num_classes, cfg.sample_rate, False
#     ).to(device)
#
#     # Load data (using training data initially)
#     # To use test data, replace with: get_test_dataloader(cfg.rec, cfg.batch_size, cfg.num_workers, local_rank)
#     data_loader = get_dataloader(
#         cfg.rec,
#         local_rank,
#         cfg.batch_size,
#         cfg.dali,
#         cfg.dali_aug,
#         cfg.seed,
#         cfg.num_workers
#     )
#
#     # Evaluate model
#     if rank == 0:
#         logging.info("Starting evaluation...")
#
#     accuracy = evaluate_model(backbone, module_partial_fc, data_loader, device, world_size)
#
#     if rank == 0:
#         logging.info(f"Model Accuracy: {accuracy * 100:.2f}%")
#
#     # Cleanup distributed process group
#     distributed.destroy_process_group()
#
#
# if __name__ == "__main__":
#     parser = argparse.ArgumentParser(description="Distributed ArcFace Model Testing in PyTorch")
#     parser.add_argument("config", type=str, help="Path to config file")
#     args = parser.parse_args()
#     main(args)


import argparse
import logging
import os
import torch
from torch import distributed
from torch.utils.data import DataLoader
from backbones import get_model
from dataset import get_dataloader, get_test_dataloader
from losses import CombinedMarginLoss
from partial_fc_v2 import PartialFC_V2
from utils.utils_config import get_config
from utils.utils_logging import init_logging
from utils.utils_distributed_sampler import setup_seed


def init_distributed():
    try:
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        distributed.init_process_group("nccl")
    except KeyError:
        rank = 0
        local_rank = 0
        world_size = 1
        distributed.init_process_group(
            backend="nccl",
            init_method="tcp://127.0.0.1:12584",
            rank=rank,
            world_size=world_size,
        )
    return rank, local_rank, world_size


def evaluate_model(backbone, module_partial_fc, data_loader, device, world_size):
    backbone.eval()
    module_partial_fc.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for img, labels in data_loader:
            img = img.to(device)
            labels = labels.to(device)
            embeddings = backbone(img)
            # Use module_partial_fc's loaded weights for inference
            weight = module_partial_fc.weight  # trained PFC weights
            # compute cosine logits directly
            embeddings_norm = torch.nn.functional.normalize(embeddings, dim=1)
            weight_norm = torch.nn.functional.normalize(weight, dim=1)
            logits = embeddings_norm @ weight_norm.t()

            # Compute predictions
            _, predicted = torch.max(logits, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    # Aggregate results across all processes
    correct_tensor = torch.tensor(correct).to(device)
    total_tensor = torch.tensor(total).to(device)
    distributed.all_reduce(correct_tensor)
    distributed.all_reduce(total_tensor)

    accuracy = correct_tensor.item() / total_tensor.item()
    return accuracy


def main(args):
    # Initialize distributed training
    rank, local_rank, world_size = init_distributed()

    # Get config
    cfg = get_config(args.config)

    # Set random seed
    setup_seed(seed=cfg.seed, cuda_deterministic=False)

    # Set device
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    # Initialize logging
    os.makedirs(cfg.output, exist_ok=True)
    init_logging(rank, cfg.output)

    # Load backbone model
    backbone = get_model(
        cfg.network, dropout=0.0, fp16=cfg.fp16, num_features=cfg.embedding_size
    ).to(device)

    # Load saved backbone weights
    model_path = os.path.join(cfg.output, "backbone_final.pt")
    if not os.path.exists(model_path):
        model_path = os.path.join(cfg.output, "model.pt")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model weights not found in {cfg.output}")
    backbone.load_state_dict(torch.load(model_path, map_location=device))

    # Wrap backbone with DistributedDataParallel
    backbone = torch.nn.parallel.DistributedDataParallel(
        module=backbone, device_ids=[local_rank], find_unused_parameters=True
    )

    # Initialize margin loss and PFC head
    margin_loss = CombinedMarginLoss(
        64,
        cfg.margin_list[0],
        cfg.margin_list[1],
        cfg.margin_list[2],
        cfg.interclass_filtering_threshold
    )
    module_partial_fc = PartialFC_V2(
        margin_loss, cfg.embedding_size, cfg.num_classes, cfg.sample_rate, False
    ).to(device)

    # Load trained PartialFC weights
    pfc_path = os.path.join(cfg.output, "pfc_final.pt")
    if not os.path.exists(pfc_path):
        raise FileNotFoundError(f"PFC weights not found: {pfc_path}")
    module_partial_fc.load_state_dict(torch.load(pfc_path, map_location=device))

    # Load test data
    data_loader = get_test_dataloader(
        cfg.rec,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        local_rank=local_rank
    )

    if rank == 0:
        logging.info("Starting evaluation...")

    # Evaluate accuracy using trained PFC weights
    accuracy = evaluate_model(
        backbone, module_partial_fc, data_loader, device, world_size
    )

    if rank == 0:
        logging.info(f"Model Accuracy: {accuracy * 100:.2f}%")

    # Cleanup distributed process group
    distributed.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Distributed ArcFace Model Testing in PyTorch")
    parser.add_argument("config", type=str, help="Path to config file")
    args = parser.parse_args()
    main(args)
