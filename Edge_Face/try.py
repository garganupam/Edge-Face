# # # # # from torchvision.datasets import ImageFolder
# # # # # dataset = ImageFolder('data/test')
# # # # # print("Num classes:", len(dataset.classes))
# # # # # print("Num images:", len(dataset.imgs))
# # # #
#
#
# import argparse
# import logging
# import os
# import torch
# from torch import distributed
# from utils.utils_config import get_config
# from utils.utils_logging import init_logging
# from utils.utils_distributed_sampler import setup_seed
# from backbones import get_model
# from losses import CombinedMarginLoss
# from partial_fc_v2 import PartialFC_V2
# from temp import get_test_dataloader
# import torch.nn as nn
#
#
# def init_distributed():
#     try:
#         rank = int(os.environ["RANK"])
#         local_rank = int(os.environ["LOCAL_RANK"])
#         world_size = int(os.environ["WORLD_SIZE"])
#         distributed.init_process_group(backend="nccl")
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
#
#     with torch.no_grad():
#         for img, labels in data_loader:
#             print(f"Batch images shape: {img.shape}, labels shape: {labels.shape}")  # Debug
#             img = img.to(device)
#             labels = labels.to(device)
#             # Ensure labels is at least 1D
#             if labels.dim() == 0:
#                 labels = labels.unsqueeze(0)
#                 print(f"Unsqueezed labels to shape: {labels.shape}")  # Debug
#             embeddings = backbone(img)
#             print(f"Embeddings shape: {embeddings.shape}")  # Debug
#             output = module_partial_fc(embeddings, labels)
#             print(f"PartialFC_V2 output shape: {output.shape if not isinstance(output, tuple) else output[0].shape}")  # Debug
#
#             if isinstance(output, tuple):
#                 logits = output[0]
#             else:
#                 if output.dim() == 0:
#                     print("Warning: Scalar output from PartialFC_V2, computing logits manually")  # Debug
#                     weight = module_partial_fc.weight
#                     logits = torch.matmul(embeddings, weight.t())
#                 else:
#                     logits = output
#
#             print(f"Logits shape before adjustment: {logits.shape}")  # Debug
#             if logits.dim() == 1:
#                 logits = logits.unsqueeze(0)
#             elif logits.dim() > 2:
#                 logits = logits.squeeze()
#             print(f"Logits shape after adjustment: {logits.shape}")  # Debug
#
#             _, predicted = torch.max(logits, 1)
#             total += labels.size(0)
#             correct += (predicted == labels).sum().item()
#
#     correct_tensor = torch.tensor(correct).to(device)
#     total_tensor = torch.tensor(total).to(device)
#
#     distributed.all_reduce(correct_tensor)
#     distributed.all_reduce(total_tensor)
#
#     accuracy = correct_tensor.item() / total_tensor.item()
#     return accuracy
#
#
# def main(args):
#     rank, local_rank, world_size = init_distributed()
#     cfg = get_config(args.config)
#     print(f"Configuration: batch_size={cfg.batch_size}, rec={cfg.rec}, num_classes={cfg.num_classes}, "
#           f"embedding_size={cfg.embedding_size}, output={cfg.output}")  # Debug
#     setup_seed(seed=cfg.seed, cuda_deterministic=False)
#     torch.cuda.set_device(local_rank)
#     device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
#     os.makedirs(cfg.output, exist_ok=True)
#     init_logging(rank, cfg.output)
#
#     # Load the model
#     backbone = get_model(
#         cfg.network, dropout=0.0, fp16=cfg.fp16, num_features=cfg.embedding_size
#     ).to(device)
#
#     model_path = os.path.join(cfg.output, "model_final.pt")
#     if not os.path.exists(model_path):
#         model_path = os.path.join(cfg.output, "model.pt")
#     if not os.path.exists(model_path):
#         raise FileNotFoundError(f"Model weights not found in {cfg.output}")
#
#     state_dict = torch.load(model_path, map_location=device)
#     backbone.load_state_dict(state_dict)
#
#     backbone = nn.parallel.DistributedDataParallel(
#         module=backbone, device_ids=[local_rank], find_unused_parameters=True
#     )
#
#     # Create loss function and PartialFC module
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
#     # Load the test data
#     # test_loader = get_test_dataloader(
#     #     root_dir=cfg.rec,
#     #     batch_size=cfg.batch_size,
#     #     num_workers=cfg.num_workers,
#     #     local_rank=local_rank,
#     # )
#     test_loader = get_test_dataloader(
#         root_dir=os.path.join(cfg.rec, "sa_data_test"),
#         batch_size=cfg.batch_size,
#         num_workers=cfg.num_workers,
#         local_rank=local_rank,
#     )
#
#     print(f"Test loader batch size: {test_loader.batch_size}, dataset size: {len(test_loader.dataset)}")  # Debug
#
#     if rank == 0:
#         logging.info("Starting evaluation...")
#
#     # Perform evaluation
#     accuracy = evaluate_model(backbone, module_partial_fc, test_loader, device, world_size)
#
#     if rank == 0:
#         logging.info(f"Model Accuracy: {accuracy * 100:.2f}")
#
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
import torch.nn.functional as F
from torch import distributed
from utils.utils_config import get_config
from utils.utils_logging import init_logging
from utils.utils_distributed_sampler import setup_seed
from backbones import get_model
from losses import CombinedMarginLoss
from partial_fc_v2 import PartialFC_V2
from temp import get_test_dataloader


def init_distributed():
    try:
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        distributed.init_process_group(backend="nccl")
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


def evaluate_model(backbone, W_full, data_loader, device, world_size):
    backbone.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for img, labels in data_loader:
            img = img.to(device)
            labels = labels.to(device)
            if labels.dim() == 0:
                labels = labels.unsqueeze(0)

            emb = backbone(img)
            emb = F.normalize(emb, dim=1)
            logits = emb @ W_full.t()
            _, predicted = torch.max(logits, dim=1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    # aggregate across GPUs
    correct_tensor = torch.tensor(correct, device=device)
    total_tensor = torch.tensor(total, device=device)
    distributed.all_reduce(correct_tensor)
    distributed.all_reduce(total_tensor)
    accuracy = correct_tensor.item() / total_tensor.item()
    return accuracy


def main():
    parser = argparse.ArgumentParser(description="Distributed ArcFace Evaluation")
    parser.add_argument("config", type=str, help="Path to config file")
    args = parser.parse_args()

    rank, local_rank, world_size = init_distributed()
    cfg = get_config(args.config)
    setup_seed(cfg.seed, cuda_deterministic=False)
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    os.makedirs(cfg.output, exist_ok=True)
    init_logging(rank, cfg.output)

    # Load backbone
    backbone = get_model(cfg.network, dropout=0.0, fp16=cfg.fp16,
                         num_features=cfg.embedding_size).to(device)
    backbone_path = os.path.join(cfg.output, "backbone_final.pt")
    if not os.path.exists(backbone_path):
        backbone_path = os.path.join(cfg.output, "model_final.pt")
    state_dict = torch.load(backbone_path, map_location=device)
    backbone.load_state_dict(state_dict)
    backbone = torch.nn.parallel.DistributedDataParallel(
        backbone, device_ids=[local_rank], find_unused_parameters=True)

    # Load PartialFC and its weights
    margin_loss = CombinedMarginLoss(
        64,
        cfg.margin_list[0],
        cfg.margin_list[1],
        cfg.margin_list[2],
        cfg.interclass_filtering_threshold
    )
    pfc = PartialFC_V2(margin_loss, cfg.embedding_size,
                       cfg.num_classes, cfg.sample_rate, False).to(device)
    pfc_path = os.path.join(cfg.output, "pfc_final.pt")
    if not os.path.exists(pfc_path):
        raise FileNotFoundError(f"PFC weights not found: {pfc_path}")
    pfc.load_state_dict(torch.load(pfc_path, map_location=device))
    pfc.eval()

    # Gather full class-center matrix
    local_W = pfc.weight.detach()
    all_W = [torch.zeros_like(local_W) for _ in range(world_size)]
    distributed.all_gather(all_W, local_W)
    W_full = torch.cat(all_W, dim=0)
    W_full = F.normalize(W_full, dim=1)

    # Load test data
    test_loader = get_test_dataloader(
        root_dir=os.path.join(cfg.rec, "sa_data_test"),
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        local_rank=local_rank,
    )

    if rank == 0:
        logging.info("Starting evaluation...")

    accuracy = evaluate_model(backbone, W_full, test_loader, device, world_size)
    if rank == 0:
        logging.info(f"Model Accuracy: {accuracy * 100:.2f}%")

    distributed.destroy_process_group()


if __name__ == "__main__":
    main()
