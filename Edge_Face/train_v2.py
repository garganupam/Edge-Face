# # # # import argparse
# # # # import logging
# # # # import os
# # # # from datetime import datetime
# # # #
# # # # import numpy as np
# # # # import torch
# # # # from backbones import get_model
# # # # from dataset import get_dataloader
# # # # from losses import CombinedMarginLoss
# # # # from lr_scheduler import PolynomialLRWarmup
# # # # from partial_fc_v2 import PartialFC_V2
# # # # from torch import distributed
# # # # from torch.utils.data import DataLoader
# # # # from torch.utils.tensorboard import SummaryWriter
# # # # from utils.utils_callbacks import CallBackLogging, CallBackVerification
# # # # from utils.utils_config import get_config
# # # # from utils.utils_distributed_sampler import setup_seed
# # # # from utils.utils_logging import AverageMeter, init_logging
# # # # from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import fp16_compress_hook
# # # # import os
# # # # import sys
# # # #
# # # # assert torch.__version__ >= "1.12.0", "In order to enjoy the features of the new torch, \
# # # # we have upgraded the torch to 1.12.0. torch before than 1.12.0 may not work in the future."
# # # #
# # # # try:
# # # #     rank = int(os.environ["RANK"])
# # # #     local_rank = int(os.environ["LOCAL_RANK"])
# # # #     world_size = int(os.environ["WORLD_SIZE"])
# # # #     distributed.init_process_group("nccl")
# # # # except KeyError:
# # # #     rank = 0
# # # #     local_rank = 0
# # # #     world_size = 1
# # # #     distributed.init_process_group(
# # # #         backend="nccl",
# # # #         init_method="tcp://127.0.0.1:12584",
# # # #         rank=rank,
# # # #         world_size=world_size,
# # # #     )
# # # #
# # # #
# # # # def main(args):
# # # #
# # # #     # get config
# # # #     cfg = get_config(args.config)
# # # #     # global control random seed
# # # #     setup_seed(seed=cfg.seed, cuda_deterministic=False)
# # # #
# # # #     torch.cuda.set_device(local_rank)
# # # #
# # # #     os.makedirs(cfg.output, exist_ok=True)
# # # #     init_logging(rank, cfg.output)
# # # #
# # # #     summary_writer = (
# # # #         SummaryWriter(log_dir=os.path.join(cfg.output, "tensorboard"))
# # # #         if rank == 0
# # # #         else None
# # # #     )
# # # #
# # # #     wandb_logger = None
# # # #     if cfg.using_wandb:
# # # #         import wandb
# # # #         # Sign in to wandb
# # # #         try:
# # # #             wandb.login(key=cfg.wandb_key)
# # # #         except Exception as e:
# # # #             print("WandB Key must be provided in config file (base.py).")
# # # #             print(f"Config Error: {e}")
# # # #         # Initialize wandb
# # # #         run_name = datetime.now().strftime("%y%m%d_%H%M") + f"_GPU{rank}"
# # # #         run_name = run_name if cfg.suffix_run_name is None else run_name + f"_{cfg.suffix_run_name}"
# # # #         try:
# # # #             wandb_logger = wandb.init(
# # # #                 entity = cfg.wandb_entity,
# # # #                 project = cfg.wandb_project,
# # # #                 sync_tensorboard = True,
# # # #                 resume=cfg.wandb_resume,
# # # #                 name = run_name,
# # # #                 notes = cfg.notes) if rank == 0 or cfg.wandb_log_all else None
# # # #             if wandb_logger:
# # # #                 wandb_logger.config.update(cfg)
# # # #         except Exception as e:
# # # #             print("WandB Data (Entity and Project name) must be provided in config file (base.py).")
# # # #             print(f"Config Error: {e}")
# # # #     train_loader = get_dataloader(
# # # #         cfg.rec,
# # # #         local_rank,
# # # #         cfg.batch_size,
# # # #         cfg.dali,
# # # #         cfg.dali_aug,
# # # #         cfg.seed,
# # # #         cfg.num_workers
# # # #     )
# # # #     # train_loader = get_dataloader(
# # # #     #     config=config,
# # # #     #     batch_size=config.batch_size,
# # # #     #     num_workers=config.num_workers,
# # # #     #     idx_path=config.idx if hasattr(config, 'idx') else '',
# # # #     #     local_rank=local_rank,
# # # #     #     dali=config.dali,
# # # #     #     dali_aug=config.dali_aug,
# # # #     #     seed=config.seed if hasattr(config, 'seed') else 2048,
# # # #     # )
# # # #
# # # #     backbone = get_model(
# # # #         cfg.network, dropout=0.0, fp16=cfg.fp16, num_features=cfg.embedding_size).cuda()
# # # #
# # # #     backbone = torch.nn.parallel.DistributedDataParallel(
# # # #         module=backbone, broadcast_buffers=False, device_ids=[local_rank], bucket_cap_mb=16,
# # # #         find_unused_parameters=True)
# # # #     backbone.register_comm_hook(None, fp16_compress_hook)
# # # #
# # # #     backbone.train()
# # # #     # FIXME using gradient checkpoint if there are some unused parameters will cause error
# # # #     backbone._set_static_graph()
# # # #
# # # #     margin_loss = CombinedMarginLoss(
# # # #         64,
# # # #         cfg.margin_list[0],
# # # #         cfg.margin_list[1],
# # # #         cfg.margin_list[2],
# # # #         cfg.interclass_filtering_threshold
# # # #     )
# # # #
# # # #     if cfg.optimizer == "sgd":
# # # #         module_partial_fc = PartialFC_V2(
# # # #             margin_loss, cfg.embedding_size, cfg.num_classes,
# # # #             cfg.sample_rate, False)
# # # #         module_partial_fc.train().cuda()
# # # #         # TODO the params of partial fc must be last in the params list
# # # #         opt = torch.optim.SGD(
# # # #             params=[{"params": backbone.parameters()}, {"params": module_partial_fc.parameters()}],
# # # #             lr=cfg.lr, momentum=0.9, weight_decay=cfg.weight_decay)
# # # #
# # # #     elif cfg.optimizer == "adamw":
# # # #         module_partial_fc = PartialFC_V2(
# # # #             margin_loss, cfg.embedding_size, cfg.num_classes,
# # # #             cfg.sample_rate, False)
# # # #         module_partial_fc.train().cuda()
# # # #         opt = torch.optim.AdamW(
# # # #             params=[{"params": backbone.parameters()}, {"params": module_partial_fc.parameters()}],
# # # #             lr=cfg.lr, weight_decay=cfg.weight_decay)
# # # #     else:
# # # #         raise
# # # #
# # # #     cfg.total_batch_size = cfg.batch_size * world_size
# # # #     cfg.warmup_step = cfg.num_image // cfg.total_batch_size * cfg.warmup_epoch
# # # #     cfg.total_step = cfg.num_image // cfg.total_batch_size * cfg.num_epoch
# # # #
# # # #     lr_scheduler = PolynomialLRWarmup(
# # # #         optimizer=opt,
# # # #         warmup_iters=cfg.warmup_step,
# # # #         total_iters=cfg.total_step)
# # # #
# # # #     start_epoch = 0
# # # #     global_step = 0
# # # #     if cfg.resume:
# # # #         dict_checkpoint = torch.load(os.path.join(cfg.output, f"checkpoint_gpu_{rank}.pt"))
# # # #         start_epoch = dict_checkpoint["epoch"]
# # # #         global_step = dict_checkpoint["global_step"]
# # # #         backbone.module.load_state_dict(dict_checkpoint["state_dict_backbone"])
# # # #         module_partial_fc.load_state_dict(dict_checkpoint["state_dict_softmax_fc"])
# # # #         opt.load_state_dict(dict_checkpoint["state_optimizer"])
# # # #         lr_scheduler.load_state_dict(dict_checkpoint["state_lr_scheduler"])
# # # #         del dict_checkpoint
# # # #
# # # #     for key, value in cfg.items():
# # # #         num_space = 25 - len(key)
# # # #         logging.info(": " + key + " " * num_space + str(value))
# # # #
# # # #     callback_verification = CallBackVerification(
# # # #         val_targets=cfg.val_targets, rec_prefix=cfg.rec,
# # # #         summary_writer=summary_writer, wandb_logger = wandb_logger
# # # #     )
# # # #
# # # #
# # # #     callback_logging = CallBackLogging(
# # # #         frequent=cfg.frequent,
# # # #         total_step=cfg.total_step,
# # # #         batch_size=cfg.batch_size,
# # # #         start_step = global_step,
# # # #         writer=summary_writer
# # # #     )
# # # #
# # # #     loss_am = AverageMeter()
# # # #     # amp = torch.cuda.amp.grad_scaler.GradScaler(growth_interval=100)
# # # #     amp = torch.amp.GradScaler(growth_interval=100)
# # # #
# # # #     for epoch in range(start_epoch, cfg.num_epoch):
# # # #
# # # #         if isinstance(train_loader, DataLoader):
# # # #             train_loader.sampler.set_epoch(epoch)
# # # #         for _, (img, local_labels) in enumerate(train_loader):
# # # #             global_step += 1
# # # #             local_embeddings = backbone(img)
# # # #             loss: torch.Tensor = module_partial_fc(local_embeddings, local_labels)
# # # #
# # # #             if cfg.fp16:
# # # #                 amp.scale(loss).backward()
# # # #                 if global_step % cfg.gradient_acc == 0:
# # # #                     amp.unscale_(opt)
# # # #                     torch.nn.utils.clip_grad_norm_(backbone.parameters(), 5)
# # # #                     amp.step(opt)
# # # #                     amp.update()
# # # #                     opt.zero_grad()
# # # #             else:
# # # #                 loss.backward()
# # # #                 if global_step % cfg.gradient_acc == 0:
# # # #                     torch.nn.utils.clip_grad_norm_(backbone.parameters(), 5)
# # # #                     opt.step()
# # # #                     opt.zero_grad()
# # # #             lr_scheduler.step()
# # # #
# # # #             with torch.no_grad():
# # # #                 if wandb_logger:
# # # #                     wandb_logger.log({
# # # #                         'Loss/Step Loss': loss.item(),
# # # #                         'Loss/Train Loss': loss_am.avg,
# # # #                         'Process/Step': global_step,
# # # #                         'Process/Epoch': epoch
# # # #                     })
# # # #
# # # #                 loss_am.update(loss.item(), 1)
# # # #                 callback_logging(global_step, loss_am, epoch, cfg.fp16, lr_scheduler.get_last_lr()[0], amp)
# # # #
# # # #                 if global_step % cfg.verbose == 0 and global_step > 0:
# # # #                     callback_verification(global_step, backbone)
# # # #
# # # #         if cfg.save_all_states:
# # # #             checkpoint = {
# # # #                 "epoch": epoch + 1,
# # # #                 "global_step": global_step,
# # # #                 "state_dict_backbone": backbone.module.state_dict(),
# # # #                 "state_dict_softmax_fc": module_partial_fc.state_dict(),
# # # #                 "state_optimizer": opt.state_dict(),
# # # #                 "state_lr_scheduler": lr_scheduler.state_dict()
# # # #             }
# # # #             torch.save(checkpoint, os.path.join(cfg.output, f"checkpoint_gpu_{rank}.pt"))
# # # #
# # # #         if rank == 0:
# # # #             path_module = os.path.join(cfg.output, "model.pt")
# # # #             torch.save(backbone.module.state_dict(), path_module)
# # # #             torch.save(backbone.module.state_dict(), os.path.join(cfg.output, "model_for_test.pt"))
# # # #
# # # #             if wandb_logger and cfg.save_artifacts:
# # # #                 artifact_name = f"{run_name}_E{epoch}"
# # # #                 model = wandb.Artifact(artifact_name, type='model')
# # # #                 model.add_file(path_module)
# # # #                 wandb_logger.log_artifact(model)
# # # #
# # # #
# # # #         if cfg.dali:
# # # #             train_loader.reset()
# # # #
# # # #
# # # #
# # # #     if rank == 0:
# # # #         path_module = os.path.join(cfg.output, "model.pt")
# # # #         torch.save(backbone.module.state_dict(), path_module)
# # # #
# # # #         if wandb_logger and cfg.save_artifacts:
# # # #             artifact_name = f"{run_name}_Final"
# # # #             model = wandb.Artifact(artifact_name, type='model')
# # # #             model.add_file(path_module)
# # # #             wandb_logger.log_artifact(model)
# # # #
# # # #
# # # #
# # # #
# # # # if __name__ == "__main__":
# # # #     torch.backends.cudnn.benchmark = True
# # # #     parser = argparse.ArgumentParser(
# # # #         description="Distributed Arcface Training in Pytorch")
# # # #     parser.add_argument("config", type=str, help="py config file")
# # # #     main(parser.parse_args())
# # # #     torch.distributed.destroy_process_group()
# # # import argparse
# # # import logging
# # # import os
# # # from datetime import datetime
# # #
# # # import numpy as np
# # # import torch
# # # from backbones import get_model
# # # from dataset import get_dataloader
# # # from losses import CombinedMarginLoss
# # # from lr_scheduler import PolynomialLRWarmup
# # # from partial_fc_v2 import PartialFC_V2
# # # from torch import distributed
# # # from torch.utils.data import DataLoader
# # # from torch.utils.tensorboard import SummaryWriter
# # # from utils.utils_callbacks import CallBackLogging, CallBackVerification
# # # from utils.utils_config import get_config
# # # from utils.utils_distributed_sampler import setup_seed
# # # from utils.utils_logging import AverageMeter, init_logging
# # # from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import fp16_compress_hook
# # # import os
# # # import sys
# # #
# # # assert torch.__version__ >= "1.12.0", "Torch version must be >= 1.12.0."
# # #
# # # try:
# # #     rank = int(os.environ["RANK"])
# # #     local_rank = int(os.environ["LOCAL_RANK"])
# # #     world_size = int(os.environ["WORLD_SIZE"])
# # #     distributed.init_process_group("nccl")
# # # except KeyError:
# # #     rank = 0
# # #     local_rank = 0
# # #     world_size = 1
# # #     distributed.init_process_group(
# # #         backend="nccl",
# # #         init_method="tcp://127.0.0.1:12584",
# # #         rank=rank,
# # #         world_size=world_size,
# # #     )
# # #
# # # def main(args):
# # #     # Get config
# # #     cfg = get_config(args.config)
# # #     setup_seed(seed=cfg.seed, cuda_deterministic=False)
# # #
# # #     torch.cuda.set_device(local_rank)
# # #     os.makedirs(cfg.output, exist_ok=True)
# # #     init_logging(rank, cfg.output)
# # #
# # #     summary_writer = (
# # #         SummaryWriter(log_dir=os.path.join(cfg.output, "tensorboard"))
# # #         if rank == 0
# # #         else None
# # #     )
# # #
# # #     train_loader = get_dataloader(
# # #         cfg.rec,
# # #         local_rank,
# # #         cfg.batch_size,
# # #         cfg.dali,
# # #         cfg.dali_aug,
# # #         cfg.seed,
# # #         cfg.num_workers
# # #     )
# # #
# # #     backbone = get_model(
# # #         cfg.network, dropout=0.0, fp16=cfg.fp16, num_features=cfg.embedding_size).cuda()
# # #
# # #     backbone = torch.nn.parallel.DistributedDataParallel(
# # #         module=backbone, broadcast_buffers=False, device_ids=[local_rank], bucket_cap_mb=16)
# # #
# # #     margin_loss = CombinedMarginLoss(
# # #         64,
# # #         cfg.margin_list[0],
# # #         cfg.margin_list[1],
# # #         cfg.margin_list[2],
# # #         cfg.interclass_filtering_threshold
# # #     )
# # #
# # #     if cfg.optimizer == "adamw":
# # #         module_partial_fc = PartialFC_V2(
# # #             margin_loss, cfg.embedding_size, cfg.num_classes,
# # #             cfg.sample_rate, False)
# # #         module_partial_fc.train().cuda()
# # #         opt = torch.optim.AdamW(
# # #             params=[{"params": backbone.parameters()}, {"params": module_partial_fc.parameters()}],
# # #             lr=cfg.lr, weight_decay=cfg.weight_decay)
# # #     else:
# # #         raise ValueError("Unsupported optimizer")
# # #
# # #     cfg.total_batch_size = cfg.batch_size * world_size
# # #     cfg.warmup_step = cfg.num_image // cfg.total_batch_size * cfg.warmup_epoch
# # #     cfg.total_step = cfg.num_image // cfg.total_batch_size * cfg.num_epoch
# # #
# # #     lr_scheduler = PolynomialLRWarmup(
# # #         optimizer=opt,
# # #         warmup_iters=cfg.warmup_step,
# # #         total_iters=cfg.total_step)
# # #
# # #     start_epoch = 0
# # #     global_step = 0
# # #
# # #     for epoch in range(start_epoch, cfg.num_epoch):
# # #         train_loader.sampler.set_epoch(epoch)
# # #
# # #         for step, (img, local_labels) in enumerate(train_loader):
# # #             img = img.cuda(local_rank, non_blocking=True)
# # #             local_labels = local_labels.cuda(local_rank, non_blocking=True)
# # #
# # #             local_embeddings = backbone(img)
# # #             loss = module_partial_fc(local_embeddings, local_labels)
# # #
# # #             loss.backward()
# # #             opt.step()
# # #             opt.zero_grad()
# # #             lr_scheduler.step()
# # #
# # #             logging.info(f"Epoch [{epoch}/{cfg.num_epoch}], Step [{step}], Loss: {loss.item():.4f}")
# # #
# # #         if rank == 0:
# # #             path_module = os.path.join(cfg.output, f"model_epoch_{epoch}.pt")
# # #             torch.save(backbone.module.state_dict(), path_module)
# # #
# # #     if rank == 0:
# # #         path_module = os.path.join(cfg.output, "model_final.pt")
# # #         torch.save(backbone.module.state_dict(), path_module)
# # #
# # #     torch.distributed.destroy_process_group()
# # #
# # # if __name__ == "__main__":
# # #     torch.backends.cudnn.benchmark = True
# # #     parser = argparse.ArgumentParser(description="Distributed Arcface Training in Pytorch")
# # #     parser.add_argument("config", type=str, help="Path to config file")
# # #     main(parser.parse_args())
# # #
# # #
# # #
# # # # import argparse
# # # # import logging
# # # # import os
# # # # from datetime import datetime
# # # #
# # # # import numpy as np
# # # # import torch
# # # # from backbones import get_model
# # # # from dataset import get_dataloader
# # # # from losses import CombinedMarginLoss
# # # # from lr_scheduler import PolynomialLRWarmup
# # # # from partial_fc_v2 import PartialFC_V2
# # # # from torch import distributed
# # # # from torch.utils.data import DataLoader
# # # # from torch.utils.tensorboard import SummaryWriter
# # # # from utils.utils_callbacks import CallBackLogging, CallBackVerification
# # # # from utils.utils_config import get_config
# # # # from utils.utils_distributed_sampler import setup_seed
# # # # from utils.utils_logging import AverageMeter, init_logging
# # # # from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import fp16_compress_hook
# # # #
# # # # assert torch.__version__ >= "1.12.0", "In order to enjoy the features of the new torch, we have upgraded torch to 1.12.0. Older versions may not work."
# # # #
# # # # # Distributed initialization
# # # # try:
# # # #     rank = int(os.environ["RANK"])
# # # #     local_rank = int(os.environ["LOCAL_RANK"])
# # # #     world_size = int(os.environ["WORLD_SIZE"])
# # # #     distributed.init_process_group("nccl")
# # # # except KeyError:
# # # #     rank = 0
# # # #     local_rank = 0
# # # #     world_size = 1
# # # #     distributed.init_process_group(
# # # #         backend="nccl",
# # # #         init_method="tcp://127.0.0.1:12584",
# # # #         rank=rank,
# # # #         world_size=world_size,
# # # #     )
# # # #
# # # # # Custom hyperparameters
# # # # lr_decay = 0.99
# # # # loss_epsilon = 1e-6
# # # #
# # # # def main(args):
# # # #     # Load config and set seed
# # # #     cfg = get_config(args.config)
# # # #     setup_seed(seed=cfg.seed, cuda_deterministic=False)
# # # #
# # # #     # Set device
# # # #     torch.cuda.set_device(local_rank)
# # # #
# # # #     # Prepare output and logging
# # # #     os.makedirs(cfg.output, exist_ok=True)
# # # #     init_logging(rank, cfg.output)
# # # #
# # # #     summary_writer = (
# # # #         SummaryWriter(log_dir=os.path.join(cfg.output, "tensorboard")) if rank == 0 else None
# # # #     )
# # # #
# # # #     # Optionally initialize wandb
# # # #     wandb_logger = None
# # # #     if cfg.using_wandb:
# # # #         import wandb
# # # #         try:
# # # #             wandb.login(key=cfg.wandb_key)
# # # #         except Exception as e:
# # # #             print("WandB Key must be provided in config file.")
# # # #             print(f"Config Error: {e}")
# # # #         run_name = datetime.now().strftime("%y%m%d_%H%M") + (
# # # #             f"_{cfg.suffix_run_name}" if cfg.suffix_run_name else ""
# # # #         )
# # # #         if rank == 0 or cfg.wandb_log_all:
# # # #             try:
# # # #                 wandb_logger = wandb.init(
# # # #                     entity=cfg.wandb_entity,
# # # #                     project=cfg.wandb_project,
# # # #                     sync_tensorboard=True,
# # # #                     resume=cfg.wandb_resume,
# # # #                     name=run_name,
# # # #                     notes=cfg.notes,
# # # #                 )
# # # #                 wandb_logger.config.update(cfg)
# # # #             except Exception as e:
# # # #                 print("WandB Data (Entity, Project) must be provided in config file.")
# # # #                 print(f"Config Error: {e}")
# # # #
# # # #     # Dataloader
# # # #     train_loader = get_dataloader(
# # # #         cfg.rec,
# # # #         local_rank,
# # # #         cfg.batch_size,
# # # #         cfg.dali,
# # # #         cfg.dali_aug,
# # # #         cfg.seed,
# # # #         cfg.num_workers,
# # # #     )
# # # #
# # # #     # Model setup
# # # #     backbone = get_model(
# # # #         cfg.network,
# # # #         dropout=0.0,
# # # #         fp16=cfg.fp16,
# # # #         num_features=cfg.embedding_size,
# # # #     ).cuda()
# # # #     backbone = torch.nn.parallel.DistributedDataParallel(
# # # #         module=backbone,
# # # #         broadcast_buffers=False,
# # # #         device_ids=[local_rank],
# # # #         bucket_cap_mb=16,
# # # #         find_unused_parameters=True,
# # # #     )
# # # #     backbone.register_comm_hook(None, fp16_compress_hook)
# # # #     backbone.train()
# # # #     backbone._set_static_graph()
# # # #
# # # #     # Loss and Partial FC
# # # #     margin_loss = CombinedMarginLoss(
# # # #         64,
# # # #         cfg.margin_list[0],
# # # #         cfg.margin_list[1],
# # # #         cfg.margin_list[2],
# # # #         cfg.interclass_filtering_threshold,
# # # #     )
# # # #     module_partial_fc = (
# # # #         PartialFC_V2(
# # # #             margin_loss,
# # # #             cfg.embedding_size,
# # # #             cfg.num_classes,
# # # #             cfg.sample_rate,
# # # #             False,
# # # #         )
# # # #         .train()
# # # #         .cuda()
# # # #     )
# # # #
# # # #     # Optimizer with decay
# # # #     initial_lr = cfg.lr * lr_decay
# # # #     if cfg.optimizer.lower() == "sgd":
# # # #         opt = torch.optim.SGD(
# # # #             params=[
# # # #                 {"params": backbone.parameters()},
# # # #                 {"params": module_partial_fc.parameters()},
# # # #             ],
# # # #             lr=initial_lr,
# # # #             momentum=0.9,
# # # #             weight_decay=cfg.weight_decay,
# # # #         )
# # # #     elif cfg.optimizer.lower() == "adamw":
# # # #         opt = torch.optim.AdamW(
# # # #             params=[
# # # #                 {"params": backbone.parameters()},
# # # #                 {"params": module_partial_fc.parameters()},
# # # #             ],
# # # #             lr=initial_lr,
# # # #             weight_decay=cfg.weight_decay,
# # # #         )
# # # #     else:
# # # #         raise ValueError(f"Unsupported optimizer: {cfg.optimizer}")
# # # #
# # # #     # LR scheduler
# # # #     cfg.total_batch_size = cfg.batch_size * world_size
# # # #     cfg.warmup_step = cfg.num_image // cfg.total_batch_size * cfg.warmup_epoch
# # # #     cfg.total_step = cfg.num_image // cfg.total_batch_size * cfg.num_epoch
# # # #     lr_scheduler = PolynomialLRWarmup(
# # # #         optimizer=opt,
# # # #         warmup_iters=cfg.warmup_step,
# # # #         total_iters=cfg.total_step,
# # # #     )
# # # #
# # # #     # Resume from checkpoint if needed
# # # #     start_epoch = 0
# # # #     global_step = 0
# # # #     if cfg.resume:
# # # #         ckpt = torch.load(os.path.join(cfg.output, f"checkpoint_gpu_{rank}.pt"))
# # # #         start_epoch = ckpt["epoch"]
# # # #         global_step = ckpt["global_step"]
# # # #         backbone.module.load_state_dict(ckpt["state_dict_backbone"])
# # # #         module_partial_fc.load_state_dict(ckpt["state_dict_softmax_fc"])
# # # #         opt.load_state_dict(ckpt["state_optimizer"])
# # # #         lr_scheduler.load_state_dict(ckpt["state_lr_scheduler"])
# # # #         del ckpt
# # # #
# # # #     # Log config values
# # # #     for key, value in cfg.items():
# # # #         logging.info(f"{key}: {value}")
# # # #
# # # #     # Callbacks
# # # #     callback_verification = CallBackVerification(
# # # #         val_targets=cfg.val_targets,
# # # #         rec_prefix=cfg.rec,
# # # #         summary_writer=summary_writer,
# # # #         wandb_logger=wandb_logger,
# # # #     )
# # # #     callback_logging = CallBackLogging(
# # # #         frequent=cfg.frequent,
# # # #         total_step=cfg.total_step,
# # # #         batch_size=cfg.batch_size,
# # # #         start_step=global_step,
# # # #         writer=summary_writer,
# # # #     )
# # # #
# # # #     # Meters and scaler
# # # #     loss_am = AverageMeter()
# # # #     scaler = torch.cuda.amp.GradScaler(growth_interval=100)
# # # #
# # # #     # Training loop
# # # #     for epoch in range(start_epoch, cfg.num_epoch):
# # # #         if isinstance(train_loader, DataLoader):
# # # #             train_loader.sampler.set_epoch(epoch)
# # # #
# # # #         for _, (img, local_labels) in enumerate(train_loader):
# # # #             global_step += 1
# # # #             img = img.cuda(non_blocking=True)
# # # #             local_labels = local_labels.cuda(non_blocking=True)
# # # #
# # # #             local_embeddings = backbone(img)
# # # #             loss = module_partial_fc(local_embeddings, local_labels) + loss_epsilon
# # # #
# # # #             if cfg.fp16:
# # # #                 scaler.scale(loss).backward()
# # # #                 if global_step % cfg.gradient_acc == 0:
# # # #                     scaler.unscale_(opt)
# # # #                     torch.nn.utils.clip_grad_norm_(backbone.parameters(), 2)
# # # #                     scaler.step(opt)
# # # #                     scaler.update()
# # # #                     opt.zero_grad()
# # # #             else:
# # # #                 loss.backward()
# # # #                 if global_step % cfg.gradient_acc == 0:
# # # #                     torch.nn.utils.clip_grad_norm_(backbone.parameters(), 2)
# # # #                     opt.step()
# # # #                     opt.zero_grad()
# # # #
# # # #             lr_scheduler.step()
# # # #             loss_am.update(loss.item(), 1)
# # # #
# # # #             if wandb_logger:
# # # #                 wandb_logger.log({
# # # #                     'Loss/Step Loss': loss.item(),
# # # #                     'Loss/Train Loss': loss_am.avg,
# # # #                     'Process/Step': global_step,
# # # #                     'Process/Epoch': epoch,
# # # #                 })
# # # #
# # # #             callback_logging(
# # # #                 global_step,
# # # #                 loss_am,
# # # #                 epoch,
# # # #                 cfg.fp16,
# # # #                 lr_scheduler.get_last_lr()[0],
# # # #                 scaler,
# # # #             )
# # # #             if global_step % cfg.verbose == 0 and global_step > 0:
# # # #                 callback_verification(global_step, backbone)
# # # #
# # # #         # Save intermediate checkpoints
# # # #         if cfg.save_all_states:
# # # #             ckpt = {
# # # #                 'epoch': epoch + 1,
# # # #                 'global_step': global_step,
# # # #                 'state_dict_backbone': backbone.module.state_dict(),
# # # #                 'state_dict_softmax_fc': module_partial_fc.state_dict(),
# # # #                 'state_optimizer': opt.state_dict(),
# # # #                 'state_lr_scheduler': lr_scheduler.state_dict(),
# # # #             }
# # # #             torch.save(ckpt, os.path.join(cfg.output, f"checkpoint_gpu_{rank}.pt"))
# # # #
# # # #         # Save main model every epoch
# # # #         if rank == 0:
# # # #             path_module = os.path.join(cfg.output, "model.pt")
# # # #             torch.save(backbone.module.state_dict(), path_module)
# # # #             torch.save(
# # # #                 backbone.module.state_dict(),
# # # #                 os.path.join(cfg.output, "model_for_test.pt"),
# # # #             )
# # # #             if wandb_logger and cfg.save_artifacts:
# # # #                 artifact = wandb.Artifact(f"{run_name}_E{epoch}", type="model")
# # # #                 artifact.add_file(path_module)
# # # #                 wandb_logger.log_artifact(artifact)
# # # #
# # # #         if cfg.dali:
# # # #             train_loader.reset()
# # # #
# # # #     # Final model save
# # # #     if rank == 0:
# # # #         path_module = os.path.join(cfg.output, "model.pt")
# # # #         torch.save(backbone.module.state_dict(), path_module)
# # # #         if wandb_logger and cfg.save_artifacts:
# # # #             artifact = wandb.Artifact(f"{run_name}_Final", type="model")
# # # #             artifact.add_file(path_module)
# # # #             wandb_logger.log_artifact(artifact)
# # # #
# # # # if __name__ == "__main__":
# # # #     torch.backends.cudnn.benchmark = True
# # # #     parser = argparse.ArgumentParser(
# # # #         description="Distributed Arcface Training in Pytorch"
# # # #     )
# # # #     parser.add_argument("config", type=str, help="py config file")
# # # #     main(parser.parse_args())
# #
# #
# # import argparse
# # import logging
# # import os
# # from datetime import datetime
# #
# # import numpy as np
# # import torch
# # from backbones import get_model
# # from dataset import get_dataloader
# # from losses import CombinedMarginLoss
# # from lr_scheduler import PolynomialLRWarmup
# # from partial_fc_v2 import PartialFC_V2
# # from torch import distributed
# # from torch.utils.data import DataLoader
# # from torch.utils.tensorboard import SummaryWriter
# # from utils.utils_callbacks import CallBackLogging, CallBackVerification
# # from utils.utils_config import get_config
# # from utils.utils_distributed_sampler import setup_seed
# # from utils.utils_logging import AverageMeter, init_logging
# # from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import fp16_compress_hook
# # import os
# # import sys
# #
# # assert torch.__version__ >= "1.12.0", "Torch version must be >= 1.12.0."
# #
# # try:
# #     rank = int(os.environ["RANK"])
# #     local_rank = int(os.environ["LOCAL_RANK"])
# #     world_size = int(os.environ["WORLD_SIZE"])
# #     distributed.init_process_group("nccl")
# # except KeyError:
# #     rank = 0
# #     local_rank = 0
# #     world_size = 1
# #     distributed.init_process_group(
# #         backend="nccl",
# #         init_method="tcp://127.0.0.1:12584",
# #         rank=rank,
# #         world_size=world_size,
# #     )
# #
# # def main(args):
# #     # Get config
# #     cfg = get_config(args.config)
# #     setup_seed(seed=cfg.seed, cuda_deterministic=False)
# #
# #     torch.cuda.set_device(local_rank)
# #     os.makedirs(cfg.output, exist_ok=True)
# #     init_logging(rank, cfg.output)
# #
# #     summary_writer = (
# #         SummaryWriter(log_dir=os.path.join(cfg.output, "tensorboard"))
# #         if rank == 0
# #         else None
# #     )
# #
# #     train_loader = get_dataloader(
# #         cfg.rec,
# #         local_rank,
# #         cfg.batch_size,
# #         cfg.dali,
# #         cfg.dali_aug,
# #         cfg.seed,
# #         cfg.num_workers
# #     )
# #
# #     backbone = get_model(
# #         cfg.network, dropout=0.0, fp16=cfg.fp16, num_features=cfg.embedding_size).cuda()
# #
# #     backbone = torch.nn.parallel.DistributedDataParallel(
# #         module=backbone, broadcast_buffers=False, device_ids=[local_rank], bucket_cap_mb=16)
# #
# #     margin_loss = CombinedMarginLoss(
# #         64,
# #         cfg.margin_list[0],
# #         cfg.margin_list[1],
# #         cfg.margin_list[2],
# #         cfg.interclass_filtering_threshold
# #     )
# #
# #     if cfg.optimizer == "adamw":
# #         module_partial_fc = PartialFC_V2(
# #             margin_loss, cfg.embedding_size, cfg.num_classes,
# #             cfg.sample_rate, False)
# #         module_partial_fc.train().cuda()
# #         opt = torch.optim.AdamW(
# #             params=[{"params": backbone.parameters()}, {"params": module_partial_fc.parameters()}],
# #             lr=cfg.lr, weight_decay=cfg.weight_decay)
# #     else:
# #         raise ValueError("Unsupported optimizer")
# #
# #     cfg.total_batch_size = cfg.batch_size * world_size
# #     cfg.warmup_step = cfg.num_image // cfg.total_batch_size * cfg.warmup_epoch
# #     cfg.total_step = cfg.num_image // cfg.total_batch_size * cfg.num_epoch
# #
# #     lr_scheduler = PolynomialLRWarmup(
# #         optimizer=opt,
# #         warmup_iters=cfg.warmup_step,
# #         total_iters=cfg.total_step)
# #
# #     start_epoch = 0
# #     global_step = 0
# #
# #     for epoch in range(start_epoch, cfg.num_epoch):
# #         train_loader.sampler.set_epoch(epoch)
# #
# #         for step, (img, local_labels) in enumerate(train_loader):
# #             img = img.cuda(local_rank, non_blocking=True)
# #             local_labels = local_labels.cuda(local_rank, non_blocking=True)
# #
# #             local_embeddings = backbone(img)
# #             loss = module_partial_fc(local_embeddings, local_labels)
# #
# #             loss.backward()
# #             opt.step()
# #             opt.zero_grad()
# #             lr_scheduler.step()
# #
# #             logging.info(f"Epoch [{epoch}/{cfg.num_epoch}], Step [{step}], Loss: {loss.item():.4f}")
# #
# #         if rank == 0:
# #             path_module = os.path.join(cfg.output, f"model_epoch_{epoch}.pt")
# #             torch.save(backbone.module.state_dict(), path_module)
# #
# #     if rank == 0:
# #         path_module = os.path.join(cfg.output, "model_final.pt")
# #         torch.save(backbone.module.state_dict(), path_module)
# #
# #     torch.distributed.destroy_process_group()
# #
# # if __name__ == "__main__":
# #     torch.backends.cudnn.benchmark = True
# #     parser = argparse.ArgumentParser(description="Distributed Arcface Training in Pytorch")
# #     parser.add_argument("config", type=str, help="Path to config file")
# #     main(parser.parse_args())
# #
#
# import argparse
# import logging
# import os
# from datetime import datetime
#
# import numpy as np
# import torch
# from backbones import get_model
# from dataset import get_dataloader
# from losses import CombinedMarginLoss
# from lr_scheduler import PolynomialLRWarmup
# from partial_fc_v2 import PartialFC_V2
# from torch import distributed
# from torch.utils.data import DataLoader
# from torch.utils.tensorboard import SummaryWriter
# from utils.utils_callbacks import CallBackLogging, CallBackVerification
# from utils.utils_config import get_config
# from utils.utils_distributed_sampler import setup_seed
# from utils.utils_logging import AverageMeter, init_logging
# from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import fp16_compress_hook
# from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
# import matplotlib.pyplot as plt
#
# assert torch.__version__ >= "1.12.0", "Torch version must be >= 1.12.0."
#
# # Initialize distributed process group
# try:
#     rank = int(os.environ["RANK"])
#     local_rank = int(os.environ["LOCAL_RANK"])
#     world_size = int(os.environ["WORLD_SIZE"])
#     distributed.init_process_group("nccl")
# except KeyError:
#     rank = 0
#     local_rank = 0
#     world_size = 1
#     distributed.init_process_group(
#         backend="nccl",
#         init_method="tcp://127.0.0.1:12584",
#         rank=rank,
#         world_size=world_size,
#     )
#
#
# def main(args):
#     # Load config and set seed
#
#
#     cfg = get_config(args.config)
#     setup_seed(seed=cfg.seed, cuda_deterministic=False)
#
#     # Set device
#     torch.cuda.set_device(local_rank)
#
#     # Prepare output and logging
#     os.makedirs(cfg.output, exist_ok=True)
#     init_logging(rank, cfg.output)
#
#     summary_writer = (
#         SummaryWriter(log_dir=os.path.join(cfg.output, "tensorboard")) if rank == 0 else None
#     )
#
#     # Dataloader
#     train_loader = get_dataloader(
#         cfg.rec,
#         local_rank,
#         cfg.batch_size,
#         cfg.dali,
#         cfg.dali_aug,
#         cfg.seed,
#         cfg.num_workers,
#     )
#
#     # Model and DDP
#     backbone = get_model(
#         cfg.network,
#         dropout=0.0,
#         fp16=cfg.fp16,
#         num_features=cfg.embedding_size,
#     ).cuda()
#     backbone = torch.nn.parallel.DistributedDataParallel(
#         module=backbone,
#         broadcast_buffers=False,
#         device_ids=[local_rank],
#         bucket_cap_mb=16,
#     )
#
#     # Loss and Partial FC
#     margin_loss = CombinedMarginLoss(
#         64,
#         cfg.margin_list[0],
#         cfg.margin_list[1],
#         cfg.margin_list[2],
#         cfg.interclass_filtering_threshold,
#     )
#     module_partial_fc = PartialFC_V2(
#         margin_loss,
#         cfg.embedding_size,
#         cfg.num_classes,
#         cfg.sample_rate,
#         False,
#     ).train().cuda()
#
#     # Optimizer
#     if cfg.optimizer.lower() == "adamw":
#         opt = torch.optim.AdamW(
#             params=[
#                 {"params": backbone.parameters()},
#                 {"params": module_partial_fc.parameters()},
#             ],
#             lr=cfg.lr,
#             weight_decay=cfg.weight_decay,
#         )
#     else:
#         raise ValueError("Unsupported optimizer")
#
#     # Scheduler setup
#     cfg.total_batch_size = cfg.batch_size * world_size
#     cfg.warmup_step = cfg.num_image // cfg.total_batch_size * cfg.warmup_epoch
#     cfg.total_step = cfg.num_image // cfg.total_batch_size * cfg.num_epoch
#     lr_scheduler = PolynomialLRWarmup(
#         optimizer=opt,
#         warmup_iters=cfg.warmup_step,
#         total_iters=cfg.total_step,
#     )
#
#     # Training loop
#     for epoch in range(0, cfg.num_epoch):
#         train_loader.sampler.set_epoch(epoch)
#         all_preds = []
#         all_labels = []
#
#         for step, (img, local_labels) in enumerate(train_loader):
#             img = img.cuda(local_rank, non_blocking=True)
#             local_labels = local_labels.cuda(local_rank, non_blocking=True)
#
#             local_embeddings = backbone(img)
#             loss = module_partial_fc(local_embeddings, local_labels)
#             if epoch == cfg.num_epoch - 1:
#              with torch.no_grad():
#                 logits = margin_loss(local_embeddings, local_labels)
#                 preds = torch.argmax(logits, dim=1)
#                 all_preds.extend(preds.cpu().numpy())
#                 all_labels.extend(local_labels.cpu().numpy())
#
#             loss.backward()
#             opt.step()
#             opt.zero_grad()
#             lr_scheduler.step()
#
#             # Log every 10 steps
#             if step % 10 == 0:
#                 logging.info(
#                     f"Epoch [{epoch+1}/{cfg.num_epoch}], Step [{step}], Loss: {loss.item():.4f}"
#                 )
#
#     # Only save the final model
#     # if rank == 0:
#     #     final_path = os.path.join(cfg.output, "model_final.pt")
#     #     torch.save(backbone.module.state_dict(), final_path)
#     # if rank == 0:
#     #     # save backbone
#     #     torch.save(
#     #         backbone.module.state_dict(),
#     #         os.path.join(cfg.output, "backbone_final.pt")
#     #     )
#     #     # save PartialFC head
#     #     torch.save(
#     #         module_partial_fc.state_dict(),
#     #         os.path.join(cfg.output, "pfc_final.pt")
#     #     )
#     #
#     #
#     # # Clean up
#     # torch.distributed.destroy_process_group()
#     # if rank == 0:
#     #     # Plot Confusion Matrix
#     #     cm = confusion_matrix(all_labels, all_preds)
#     #     disp = ConfusionMatrixDisplay(confusion_matrix=cm)
#     #     disp.plot(cmap=plt.cm.Blues, xticks_rotation='vertical')
#     #     plt.title("Confusion Matrix")
#     #     plt.savefig(os.path.join(cfg.output, "confusion_matrix.png"))
#     #     plt.close()
#     # Save final models
#     if rank == 0:
#         print("[Rank 0] Saving final model weights...")
#         torch.save(
#             backbone.module.state_dict(),
#             os.path.join(cfg.output, "backbone_final.pt")
#         )
#         torch.save(
#             module_partial_fc.state_dict(),
#             os.path.join(cfg.output, "pfc_final.pt")
#         )
#
#         try:
#             print("[Rank 0] Computing confusion matrix...")
#             cm = confusion_matrix(all_labels, all_preds)
#             disp = ConfusionMatrixDisplay(confusion_matrix=cm)
#             disp.plot(cmap=plt.cm.Blues, xticks_rotation='vertical')
#             plt.title("Confusion Matrix")
#             save_path = os.path.join(cfg.output, "confusion_matrix.png")
#             plt.savefig(save_path)
#             plt.close()
#             print(f"[Rank 0] Confusion matrix saved at: {save_path}")
#         except Exception as e:
#             print(f"[Rank 0] Failed to plot confusion matrix: {e}")
#
#     # 🔁 Sync all processes
#     distributed.barrier()
#
#     # ✅ Clean up
#     torch.distributed.destroy_process_group()
#     print(f"[Rank {rank}] Process exited cleanly.")
#
#
# if __name__ == "__main__":
#     torch.backends.cudnn.benchmark = True
#     parser = argparse.ArgumentParser(
#         description="Distributed Arcface Training in Pytorch"
#     )
#     parser.add_argument("config", type=str, help="Path to config file")
#     main(parser.parse_args())
#
#
#
#
#
#

import argparse
import logging
import os
from datetime import datetime

import torch
from backbones import get_model
from dataset import get_dataloader
from losses import CombinedMarginLoss
from lr_scheduler import PolynomialLRWarmup
from partial_fc_v2 import PartialFC_V2
from torch import distributed
from torch.utils.tensorboard import SummaryWriter
from utils.utils_callbacks import CallBackLogging, CallBackVerification
from utils.utils_config import get_config
from utils.utils_distributed_sampler import setup_seed
from utils.utils_logging import init_logging
from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import fp16_compress_hook

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

assert torch.__version__ >= "1.12.0", "Torch version must be >= 1.12.0."

# Initialize distributed process group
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


def main(args):
    cfg = get_config(args.config)
    setup_seed(seed=cfg.seed, cuda_deterministic=False)

    torch.cuda.set_device(local_rank)
    os.makedirs(cfg.output, exist_ok=True)
    init_logging(rank, cfg.output)

    summary_writer = (
        SummaryWriter(log_dir=os.path.join(cfg.output, "tensorboard")) if rank == 0 else None
    )

    train_loader = get_dataloader(
        cfg.rec,
        local_rank,
        cfg.batch_size,
        cfg.dali,
        cfg.dali_aug,
        cfg.seed,
        cfg.num_workers,
    )

    backbone = get_model(
        cfg.network,
        dropout=0.0,
        fp16=cfg.fp16,
        num_features=cfg.embedding_size,
    ).cuda()
    backbone = torch.nn.parallel.DistributedDataParallel(
        module=backbone,
        broadcast_buffers=False,
        device_ids=[local_rank],
        bucket_cap_mb=16,
    )

    margin_loss = CombinedMarginLoss(
        64,
        cfg.margin_list[0],
        cfg.margin_list[1],
        cfg.margin_list[2],
        cfg.interclass_filtering_threshold,
    )
    module_partial_fc = PartialFC_V2(
        margin_loss,
        cfg.embedding_size,
        cfg.num_classes,
        cfg.sample_rate,
        False,
    ).train().cuda()

    if cfg.optimizer.lower() == "adamw":
        opt = torch.optim.AdamW(
            params=[
                {"params": backbone.parameters()},
                {"params": module_partial_fc.parameters()},
            ],
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
        )
    else:
        raise ValueError("Unsupported optimizer")

    cfg.total_batch_size = cfg.batch_size * world_size
    cfg.warmup_step = cfg.num_image // cfg.total_batch_size * cfg.warmup_epoch
    cfg.total_step = cfg.num_image // cfg.total_batch_size * cfg.num_epoch
    lr_scheduler = PolynomialLRWarmup(
        optimizer=opt,
        warmup_iters=cfg.warmup_step,
        total_iters=cfg.total_step,
    )

    for epoch in range(cfg.num_epoch):
        train_loader.sampler.set_epoch(epoch)

        # Only collect predictions during last epoch
        if epoch == cfg.num_epoch - 1:
            all_preds = []
            all_labels = []

        for step, (img, local_labels) in enumerate(train_loader):
            img = img.cuda(local_rank, non_blocking=True)
            local_labels = local_labels.cuda(local_rank, non_blocking=True)

            local_embeddings = backbone(img)
            loss = module_partial_fc(local_embeddings, local_labels)

            loss.backward()
            opt.step()
            opt.zero_grad()
            lr_scheduler.step()

            if step % 10 == 0:
                logging.info(
                    f"Training: {datetime.now().strftime('%Y-%m-%d %H:%M:%S,%f')[:-3]}-Epoch [{epoch+1}/{cfg.num_epoch}], Step [{step}], Loss: {loss.item():.4f}"
                )

            # Collect predictions for confusion matrix (only last epoch)
            if epoch == cfg.num_epoch - 1:
                with torch.no_grad():
                    logits = margin_loss(local_embeddings, local_labels)
                    preds = torch.argmax(logits, dim=1)
                    all_preds.extend(preds.cpu().numpy())
                    all_labels.extend(local_labels.cpu().numpy())

        if rank == 0:
            torch.save(backbone.module.state_dict(), os.path.join(cfg.output, f"model_epoch_{epoch}.pt"))

    # Save final model
    if rank == 0:
        print("[Rank 0] Saving final model...")
        torch.save(backbone.module.state_dict(), os.path.join(cfg.output, "backbone_final.pt"))
        torch.save(module_partial_fc.state_dict(), os.path.join(cfg.output, "pfc_final.pt"))

        # Save confusion matrix from last epoch
        try:
            print("[Rank 0] Computing and saving confusion matrix...")
            cm = confusion_matrix(all_labels, all_preds)
            disp = ConfusionMatrixDisplay(confusion_matrix=cm)
            disp.plot(cmap=plt.cm.Blues, xticks_rotation='vertical')
            plt.title("Confusion Matrix (Last Epoch)")
            cm_path = os.path.join(cfg.output, "confusion_matrix.png")
            plt.savefig(cm_path)
            plt.close()
            print(f"[Rank 0] Confusion matrix saved at: {cm_path}")
        except Exception as e:
            print(f"[Rank 0] Failed to save confusion matrix: {e}")

    distributed.barrier()
    torch.distributed.destroy_process_group()
    print(f"[Rank {rank}] Training complete. Exiting.")


if __name__ == "__main__":
    torch.backends.cudnn.benchmark = True
    parser = argparse.ArgumentParser(description="Distributed Arcface Training in Pytorch")
    parser.add_argument("config", type=str, help="Path to config file")
    main(parser.parse_args())

