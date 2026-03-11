import torch
from pathlib import Path

import pytorch_lightning as pl
from pytorch_lightning.callbacks import LearningRateMonitor
from pytorch_lightning.loggers import WandbLogger

from utils import VideoDataModule, OSSFileManager
from utils import load_config, ConfigViewerCallback, ManualLoRACallback, ManualModelCheckpoint
from sft_svd_trainer import Track4GenTrainerSVD
from pytorch_lightning.strategies import DDPStrategy
from deepspeed_strategy import create_deepspeed_strategy
import os
import yaml

try:
    from pytorch_lightning.utilities.rank_zero import rank_zero_only
except ImportError:
    rank_zero_only = None

def setup_memory_environment():
    """Setup environment variables for memory optimization"""
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True,max_split_size_mb:512'
    os.environ['XFORMERS_FORCE_DISABLE_TRITON'] = '1'
    os.environ['FLASH_ATTENTION_FORCE_CUT_SIZE'] = '1'
    os.environ['CUDA_LAUNCH_BLOCKING'] = '0'
    os.environ['TORCH_USE_CUDA_DSA'] = '1'
    os.environ['PYTORCH_NO_CUDA_MEMORY_CACHING'] = '0'

def is_rank_zero() -> bool:
    if rank_zero_only is not None and hasattr(rank_zero_only, "rank"):
        return rank_zero_only.rank == 0
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank() == 0
    return True

def main():
    setup_memory_environment()

    config = load_config()
    use_deepspeed = getattr(config, 'use_deepspeed', False)
    is_main = is_rank_zero()

    if config.resume_from_checkpoint is not None:
        config.resume_from_checkpoint = Path(config.resume_from_checkpoint)
        assert config.resume_from_checkpoint.exists()

    if config.use_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    print("Initializing logger")
    logger_type = getattr(config, "report_to", "wandb")
    print(f"Using logger: {logger_type}")

    if logger_type == "tensorboard":
        from pytorch_lightning.loggers import TensorBoardLogger
        logger = TensorBoardLogger(
            save_dir=config.save_dir,
            name=config.project_name,
            version=config.exp_name,
        )
    else:
        from pytorch_lightning.loggers import WandbLogger
        logger = WandbLogger(
            project=config.project_name,
            name=config.exp_name,
            save_dir=config.save_dir,
            dir=config.save_dir,
            offline=False,
            config=config,
        )

    checkpoint_dir = Path(config.save_dir) / config.project_name / config.exp_name
    lora_dir = checkpoint_dir / "lora"
    full_dir = checkpoint_dir / "full"

    if is_main:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        lora_dir.mkdir(exist_ok=True)
        full_dir.mkdir(exist_ok=True)
        print(f"Saving checkpoints to: {checkpoint_dir}")
        cfg_dict = vars(config)
        with open(Path(checkpoint_dir).joinpath('config.yaml'), 'w') as f:
            yaml.safe_dump(cfg_dict, f, sort_keys=False)

    oss_manager = None
    if config.use_oss_save:
        oss_manager = OSSFileManager(bucket_name=config.oss_bucket_name, user_folder=config.oss_bucket_user_folder)

    best_loss_callback = ManualModelCheckpoint(
        oss_manager=oss_manager,
        delete_local_ckpt=config.delete_local_file_after_oss_upload,
        dirpath=str(checkpoint_dir),
        save_last=False,
        save_top_k=4,
        every_n_epochs=1,
        filename="best_{val_loss:.4f}_{epoch}",
        monitor="val_loss",
        mode="min",
        verbose=True,
    )

    periodic_full_ckpt_callback = ManualModelCheckpoint(
        oss_manager=oss_manager,
        delete_local_ckpt=config.delete_local_file_after_oss_upload,
        dirpath=str(full_dir),
        filename="last",
        save_top_k=-1,
        every_n_epochs=1,
        save_on_train_epoch_end=True,
        monitor=None,
        verbose=True,
    )

    lora_callback = ManualLoRACallback(
        oss_manager=oss_manager,
        delete_local_ckpt=config.delete_local_file_after_oss_upload,
        dirpath=str(lora_dir),
        every_n_epochs=config.lora_checkpoint_every_n_epochs,
        filename_template="epoch_{epoch:03d}_step_{step}",
    )

    pl.seed_everything(config.seed)

    data_module = VideoDataModule(
        config.batch_size,
        num_workers=config.num_workers,
        train_track_data_root=config.train_track_data_root,
        val_track_data_root=config.val_track_data_root,
        height=config.height,
        width=config.width,
        num_frames=config.num_frames
    )

    config.iterations_per_epoch = len(data_module.train_dataloader())
    sft_svd_trainer = Track4GenTrainerSVD(config)

    lr_monitor = LearningRateMonitor(logging_interval="step")

    grad_clip_kwargs = {}
    grad_clip_kwargs.update(dict(
        gradient_clip_val=config.gradient_clip,
        gradient_clip_algorithm="norm",
    ))

    callbacks=[
        best_loss_callback,
        lora_callback,
        lr_monitor,
        ConfigViewerCallback(),
        periodic_full_ckpt_callback,
        ]

    if use_deepspeed:
        strategy = create_deepspeed_strategy(config)
    else:
        strategy = DDPStrategy(process_group_backend="nccl")

    trainer = pl.Trainer(
        logger=logger,
        devices=config.gpus_per_node,
        num_nodes=config.num_nodes,
        accelerator="gpu",
        strategy=strategy,
        callbacks=callbacks,
        deterministic=False,
        check_val_every_n_epoch=config.check_val_every_n_epoch,
        val_check_interval=config.val_check_interval,
        accumulate_grad_batches=config.accum_grad_steps,
        max_epochs=config.max_epochs,
        precision=config.precision,
        log_every_n_steps=1,
        **grad_clip_kwargs,
    )

    print(f"val_check_interval: {trainer.val_check_interval}")
    print(f"accumulate_grad_batches: {trainer.accumulate_grad_batches}")
    print(f"limit_val_batches: {trainer.limit_val_batches}")
    print(f"check_val_every_n_epoch: {trainer.check_val_every_n_epoch}")

    trainer.fit(sft_svd_trainer,
                data_module,
                ckpt_path=config.resume_from_checkpoint
    )


if __name__ == "__main__":
    main()
