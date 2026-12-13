import pytorch_lightning as pl
import torch

torch.set_float32_matmul_precision('medium')
from pytorch_lightning.loggers import WandbLogger, TensorBoardLogger
from torch.utils.data import DataLoader
from models import build_model
from datasets import build_dataset
from utils.utils import set_seed, find_latest_checkpoint
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
import hydra
from omegaconf import OmegaConf
import os
from datetime import datetime
from zoneinfo import ZoneInfo


@hydra.main(version_base=None, config_path="configs", config_name="config")
def train(cfg):
    set_seed(cfg.seed)
    OmegaConf.set_struct(cfg, False)  # Open the struct
    cfg = OmegaConf.merge(cfg, cfg.method)

    model = build_model(cfg)

    train_set = build_dataset(cfg)
    val_set = build_dataset(cfg, val=True)

    train_batch_size = max(cfg.method['train_batch_size'] // len(cfg.devices),  1)
    eval_batch_size = max(cfg.method['eval_batch_size'] // len(cfg.devices), 1)

    call_backs = []

    # SMART logs different metrics, so the monitored key can be set per method
    monitor = cfg.get('ckpt_monitor', 'val/brier_fde')
    # when this run started, US Eastern time; first in the name so sorting by name = oldest to newest run
    run_start = datetime.now(ZoneInfo('America/New_York')).strftime('%Y-%m-%d_%H-%M-%S')
    # under SLURM, start the name with the job name (e.g. train_myrl_short)
    if os.environ.get('SLURM_JOB_NAME'):
        run_start = f"{os.environ['SLURM_JOB_NAME']}_{run_start}"
    checkpoint_callback = ModelCheckpoint(
        monitor=monitor,  # Replace with your validation metric
        # a "/" in the metric name (val/brier_fde) would make a new sub-folder per epoch, so write it as "_"
        filename=f'{run_start}_{cfg.method.model_name}_epoch={{epoch}}-{monitor.replace("/", "_")}={{{monitor}:.2f}}',
        auto_insert_metric_name=False,  # the names are written out above
        save_top_k=1,
        mode='min',  # 'min' for loss/error, 'max' for accuracy
        dirpath=f'./unitraj_ckpt/{cfg.exp_name}'
    )

    call_backs.append(checkpoint_callback)

    # stop when the monitored val metric hasn't improved for `early_stop_patience` epochs (null/0 disables)
    patience = cfg.get('early_stop_patience', 10)
    if patience:
        call_backs.append(EarlyStopping(monitor=monitor, mode='min', patience=patience, verbose=True))

    train_loader = DataLoader(
        train_set, batch_size=train_batch_size, num_workers=cfg.load_num_workers, drop_last=False,
        collate_fn=train_set.collate_fn)

    val_loader = DataLoader(
        val_set, batch_size=eval_batch_size, num_workers=cfg.load_num_workers, shuffle=False, drop_last=False,
        collate_fn=train_set.collate_fn)

    trainer = pl.Trainer(
        max_epochs=cfg.method.max_epochs,
        # TensorBoard by default (view with: tensorboard --logdir lightning_logs); wandb only if use_wandb=True
        logger=WandbLogger(project="unitraj", name=cfg.exp_name, id=cfg.exp_name) if cfg.get('use_wandb', False)
        else TensorBoardLogger(save_dir='lightning_logs', name=cfg.exp_name),
        devices=1 if cfg.debug else cfg.devices,
        gradient_clip_val=cfg.method.grad_clip_norm,
        limit_train_batches=cfg.limit_train_batches,
        limit_val_batches=cfg.limit_val_batches,
        # accumulate_grad_batches=cfg.method.Trainer.accumulate_grad_batches,
        accelerator="cpu" if cfg.debug else "gpu",
        profiler="simple",
        strategy="auto" if cfg.debug else "ddp",
        callbacks=call_backs
    )

    # automatically resume training
    if cfg.ckpt_path is None and not cfg.debug:
        # Pattern to match all .ckpt files in the base_path recursively
        search_pattern = os.path.join('./unitraj', cfg.exp_name, '**', '*.ckpt')
        cfg.ckpt_path = find_latest_checkpoint(search_pattern)

    trainer.fit(model=model, train_dataloaders=train_loader, val_dataloaders=val_loader, ckpt_path=cfg.ckpt_path)


if __name__ == '__main__':
    # --val: validate on a DIFFERENT scene than training (default: train and val are the same 61 samples).
    # data_samples/nuscenes has 2 scenes: folders 0-5 = scene-0103, 7 = scene-0916, 6 = both (left out).
    # Hydra rejects unknown "--" flags, so take it out and add the equivalent overrides instead.
    import sys
    if '--val' in sys.argv:
        sys.argv.remove('--val')
        train_dirs = [f'data_samples/nuscenes/nuscenes_{i}' for i in range(6)]
        sys.argv += [f'train_data_path=[{",".join(train_dirs)}]',
                     'val_data_path=[data_samples/nuscenes/nuscenes_7]',
                     f'max_data_num=[{",".join(["null"] * len(train_dirs))}]',  # one entry per train folder
                     f'starting_frame=[{",".join(["0"] * len(train_dirs))}]']
    train()

# python train.py method=SMART method.max_epochs=1 limit_train_batches=3 limit_val_batches=1