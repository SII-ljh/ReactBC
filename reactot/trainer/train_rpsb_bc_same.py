"""
ReactBC-Same: Same architecture as React-OT paper + bond-change
Architecture: LEFTNet 196ch / 6 layers / bond_change_dim=32 (~10.8M params)
Training config: paper-exact (bz=14, max_num=2800, fp32, 3000 epochs)
Purpose: isolate the contribution of bond-change features alone
"""
from typing import List, Optional, Tuple
from uuid import uuid4
import os
import torch

from reactot.trainer.pl_trainer import SBModule
from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.callbacks.progress import TQDMProgressBar
from pytorch_lightning.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    LearningRateMonitor,
)
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.strategies.ddp import DDPStrategy

from reactot.trainer.ema import EMACallback
from reactot.model import LEFTNet


class OPT:
    def __init__(self, solver, method):
        self.solver = solver
        self.method = method
        self.atol = 1e-2
        self.rtol = 1e-2


opt = OPT(solver="ddpm", method="midpoint")

model_type = "leftnet"
version = "bc-same"
project = "RPSB-FT-Schedule"

# --- LEFTNet (paper arch + bond-change) ---
leftnet_config = dict(
    pos_require_grad=False,
    cutoff=10.0,
    num_layers=6,
    hidden_channels=196,
    num_radial=96,
    in_hidden_channels=8,
    reflect_equiv=True,
    legacy=True,
    update=True,
    pos_grad=False,
    single_layer_output=True,
    object_aware=True,
    use_bond_change=True,
    bond_change_dim=32,
)

model_config = leftnet_config
model = LEFTNet

optimizer_config = dict(
    lr=1e-4,
    betas=[0.9, 0.999],
    weight_decay=0,
    amsgrad=True,
)

training_config = dict(
    datadir="data/transition1x/",
    remove_h=False,
    bz=14,              # paper-exact
    num_workers=0,       # paper-exact
    clip_grad=True,
    gradient_clip_val=None,
    ema=True,
    ema_decay=0.999,
    swapping_react_prod=False,
    append_frag=False,
    use_by_ind=True,
    reflection=False,
    single_frag_only=False,
    only_ts=False,
    lr_schedule_type=None,
    lr_schedule_config=dict(gamma=0.8, step_size=10),
    use_sampler=True,
    sampler_config=dict(
        max_num=2800,    # paper-exact
        mode="node^2",
        shuffle=True,
        ddp=False,
    ),
)

node_nfs: List[int] = [9] * 3
edge_nf: int = 0
condition_nf: int = 1
fragment_names: List[str] = ["R", "TS", "P"]
pos_dim: int = 3
update_pocket_coords: bool = True
condition_time: bool = True
edge_cutoff: Optional[float] = None
loss_type = "l2"
pos_only = True
process_type = "TS1x"
enforce_same_encoding = None
scales = [1.0, 2.0, 1.0]
fixed_idx = [0, 2]
eval_epochs = 1

norm_values: Tuple = (1.0, 1.0, 1.0)
norm_biases: Tuple = (0.0, 0.0, 0.0)

timesteps: int = 3000
beta_max: float = 0.3
power: float = 0.5
inv_power: float = 1
precision: float = 1e-5
noise_schedule: str = "cosine"

mapping: str = "R+P->TS"
mapping_initial: str = "RP"
nfe: int = 25
ot_ode: bool = True
sigma: float = 0.0
ts_guess: bool = None

run_name = f"{model_type}-{version}-" + str(uuid4()).split("-")[-1]

seed_everything(42, workers=True)
ddpm = SBModule(
    model_config, optimizer_config, training_config,
    node_nfs, edge_nf, condition_nf, fragment_names,
    pos_dim, update_pocket_coords, condition_time, edge_cutoff,
    norm_values, norm_biases, noise_schedule, timesteps, precision,
    loss_type, pos_only, process_type, model, enforce_same_encoding, scales,
    source=None, fixed_idx=fixed_idx, eval_epochs=eval_epochs,
    mapping=mapping, mapping_initial=mapping_initial,
    nfe=nfe, beta_max=beta_max, ot_ode=ot_ode,
    power=power, inv_power=inv_power, sigma=sigma, ts_guess=ts_guess,
)
ddpm.ddpm.opt = opt

config = model_config.copy()
config.update(optimizer_config)
config.update(training_config)

wandb_logger = WandbLogger(project=project, log_model=False, name=run_name)
try:
    wandb_logger.experiment.config.update(config)
    wandb_logger.watch(ddpm.ddpm.dynamics, log="all", log_freq=100, log_graph=False)
except:
    pass

ckpt_path = f"checkpoint/{project}/{wandb_logger.experiment.name}"
callbacks = [
    EarlyStopping(monitor="val_ep_scaled_err", patience=2000,
                  verbose=True, log_rank_zero_only=True, check_on_train_epoch_end=False),
    ModelCheckpoint(dirpath=ckpt_path, filename="sb-{epoch:03d}-{step}",
                    every_n_epochs=10, save_top_k=-1, save_on_train_epoch_end=True),
    TQDMProgressBar(),
    LearningRateMonitor(logging_interval="step"),
]
if training_config["ema"]:
    callbacks.append(EMACallback(pl_module=ddpm, decay=training_config["ema_decay"]))

strategy = DDPStrategy(find_unused_parameters=True)
devices = list(range(torch.cuda.device_count()))
if len(devices) == 1:
    strategy = None

print("=== ReactBC-Same (paper arch + bond-change, paper training config) ===")
print(f"  10.8M params | 196ch/6L/bc32 | bz=14 | max_num=2800 | fp32 | 3000 epochs")
print("config:", config)

trainer = Trainer(
    max_epochs=3000,
    accelerator="gpu",
    deterministic=False,
    devices=devices,
    strategy=strategy,
    log_every_n_steps=20,
    callbacks=callbacks,
    logger=wandb_logger,
    accumulate_grad_batches=1,
    gradient_clip_val=training_config["gradient_clip_val"],
    limit_train_batches=200,
    limit_val_batches=20,
    replace_sampler_ddp=False,
)

trainer.fit(ddpm)
