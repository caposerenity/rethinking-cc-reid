import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning import seed_everything
from torch.utils.data import DataLoader
from custom_dataset import MyDataset
from cldm.logger import ImageLogger
from cldm.model import create_model, load_state_dict

# Set seed
seed = 987654321
seed_everything(seed)

# Configs
resume_path = 'runs/neg_prompt_no_inpating_in_train_loss/lightning_logs/version_0/checkpoints/epoch=181-step=8371-tmp.ckpt'
batch_size = 1 #4
logger_freq = 300
learning_rate = 1e-5
sd_locked = True
only_mid_control = False
#size = (384, 512)
size = (768, 1024)

# First use cpu to load models. Pytorch Lightning will automatically move it to GPUs.
model = create_model('./models/cldm_v15_custom.yaml').cpu()
pretrained_weights = torch.load(resume_path)
if 'state_dict' in pretrained_weights: 
    pretrained_weights = pretrained_weights['state_dict']
model.load_state_dict(pretrained_weights, strict=True)
model.learning_rate = learning_rate
model.sd_locked = sd_locked
model.only_mid_control = only_mid_control


# Misc
dataset = MyDataset(size=size)
dataloader = DataLoader(dataset, num_workers=batch_size * 2, batch_size=batch_size, shuffle=True)
logger = ImageLogger(batch_frequency=logger_freq, log_images_kwargs={'N': batch_size, 'sample': True})
ckpt_logger = ModelCheckpoint(monitor='train/loss_simple_epoch')
trainer = pl.Trainer(gpus=2,
                     strategy="ddp", accelerator="gpu",
                     precision=32,
                     #amp_backend='apex',
                     callbacks=[logger, ckpt_logger],
                     accumulate_grad_batches=32,
                     default_root_dir='runs/neg_prompt_no_inpating_in_train_loss_768x1024'
                    )

# Train!
trainer.fit(model, dataloader,
           )
