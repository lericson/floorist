from glob import glob as _glob
from floorist.configs.g2c import *
embed_dim = 64
trafo_nhead = 8
trafo_activation = 'gelu'
trafo_num_decoder_layers = 3
trafo_num_encoder_layers = 3
trafo_dim_feedforward    = 128
mlp_mixer_patch_size = 16
mlp_mixer_depth      = 4

trafo_num_layers = 3
trafo_layer_opts = dict(nhead=8,
                        activation='gelu',
                        dim_feedforward=128,
                        dropout=0.1)

mlp_mixer_opts = dict(patch_size=15,
                      depth=4,
                      #tokens=256,
                      #channels=256,
                      dropout=0.1)

vit_opts = dict(patch_size=8,
                num_layers=4,
                num_heads=4,  # must divide embed_dim
                hidden_dim=128,
                dropout=0.1)

validation_split = 0
batch_size     = 1
training_steps = 100
sample_steps   = 0
report_steps   = 1
validate_steps = 5
save_steps     = 0
num_sample_batches = 1
device = 'cpu'
dataset_spec = _glob('/ds/kth_floorplans/A0043022/*/lidar_samples3')[:2]
