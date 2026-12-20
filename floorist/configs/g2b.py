import datetime as _dt
from pathlib import Path as _Path
from glob import glob as _glob

###############################################################################
# Sampling Configuration                                                      #
###############################################################################

# Grid size for the BFS-based planning costmap.
dist_grid_shape = (1024, 1024)

# Truncate distance field at this many meters.
dist_grid_trunc_dist = 2.0

# Number of positions to pick sampling points from.
max_num_points = 5000

# Minimum distance between sampled locations.
min_point_dist = 6.0

# Sampled points must be this far from nearest wall in meters.
wall_dist_threshold = 1.50

# Truncation distance in meters, "snaps" nearby vertices together.
truncation_dist = 0.20

# Maximum segment length before breaking in half.
max_seg_len = 1.0

# Scale of embedding
embedding_scale = 15.0, 15.0
dataset_scale   = 15.0, 15.0

image_format = '72x72x1'

# Sampled paths must be this long in meters
path_len_min = 2.0
path_len_max = 100.0

# Interpolation points decide where to generate LIDAR samples
interpolate_dist = 0.50  # meters
interpolate_max_points = 200

###############################################################################
# Model Parameters and Training Configuration                                 #
###############################################################################

#image_encoder = 'mlp_mixer'
image_encoder = 'vit'

# Embedding dimension
embed_dim = 1024

# Ordering of line segments
segment_order = 'nonjunction'

trafo_num_layers = 6
trafo_layer_opts = dict(nhead=8,
                        activation='gelu',
                        dim_feedforward=2048,
                        dropout=0.1)

mlp_mixer_opts = dict(patch_size=4,
                      depth=6,
                      #tokens=256,
                      #channels=256,
                      dropout=0.1)

vit_opts = dict(patch_size=8,
                num_layers=6,
                num_heads=8,
                hidden_dim=1024,
                dropout=0.1)

re_zero = True

# Matching of outputs. Either optimal, diagonal, or direct.
matching = 'direct'

# Embedding size of vertex grid
vertex_grid_size = 72, 72

# Maximum number of segments in embedding
max_num_segments = 200

# Each ResNet layer downsamples by half on each side length.
#resnet_hidden_sizes = (16,  E)
#resnet_num_blocks =   ( 2,  4)
#resnet_dropout_rate = 0.1

# MLP Mixer image encoder configuration
#mlpmix_encoder_config = {'re_zero': True,
#                         'dropout_rate': 0.1,
#                         'num_layers': 6,
#                         'patch_size': 8,
#                         'hidden_size': E,
#                         'tokens_mlp_size': 256,
#                         'channels_mlp_size': 256}

debug = False
validation_split = 2.5e-2
batch_size     = 8
learning_rate  = 1e-4
training_steps = 100_000
sample_steps   = 1_000
report_steps   = 10
validate_steps = 50
save_steps     = 1_000

num_sample_batches = 3
num_validate_batches = 10

# Input directory
#dataset_spec = ['/ds/kth_floorplans/A0043001/0510034691_Layout1/lidar_samples/']
dataset_spec = _glob('/ds/kth_floorplans/A0043022/*/lidar_samples2b')
#dataset_spec = _glob('/ds/kth_floorplans/*/**/lidar_samples2')

device = 'cuda'
dtype  = 'float32'

ema_alpha = 0.99

print_timings = False
dump_parameters = True
single_batch_training = False

# Output directories
out_dir      = _Path('runs') / f'{_dt.datetime.now():%Y%m%d-%H%M%S}'
model_dir    = out_dir / 'model'
log_dir      = out_dir

# Comment set by user
comment = ''
