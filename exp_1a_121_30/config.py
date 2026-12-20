import datetime as _dt
from pathlib import Path as _Path
from glob import glob as _glob

# Quantization lattice side length. You want Q - 1 to have many factors.
Q = 121  # 5*3*2*2*2 + 1

# Metric scale side length
S = 30.0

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

# Collapse vertex clusters less than
cluster_points_dist = 1e-3

# Minimum projected length in trimming operation, larger means more aggresive.
trim_min_cost = 5e-2

# Scale of embedding
embedding_scale = S, S
dataset_scale   = S, S

# The dicing grid is used to subdivide segments in a predictable way. The
# invariant (vertex_grid_size - 1) divides (dicing_grid_size - 1) must hold.
# It's perhaps easier to understand the dicing_factor, which must divide Q - 1.
dicing_factor = 6
dicing_grid_size  = (Q - 1)//dicing_factor + 1
dicing_grid_scale = S*(1 - 1/Q)

max_num_segments_sample = 1000

image_format = f'{Q}x{Q}x1'

# Sampled paths must be this long in meters
path_len_min = 5.0
path_len_max = 100.0

# Interpolation points decide where to generate LIDAR samples
interpolate_dist = 0.80  # meters
interpolate_max_points = 125

###############################################################################
# Model Parameters and Training Configuration                                 #
###############################################################################

#image_encoder = 'mlp_mixer'
image_encoder = 'vit'

# Embedding dimension
embed_dim = 512

# Should we share embeddings of inputs and prediction tokens
shared_segment_embedding = False

# Which types of context to use
modalities = {'context_gridmap', 'context_segments', 'target_segments'}

# Transformer configuration
trafo_num_layers = 6
trafo_layer_opts = dict(nhead=8,
                        activation='gelu',
                        dim_feedforward=4096,
                        dropout=0.1)

# MLP mixer image encoder configuration
mlp_mixer_opts = dict(patch_size=4,
                      depth=6,
                      #tokens=256,
                      #channels=256,
                      dropout=0.1)

# ViT image encoder configuration
vit_opts = dict(patch_size=6,
                num_layers=3,
                num_heads=8,
                hidden_dim=4096,
                dropout=0.1)

mask_windows = False

re_zero = True

# Embedding size of vertex grid
vertex_grid_size = Q, Q

# Maximum number of segments in embedding
max_num_segments_embed = 750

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
batch_size     = 1
learning_rate  = 1e-4
training_steps = 6_000_000
sample_steps   = 6_000
report_steps   = 60
validate_steps = 600
save_steps     = 6_000

num_sample_batches = 3
num_validate_batches = 10

# Input directory
#dataset_spec = ['ds/A0043001/0510034691_Layout1/lidar_samples2f/']
#dataset_spec = _glob('ds/A0043022/*/lidar_samples2f')
dataset_spec = sorted(_glob('ds/dataset_30x30_121x121_bart/*'))

device = 'cuda'
dtype  = 'float32'

ema_alpha = 0.99

timings_steps = 0
dump_parameters = False
single_batch_training = False

# Output directories
out_dir      = _Path('.')
model_dir    = out_dir / 'model'
log_dir      = out_dir

# Comment set by user
comment = ''
