# Trajectory Prediction on HighD with GAIL + Transformer

This repository contains an implementation of a trajectory prediction model trained with Generative Adversarial Imitation Learning (GAIL) and PPO. The policy (actor) is a Transformer encoder–decoder that predicts future 2D positions; the critic and discriminator are MLPs. The project targets the HighD dataset for highway vehicle trajectory forecasting.


## Features
- Transformer-based policy to model temporal dependencies in trajectories
- GAIL training loop with PPO-style updates
- Discriminator-based IRL reward shaping
- HighD-compatible data loader with temporal subsampling
- Checkpointing of actor, critic and discriminator
- Example notebook (`run.ipynb`) to explore training/evaluation interactively


## Repository Structure
- `main.py`: End-to-end training entrypoint (data loading, loop, checkpoints)
- `model.py`: Definitions for `Actor` (Transformer), `Critic` (MLP), `Discriminator` (MLP)
- `train_model.py`: Training steps for discriminator and actor–critic (PPO)
- `utils/utils.py`: Utilities (sampling actions, PPO losses, rewards, masks, GAE)
- `data/data_loader.py`: HighD `npy` dataset loader and `DataLoader`
- `model/`: Saved checkpoints (`actor.pth`, `critic.pth`, `discrim.pth`)
- `weights/`: Pretrained weights (if provided)
- `run.ipynb`: Notebook to run/inspect the pipeline


## Requirements
- Python 3.8+
- PyTorch (CUDA optional but recommended)
- numpy, tqdm

Install minimal dependencies:

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121  # choose the right CUDA/CPU build
pip install numpy tqdm
```

If you prefer, create a virtual environment first:

```bash
python -m venv .venv
. .venv/Scripts/activate  # Windows
# or: source .venv/bin/activate  # Linux/macOS
```


## Data Preparation (HighD)
This code expects a preprocessed `.npy` file (e.g., `train.npy`) containing stacked sequences per sample. By default:
- Input sequence: 10 timesteps
- Output (prediction) sequence: 19 timesteps
- The loader temporally subsamples frames by a factor of 5 (every 5th frame)

The utilities also drop the last 4 features for training the expert pairs used by GAIL. Ensure your `npy` tensor layout matches this expectation: `[num_samples, total_seq_len, num_features]` where `total_seq_len >= 29` (10 past + 19 future after subsampling), and at least the first two features per timestep are the target x/y coordinates.

Place the file as:
```
<data_root>/train.npy
```

You can change the root path or filename in the code/notebook, or adapt `main.py` to pass them via CLI.


## Training
You can train using the notebook (`run.ipynb`) or via the script. By default `main.py` contains example paths (originally set for Google Colab). Update these to your local data path before running.

Run from the project root `v1/`:

```bash
python main.py \
  --gamma 0.99 \
  --lamda 0.98 \
  --hidden_size 256 \
  --learning_rate 1e-3 \
  --l2_rate 1e-3 \
  --clip_param 0.2 \
  --discrim_update_num 2 \
  --actor_critic_update_num 10 \
  --total_sample_size 2048 \
  --batch_size 1024 \
  --suspend_accu_exp 0.8 \
  --suspend_accu_gen 0.8 \
  --max_iter_num 10000 \
  --seed 500 \
  --logdir logs
```

Notes:
- Checkpoints are saved periodically to `model/`.
- Training uses GPU if available (`cuda`) or falls back to CPU.
- The discriminator labels are set so that learner=1 and expert=0, consistent with the current reward definition in `utils/utils.py`.


## Inference (Quick Example)
Below is a minimal example to load the actor and predict future positions for a single sample. Ensure the shapes match the training setup (10 past timesteps, teacher-forced decoder input for 18 steps):

```python
import torch
from model import Actor
from utils.utils import get_y_mask

# Model config must match training
actor = Actor(
    input_dim=18, model_dim=256,
    encoder_head_num=8, encoder_ff_dim=512, encoder_layers_num=3,
    decoder_in_dim=2, decoder_head_num=8, decoder_ff_dim=512, decoder_layers_num=3,
    trajectory_dens_dim=512, output_dim=2
)
actor.load_state_dict(torch.load('model/actor.pth', map_location='cpu'))
actor.eval()

# Dummy inputs: (B, 10, 18) and decoder input (B, 18, 2)
src = torch.randn(1, 10, 18)
tgt_in = torch.randn(1, 18, 2)
mask = get_y_mask(tgt_in.shape[1])

with torch.no_grad():
    muX, muY, stdX, stdY = actor(src, tgt_in, mask)
    preds = torch.stack([muX, muY], dim=-1)  # (B, 18, 2)
```

For closed-loop rollout without teacher forcing, add an auto-regressive decoding loop that feeds the previous prediction back into the decoder input.


## Reproducibility
- Set the random seed via `--seed`.
- For strict reproducibility across GPU runs, consider fixing CUDA determinism (PyTorch flags) at the cost of speed.


## Acknowledgements
- Dataset: HighD. Please obtain the dataset from the official source and follow its license.
- This codebase is an academic implementation for thesis work focusing on IRL-based trajectory prediction with Transformers.


## Notes and Tips
- Make sure all tensors reside on the same device during training. Avoid mixing CPU/GPU in loss computations.
- If you adapt the reward to the conventional GAIL form (D(s,a) ≈ P(expert)), update labels and reward to `-log(1 - D(s,a))` accordingly.
- Adjust batch size to fit GPU memory.


## Citation (HighD)
If you use the HighD dataset, please cite the original work as required by its authors. See the HighD website for the recommended citation.


