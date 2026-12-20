# World Model project

A learning project: reproduce a small pixel-space, action-conditioned video world model,
then train our own on a physics task and aim it at robotics. It may grow into a research experiment or a paper.

## Goal

Train our own pixel-space diffusion world model on a contact-physics robotics task, measure how
faithfully and for how long it follows the real physics, and run an agent inside it.

Stretch: an instruction-conditioned policy acting in the world model, a navigation environment, a write-up.

## Decisions so far

- **Pixels first, not latents.** The model predicts the next frame directly as an image.
- **Action-conditioned.** World model: (past frames, action) -> next frame. Actions always come from outside
  the model (human, scripted policy, agent).
- **Language goes in the policy or the scorer**, not the world model. Policy: (frames, instruction) -> action.
- **Starting model: DIAMOND** (Alonso et al., NeurIPS 2024), cloned in `diamond/`, MIT licence.
- **First custom task: PushT** (from Diffusion Policy, available via LeRobot). Chosen for contact physics,
  continuous actions, small images, recorded human demos, and a simulator for ground truth.
- **Skip a full Atari reproduction.** Low learning value for the compute, and Colab sessions time out.
- **Hardware:** M1 Mac with 16 GB for inference and small experiments; Colab Pro for training.

## Concepts we settled

- A world model does not create an environment. It learns one from (frame, action, next frame) data that comes
  from a simulator or a recording, then acts as a neural copy of it.
- "Physics-grounded" here means the physics is learned implicitly from data. It is something we measure by
  comparing predictions with the real simulator, not something built in.
- Autoregressive and diffusion are different axes. Autoregressive: one frame at a time, each conditioned on
  earlier ones. Diffusion: each frame is denoised from noise. DIAMOND does both. Errors compound over a rollout.
- Planning with a world model: sample action sequences, roll each out, score the futures, execute the first
  action of the best, replan. Scores come from co-trained reward/value heads (Dreamer, TD-MPC2), distance to
  a goal image (DINO-WM, V-JEPA 2-AC), or a separate judge such as a progress model or a VLM.
- A world action model outputs future frames and actions together from (frames, instruction). It is a policy,
  not a simulator, and does not replace an action-conditioned world model.

## Verified facts about DIAMOND (measured on this Mac, 2026-12-20)

- Atari frames are 64x64 RGB; the model conditions on 4 past frames and uses 3 denoising steps per frame.
- The Breakout denoiser has 4.4M parameters.
- Pretrained Breakout generates about 3.3 frames/s on CPU and 4.7 on the M1 GPU (MPS).
- `src/play.py` only chooses CUDA or CPU, so on the Mac it runs on CPU unless patched.
- Not verified, recalled from the paper: about 3 days per Atari game on an RTX 4090.

## Plan

1. **Done:** clone DIAMOND, create the `diamond` conda env, confirm the pretrained model runs here.
2. Play the pretrained Atari models interactively and read the core code
   (`src/models/diffusion/`, `src/envs/world_model_env.py`).
3. On Colab, train only the world model on PushT as a fixed dataset. Needs continuous action conditioning
   and a data loader for the PushT recordings.
4. Evaluate physics: roll out the model and the simulator on the same actions, plot error against horizon,
   test unseen speeds and positions.
5. Put an agent in the model: a planner scored by simulator reward or goal-image distance, then an
   instruction-conditioned policy.
6. Decide the next branch: navigation (MiniWorld, CarRacing), a larger or latent model, or a write-up.

## Rules for this project

- Keep responses concise. Brainstorm and ask before making large decisions.
- Explain in plain terms suitable for teaching; define a term the first time it is used.
- Separate what was verified (ran it, read the code or README) from what is recalled from memory, and say which.
- Keep `diamond/` as a clean upstream clone. Put our own code in this folder (`scripts/`, later `src/`),
  or on a named branch inside `diamond/` if upstream files must change.
- Do not commit or push unless asked. This folder sits inside a larger git repo with unrelated changes;
  `diamond/` is its own nested repo. Never commit datasets, checkpoints or the Atari ROMs.
- On Colab, checkpoint to Google Drive and make every training run resumable.
- Fix seeds and save the config with every run so results can be reproduced.
- Start every experiment small enough to run on the Mac before spending Colab time.

## Commands

```bash
conda activate diamond                      # Python 3.10, torch 2.4.1

# Interactive demo (opens a window; pick a game; m switches human/agent control)
cd diamond && python src/play.py --pretrained

# Headless check: runs pretrained Breakout, prints frames/s, saves a strip of imagined frames
# args: <path to diamond> <cpu|mps> <output dir>
PYTORCH_ENABLE_MPS_FALLBACK=1 python scripts/smoke_test.py diamond mps /tmp/wm_out
```
