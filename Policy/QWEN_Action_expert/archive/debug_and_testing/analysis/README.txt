================================================================================
  QWEN Pretrain Inference — What Each Analysis Is For
  (Plain English Guide)
================================================================================

These four scripts let you test a QWEN pretrain checkpoint — the model that
was trained to predict robot actions as text tokens.  Run them from the
project root after activating the qwen3vl conda environment.

All scripts take at minimum:
  --checkpoint   path to a training checkpoint directory
  --data_path    path to a robot dataset (e.g. the Robotwin folder)

--------------------------------------------------------------------------------
FILE 1:  inference_single_sample.py
         "Does this checkpoint predict the right action for one frame?"
--------------------------------------------------------------------------------

WHAT IT DOES
  Picks one random video frame from the dataset, shows it to the model, and
  asks it to predict the next 16 robot joint movements.  Then compares what
  the model predicted to what the robot actually did (the ground truth from the
  dataset).

WHEN TO RUN IT
  After every training checkpoint save — e.g. after step 10000, 20000, 30000.
  It's a 30-second sanity check to make sure the model is learning something
  useful.  If token accuracy is above 60%, the model is working.  Below 20%
  means something is wrong.

WHAT TO LOOK AT
  - Token accuracy: 60%+ is good, 80%+ is great
  - Action MSE:     lower is better; should drop as training continues
  - Joint values:   predicted vs ground truth — they should be in the same range

COMMAND
  python inference/qwen_analysis/inference_single_sample.py \
      --checkpoint checkpoints/QWEN_pretraining_checkpoint/checkpoint-30000 \
      --data_path /mnt/.../Dataset_QWen_actionexpert/Robotwin \
      --save_images


--------------------------------------------------------------------------------
FILE 2:  inference_episode_rollout.py
         "Is the model stable across an entire robot episode?"
--------------------------------------------------------------------------------

WHAT IT DOES
  Instead of testing one frame, it walks through every frame of a complete
  robot episode (typically 200-300 frames) and runs the model at each step.
  It checks if the model keeps predicting sensible robot actions all the way
  through, or if it "drifts" — starts outputting nonsense or plain text
  instead of action tokens.

WHEN TO RUN IT
  Before handing the pretrain checkpoint to the KI training stage.  If the
  model drifts badly (e.g. 20%+ of frames produce garbage), KI training will
  also struggle.  A drift rate below 5% is considered healthy.

WHAT TO LOOK AT
  - Drift rate:     should be below 5% for a healthy checkpoint
  - Mean MSE:       average action prediction error across the whole episode
  - Saved .npy file: the full predicted trajectory [T, 16, 14] you can plot

COMMAND
  python inference/qwen_analysis/inference_episode_rollout.py \
      --checkpoint checkpoints/QWEN_pretraining_checkpoint/checkpoint-30000 \
      --dataset_root /mnt/.../Dataset_QWen_actionexpert/Robotwin \
      --out_dir rollout_output/

  NOTE: Takes 2-4 minutes for a full episode.  Use --step 4 to run only every
  4th frame if you want a quick check.


--------------------------------------------------------------------------------
FILE 3:  inference_vlm_query.py
         "Can the model still understand and describe images?"
--------------------------------------------------------------------------------

WHAT IT DOES
  Uses the model as a normal vision-language model (VLM) — no robot actions
  involved.  You give it an image and ask it a plain English question.  It
  should answer in plain English.

  This is a regression check: after 30,000 steps of robot action training,
  has the model forgotten how to be a general-purpose vision model?  If it
  answers your question in English, VLM capability is intact.  If it outputs
  robot token gibberish instead, the training went wrong.

  You can also compare the trained checkpoint against the original base model
  to see if the answers got better, worse, or stayed the same.

WHEN TO RUN IT
  After every major training run, to make sure VLM capability wasn't lost.
  Also useful for demos: ask the model to describe what the robot is doing.

WHAT TO LOOK AT
  - The text response: does it make sense in English?
  - VLM Health indicator: should say "OK" not "UNHEALTHY"
  - Side-by-side with base model (if --base_model is provided): did the
    training hurt or help general image understanding?

COMMAND
  # Ask about a random dataset frame
  python inference/qwen_analysis/inference_vlm_query.py \
      --checkpoint checkpoints/QWEN_pretraining_checkpoint/checkpoint-30000 \
      --dataset_root /mnt/.../Dataset_QWen_actionexpert/Robotwin \
      --question "What task is the robot performing?"

  # Ask about a specific image, compare to base model
  python inference/qwen_analysis/inference_vlm_query.py \
      --checkpoint checkpoints/QWEN_pretraining_checkpoint/checkpoint-30000 \
      --base_model archive/QWEN_Pretraining_Final_Copy/Qwen3-VL-2B-Instruct \
      --image /path/to/frame.jpg \
      --question "Describe what you see."


--------------------------------------------------------------------------------
FILE 4:  inference_checkpoint_compare.py
         "Is step-30000 actually better than step-15000?"
--------------------------------------------------------------------------------

WHAT IT DOES
  Loads two checkpoints and runs both on the exact same set of N random
  frames.  Because both models see identical inputs, the comparison is fair.
  Computes token accuracy, action MSE, and drift rate for each, then prints
  a side-by-side table and declares a winner.

  This is the tool to use when you need to pick which checkpoint to hand off
  to KI training.  It removes guesswork — you get a data-driven answer.

WHEN TO RUN IT
  When you want to choose between checkpoints, e.g.:
    - step-15000 vs step-30000 (was extra training worth it?)
    - before-resume vs after-resume (did the resumed run improve?)
    - two separate training runs with different learning rates

WHAT TO LOOK AT
  - Token accuracy:  higher = better
  - Action MSE:      lower = better
  - Drift rate:      lower = better
  - WINNER line:     the script tells you which checkpoint won on more metrics

COMMAND
  python inference/qwen_analysis/inference_checkpoint_compare.py \
      --checkpoint_a checkpoints/QWEN_pretraining_checkpoint/checkpoint-15000 \
      --checkpoint_b checkpoints/QWEN_pretraining_checkpoint/checkpoint-30000 \
      --data_path /mnt/.../Dataset_QWen_actionexpert/Robotwin \
      --num_samples 50 \
      --out_dir compare_output/

  NOTE: With --num_samples 50 this takes ~15 minutes (two models × 50 frames).
  Use --num_samples 20 for a quick 6-minute comparison.


================================================================================
  QUICK REFERENCE
================================================================================

  What I want to know                     Script to use
  ─────────────────────────────────────   ─────────────────────────────────────
  "Is this checkpoint working at all?"    inference_single_sample.py
  "Will it hold up for a full episode?"   inference_episode_rollout.py
  "Did it forget how to speak English?"   inference_vlm_query.py
  "Which checkpoint is better?"           inference_checkpoint_compare.py

  All four scripts support:
    --checkpoint    (required) path to checkpoint dir
    --data_path     (required for robot data scripts) path to Robotwin or similar

  All output is printed to the console.  Files and .npy arrays are saved to
  --out_dir when applicable.

================================================================================
