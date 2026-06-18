These shell launch scripts and .env files were the original way to run training.
They have been superseded by the Python config registry system:

  OLD                            NEW EQUIVALENT
  ─────────────────────────────────────────────────────────────────
  train_ki_joint.sh              scripts/launch_ki.sh
  + env/ki.env                   + src/configs/ki_config.py

  train_ki_short_run.sh          scripts/launch_ki.sh
  + env/ki.env                   + src/configs/ki_config.py
  + env/ki_short_run.env           (config: ki_robotwin_shortrun)

  train_qwen_action.sh           scripts/launch_joint.sh
  + env/action.env               + src/configs/joint_config.py
  (MODE=action)
  OR
  train_qwen_action.sh           scripts/launch_ki.sh
  + env/ki.env                   + src/configs/ki_config.py
  (MODE=ki)

Kept here for reference in case the old values need to be recovered.
Do NOT re-add these to scripts/ — use the Python config system instead.
