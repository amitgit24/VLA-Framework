from pathlib import Path
# bypass mixtures.py (which eagerly validates all dataset roots) — construct directly
from ABot.dataloader.gr00t_lerobot.datasets import LeRobotSingleDataset
from ABot.dataloader.gr00t_lerobot.data_config import ROBOT_TYPE_CONFIG_MAP
from ABot.dataloader.gr00t_lerobot.embodiment_tags import EmbodimentTag

dp = Path.home() / ".cache/huggingface/lerobot/abot_smoke_robotwin"
cfg = ROBOT_TYPE_CONFIG_MAP["robotwin"]   # AgilexDataConfig
ds = LeRobotSingleDataset(
    dataset_path=dp,
    modality_configs=cfg.modality_config(),
    transforms=cfg.transform(),
    embodiment_tag=EmbodimentTag.NEW_EMBODIMENT,
    video_backend="torchvision_av",
    data_cfg={"lerobot_version": "v2.0", "video_backend": "torchvision_av"},
)
print("[load] len:", len(ds))
s = ds[0]
print("[load] keys:", sorted(s.keys()))
for k, v in s.items():
    shp = tuple(v.shape) if hasattr(v, "shape") else (type(v).__name__)
    print(f"   {k}: {shp}")
print("[load] ALL PASS")
