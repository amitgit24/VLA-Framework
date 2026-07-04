import numpy as np, torch
from ABot.model.framework.base_framework import baseframework

CKPT = "checkpoint_robotwin/checkpoints/steps_125000_pytorch_model.pt"
print("[infer] loading policy from", CKPT, flush=True)
vla = baseframework.from_pretrained(CKPT).to("cuda").eval()
print("[infer] model loaded", flush=True)

H = W = 224
example = {
    "lang": "handover the block",
    "image": [np.random.randint(0,256,(H,W,3),np.uint8) for _ in range(3)],  # head,left,right
}
with torch.no_grad():
    out = vla.predict_action(examples=[example], do_sample=False, use_ddim=True, num_ddim_steps=10)
na = np.asarray(out["normalized_actions"])
print("[infer] PREDICT OK -> normalized_actions shape", na.shape)
print("[infer] ALL PASS")
