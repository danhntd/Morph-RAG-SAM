import os
import sys

import torch
from argparse import Namespace

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Local clone of https://github.com/OpenGVLab/SAM-Med2D and its checkpoint (see README).
SAM_MED2D_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "SAM_Med2D")
SAM_MED2D_CHECKPOINT = "sam-med2d_b.pth"


def _import_sam_med2d():
    """
    Imports SAM-Med2D's own `segment_anything` package.

    SAM-Med2D is not pip-installable and refers to itself as `segment_anything`, so its
    folder has to be on sys.path while importing. It is removed again afterwards because
    the folder also contains a `utils.py` that would clash with ours.
    """
    if not os.path.isdir(os.path.join(SAM_MED2D_DIR, "segment_anything")):
        raise FileNotFoundError(
            f"SAM-Med2D not found at {SAM_MED2D_DIR}. Clone it with:\n"
            "  git clone https://github.com/OpenGVLab/SAM-Med2D.git SAM_Med2D"
        )
    sys.path.insert(0, SAM_MED2D_DIR)
    try:
        from segment_anything import sam_model_registry
        from segment_anything.predictor_sammed import SammedPredictor
    finally:
        sys.path.remove(SAM_MED2D_DIR)
    return sam_model_registry, SammedPredictor


class DinoV2Loader():
  def __init__(self):
    self.dinov2_model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14').to(device)
    print("DINOv2 model loaded.")


class SAMMed2DLoader():
  def __init__(self, checkpoint=SAM_MED2D_CHECKPOINT):
    sam_model_registry, SammedPredictor = _import_sam_med2d()

    # Build without a checkpoint and load the weights here: SAM-Med2D calls torch.load
    # without weights_only=False, which fails on this checkpoint from PyTorch 2.6 on.
    args = Namespace(image_size=256, encoder_adapter=True, sam_checkpoint=None)
    self.sam_med2d_model = sam_model_registry["vit_b"](args)
    state_dict = torch.load(checkpoint, map_location="cpu", weights_only=False)
    self.sam_med2d_model.load_state_dict(state_dict["model"])
    self.sam_med2d_model.to(device).eval()

    self.sam_med2d_predictor = SammedPredictor(self.sam_med2d_model)
    print("SAM-Med2D model loaded.")
