import os
import torch
from segment_anything_2.sam2.build_sam import build_sam2, build_sam2_video_predictor
from sam2.sam2_image_predictor import SAM2ImagePredictor
from argparse import Namespace

from segment_anything import sam_model_registry
from MedSAM.segment_anything.predictor import SamPredictor
# from SAM_Med2D.segment_anything import sam_model_registry
# from SAM_Med2D.segment_anything.predictor_sammed import SammedPredictor

args = Namespace()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
args.image_size = 256
args.encoder_adapter = True
args.sam_checkpoint = "sam-med2d_b.pth"

config_path = 'sam2_hiera_b+.yaml'
checkpoint_filename = 'segment_anything_2/sam2_hiera_base_plus.pt'

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class DinoV2Loader():
  def __init__(self):
    self.dinov2_model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14').to(device)
    print("DINOv2 model loaded.")

class MedSAMLoader():
  def __init__(self):
    self.med_sam_model = sam_model_registry["vit_b"](checkpoint="medsam_vit_b.pth").to(device)
    self.med_sam_predictor = SamPredictor(self.med_sam_model)
    print("MedSAM model loaded.")

class SAMMed2DLoader():
  def __init__(self):
    self.sam_med2d_model = sam_model_registry["vit_b"](args).to(device)
    self.sam_med2d_predictor = SammedPredictor(self.sam_med2d_model)

class PlaceholderSAM2:
    def __init__(self):
      self.sam2_model = build_sam2(config_file=config_path, ckpt_path=checkpoint_filename).to(device)
      self.sam2_predictor = SAM2ImagePredictor(self.sam2_model)
      self.sam2_predictor_video = build_sam2_video_predictor(
          config_file=config_path,
          ckpt_path=checkpoint_filename,
          device=device
      )
      self.sam2_model.eval()
      print("SAM2 model loaded.")

      # self.sam2_model.eval()
    #   finally:
    #     os.chdir(original_cwd)

    def load_config_model(self):
      with open(config_path, 'r') as cfg_file:
        model_cfg = yaml.safe_load(cfg_file)
      return model_cfg

    def predict(self, image, points=None, boxes=None, memory_features=None):
        print(f"SAM2 received image of shape: {image.shape}")
        if points is not None:
            print(f"  with point prompts: {points}")
        if boxes is not None:
            print(f"  with box prompts: {boxes.tolist()}")
        if memory_features is not None:
            print(f"  with {len(memory_features)} items in memory bank.")
        # In a real implementation, this would return a segmentation mask tensor
        return torch.zeros(image.shape[2:]) # Return a blank mask