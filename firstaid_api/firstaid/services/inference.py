import io
import os
from typing import Optional, List, Tuple

from PIL import Image

from django.conf import settings
from ..models import InjuryCategories

TORCH_OK = True
try:
    import torch
    import torch.nn.functional as F
    from torchvision import transforms
except Exception as e:
    TORCH_OK = False
    torch = None
    F = None
    transforms = None

MODEL_SINGLETON = None

def get_class_index_map() -> Tuple[List[str], List[str]]:
    # Returns (injury_ids, injury_names) lists in a stable order.
    # IMPORTANT: The order MUST match the order used during training.
    qs = InjuryCategories.objects.order_by("injury_name").values_list("injury_id", "injury_name")
    ids = [q[0] for q in qs]
    names = [q[1] for q in qs]
    return ids, names

def load_model(num_classes: int):
    global MODEL_SINGLETON
    if not TORCH_OK:
        return None, "PyTorch is not installed. Install 'torch' and 'torchvision' to enable image inference."

    if MODEL_SINGLETON is not None:
        return MODEL_SINGLETON, None

    from ..ml.enhanced_cnn import EnhancedCNN  # local import

    model_path = os.path.join(settings.BASE_DIR, "firstaid", "ml", "checkpoints", "enhanced_cnn.pt")
    if not os.path.exists(model_path):
        return None, f"Model weights not found at {model_path}. Train the model and save weights there."

    device = torch.device("cpu")
    model = EnhancedCNN(num_classes=num_classes)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    MODEL_SINGLETON = model
    return MODEL_SINGLETON, None

def preprocess_image(file) -> Optional["torch.Tensor"]:
    if not TORCH_OK:
        return None
    img = Image.open(file).convert("RGB")
    t = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return t(img).unsqueeze(0)  # [1,3,224,224]

def predict_logits(model, tensor):
    # Returns logits tensor [1, num_classes]
    import torch
    with torch.no_grad():
        logits = model(tensor)
    return logits

def to_probs(logits):
    import torch.nn.functional as F
    return F.softmax(logits, dim=1).squeeze(0)  # [num_classes]

def fuse_probs(image_probs, text_probs, alpha=0.6):
    # image_probs, text_probs are 1D tensors or lists of floats of same length.
    if image_probs is None and text_probs is None:
        return None
    import torch
    if image_probs is None:
        return torch.tensor(text_probs)
    if text_probs is None:
        return torch.tensor(image_probs)
    ip = torch.tensor(image_probs)
    tp = torch.tensor(text_probs)
    return alpha * ip + (1 - alpha) * tp
