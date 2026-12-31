import jittor as jt
from ..utils.load_model import load_model, inference_lock


class AppearanceExtractor:
    def __init__(self, model_path, device="cuda"):
        kwargs = {
            "module_name": "AppearanceFeatureExtractor",
        }
        self.model, self.model_type = load_model(model_path, device=device, **kwargs)
        self.device = device

    def __call__(self, image):
        """
        image: np.ndarray, shape (1, 3, 256, 256), float32, range [0, 1]
        """
        if self.model_type == "onnx":
            pred = self.model.run(None, {"image": image})[0]
        elif self.model_type == "tensorrt":
            self.model.setup({"image": image})
            self.model.infer()
            pred = self.model.buffer["pred"][0].copy()
        elif self.model_type == "jittor":
            with inference_lock, jt.no_grad():
                pred = self.model(jt.array(image)).float().numpy()
        else:
            raise ValueError(f"Unsupported model type: {self.model_type}")
        return pred
