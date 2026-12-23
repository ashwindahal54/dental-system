import torch

from app.ml.model import load_trained_model
from app.ml.preprocessing import preprocess_image

DISCLAIMER = (
    "AI-assisted screening result only. This prediction is not a medical diagnosis "
    "and must be reviewed by a qualified dental professional."
)


class PredictionModel:
    def __init__(self) -> None:
        self.model = None
        self.metadata: dict = {}

    def load(self) -> None:
        self.model, self.metadata = load_trained_model()

    @property
    def is_loaded(self) -> bool:
        return self.model is not None

    @property
    def class_names(self) -> list[str]:
        return self.metadata.get("class_names", [])

    @property
    def model_version(self) -> str:
        return self.metadata.get("model_version", "1.0")

    @torch.no_grad()
    def predict(self, content: bytes) -> dict:
        if not self.is_loaded:
            raise RuntimeError("Model is not loaded")

        tensor = preprocess_image(content, self.metadata["transform"]).to(self.metadata["device"])
        logits = self.model(tensor)
        probabilities = torch.sigmoid(logits).cpu().numpy()[0]
        thresholds = self.metadata["thresholds"]
        class_names = self.class_names

        prediction = {
            name: round(float(prob), 4) for name, prob in zip(class_names, probabilities)
        }
        detected = [
            name
            for name, prob, threshold in zip(class_names, probabilities, thresholds)
            if prob >= threshold
        ]
        return {
            "prediction": prediction,
            "detected_classes": detected,
            "model_version": self.model_version,
            "disclaimer": DISCLAIMER,
        }


prediction_model = PredictionModel()
