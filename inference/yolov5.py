from typing import List

import os
import sys
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

from inference.base_detector import BaseDetector


class YoloV5(BaseDetector):
    def __init__(
        self,
        model_path: str = None,
    ):
        """
        Initialize detector

        Parameters
        ----------
        model_path : str, optional
            Path to model, by default None. If it's None, it will download the model with COCO weights
        """
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        print(self.device)

        if model_path:
            try:
                self.model = YOLO(model_path)
            except Exception:
                original_path = list(sys.path)
                try:
                    sys.path = [p for p in sys.path if p not in ("", os.getcwd())]
                    sys.modules.pop("models", None)
                    for k in list(sys.modules.keys()):
                        if k.startswith("models."):
                            sys.modules.pop(k, None)
                    self.model = torch.hub.load("ultralytics/yolov5", "custom", path=model_path)
                finally:
                    sys.path = original_path
        else:
            local_model = os.path.abspath(
                os.path.join(os.path.dirname(__file__), os.pardir, "yolov5n.pt")
            )
            if os.path.exists(local_model):
                try:
                    self.model = YOLO(local_model)
                except Exception:
                    self.model = YOLO("yolov5n.pt")
            else:
                self.model = YOLO("yolov5n.pt")

    def predict(self, input_image: List[np.ndarray]) -> pd.DataFrame:
        """
        Predicts the bounding boxes of the objects in the image

        Parameters
        ----------
        input_image : List[np.ndarray]
            List of input images

        Returns
        -------
        pd.DataFrame
            DataFrame containing the bounding boxes
        """

        # Try legacy/yolov5-pytorch-hub style call first
        try:
            result = self.model(input_image, size=640)
        except Exception:
            # Fallback for ultralytics v8 API
            try:
                result = self.model.predict(source=input_image, imgsz=640)
            except Exception:
                result = self.model(input_image)

        # Prefer pandas conversion if available
        try:
            return result.pandas().xyxy[0]
        except Exception:
            # Build DataFrame from ultralytics Results object
            try:
                r = result[0]
                boxes = getattr(r, "boxes", None)
                if boxes is None:
                    return pd.DataFrame()

                xyxy = boxes.xyxy.cpu().numpy()
                # confidences and classes may be attributes on boxes
                conf = None
                cls = None
                if hasattr(boxes, "conf"):
                    conf = boxes.conf.cpu().numpy()
                if hasattr(boxes, "cls"):
                    cls = boxes.cls.cpu().numpy()

                if conf is None:
                    # try column 4
                    conf = xyxy[:, 4] if xyxy.shape[1] > 4 else None
                if cls is None:
                    cls = xyxy[:, 5] if xyxy.shape[1] > 5 else None

                data = {
                    "xmin": xyxy[:, 0],
                    "ymin": xyxy[:, 1],
                    "xmax": xyxy[:, 2],
                    "ymax": xyxy[:, 3],
                }
                if conf is not None:
                    data["confidence"] = conf
                if cls is not None:
                    data["class"] = cls

                df = pd.DataFrame(data)
                # Add 'name' column mapping numeric classes to label names when possible
                if "class" in df.columns and "name" not in df.columns:
                    names = None
                    if hasattr(self, "model"):
                        names = getattr(self.model, "names", None)
                        if names is None and hasattr(self.model, "model"):
                            names = getattr(self.model.model, "names", None)

                    if names:
                        df["name"] = [names[int(c)] if int(c) in names else str(int(c)) for c in df["class"]]
                    else:
                        df["name"] = df["class"].apply(lambda c: str(int(c)))

                return df
            except Exception:
                return pd.DataFrame()
