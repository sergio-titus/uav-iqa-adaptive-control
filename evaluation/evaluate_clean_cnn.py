#!/usr/bin/env python3

from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

DATASET = Path("/mnt/d/Downloads/potato_cnn_test")

WEIGHTS = Path("models/cnn/potato_cnn_best.pth")
CLASSES_JSON = Path("models/cnn/potato_cnn_classes.json")

classes = json.loads(CLASSES_JSON.read_text())

checkpoint = torch.load(WEIGHTS, map_location="cpu")

arch = checkpoint.get("architecture", "efficientnet_b0")

model = getattr(models, arch)(weights=None)

model.classifier[1] = nn.Linear(
    model.classifier[1].in_features,
    len(classes),
)

model.load_state_dict(
    checkpoint.get("state_dict", checkpoint)
)

model.eval()

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485,0.456,0.406],
        [0.229,0.224,0.225]
    )
])

rows=[]

for gt in classes:

    folder = DATASET/gt

    if not folder.exists():
        continue

    for image in sorted(folder.iterdir()):

        if image.suffix.lower() not in (
            ".jpg",".jpeg",".png",".bmp",".tif",".tiff",".webp"
        ):
            continue

        img = Image.open(image).convert("RGB")

        x = transform(img).unsqueeze(0)

        with torch.no_grad():
            prob = torch.softmax(model(x),1)[0].numpy()

        pred = classes[int(np.argmax(prob))]

        rows.append({
            "image":str(image),
            "ground_truth":gt,
            "prediction":pred,
            "confidence":float(prob.max()),
            "correct":pred==gt
        })

df=pd.DataFrame(rows)

out="evaluation/clean_baselines/cnn_clean_predictions.csv"

Path("evaluation/clean_baselines").mkdir(
    parents=True,
    exist_ok=True
)

df.to_csv(out,index=False)

print(df.groupby("ground_truth")["correct"].mean()*100)

print()

print("Overall accuracy:",
      round(df.correct.mean()*100,2),
      "%")

print()

print("Saved:",out)
