import argparse
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torchvision import models
import pickle

def load_backbone(device: str = "cpu"):
    weights = models.ResNet50_Weights.IMAGENET1K_V2
    net = models.resnet50(weights=weights)
    net.fc = nn.Identity()
    net.eval().to(device)
    preprocess = weights.transforms()
    return net, preprocess

@torch.no_grad()
def embed_image(img_path: Path, device: str = "cpu"):
    net, preprocess = load_backbone(device)
    img = Image.open(img_path).convert("RGB")
    x = preprocess(img).unsqueeze(0).to(device)
    feat = net(x).cpu().numpy().squeeze()
    feat = feat / (np.linalg.norm(feat) + 1e-12)
    return feat.astype(np.float32)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--query", required=True, help="Caminho da imagem de consulta")
    ap.add_argument("--index_dir", default="outputs", help="Pasta com embeddings/índice")
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    index_dir = Path(args.index_dir)

    # Carrega índice e metadados
    embs = np.load(index_dir / "embeddings.npy")
    with open(index_dir / "paths.pkl", "rb") as f:
        paths = pickle.load(f)
    with open(index_dir / "nn.index.pkl", "rb") as f:
        nn_model = pickle.load(f)

    q = embed_image(Path(args.query), device=args.device).reshape(1, -1)
    dists, idxs = nn_model.kneighbors(q, n_neighbors=min(args.topk, len(paths)))
    # dists é distância cosseno (0 = idêntico). Similaridade = 1 - dist
    sims = 1.0 - dists[0]
    results = [(paths[i], float(sims[j])) for j, i in enumerate(idxs[0])]

    print("\nTop similares:")
    for p, s in results:
        print(f"{s:0.4f}  {p}")

if __name__ == "__main__":
    main()
