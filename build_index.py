import argparse
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torchvision import models, transforms
from tqdm import tqdm
import pickle
from sklearn.neighbors import NearestNeighbors

# --------- Config ----------
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def load_backbone(device: str = "cpu"):
    # ResNet50 pré-treinada no ImageNet
    weights = models.ResNet50_Weights.IMAGENET1K_V2
    net = models.resnet50(weights=weights)
    # "Tira" a última camada de classificação -> embeddings de 2048D
    net.fc = nn.Identity()
    net.eval().to(device)
    # Transforms recomendados pelo próprio weights
    preprocess = weights.transforms()
    return net, preprocess

def iter_image_paths(root: Path):
    for p in sorted(root.rglob("*")):
        if p.suffix.lower() in IMG_EXTS:
            yield p

@torch.no_grad()
def embed_folder(folder: Path, device: str = "cpu"):
    net, preprocess = load_backbone(device)
    paths = []
    embs = []

    for img_path in tqdm(list(iter_image_paths(folder)), desc=f"Indexando {folder.name}"):
        try:
            img = Image.open(img_path).convert("RGB")
            x = preprocess(img).unsqueeze(0).to(device)  # [1, 3, H, W]
            feat = net(x).cpu().numpy().squeeze()        # [2048]
            # Normaliza L2 para facilitar similaridade cosseno
            feat = feat / (np.linalg.norm(feat) + 1e-12)
            embs.append(feat)
            paths.append(str(img_path))
        except Exception as e:
            print(f"[WARN] Falha em {img_path}: {e}")

    embs = np.vstack(embs) if len(embs) else np.empty((0, 2048), dtype=np.float32)
    return embs.astype(np.float32), paths

def build_nn(embs: np.ndarray):
    # Similaridade cosseno = usar métrica 'cosine'
    nn_model = NearestNeighbors(metric="cosine", algorithm="auto")
    nn_model.fit(embs)
    return nn_model

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalog_dir", type=str, default="data/catalog", help="Pasta com as imagens do catálogo")
    ap.add_argument("--out_dir", type=str, default="outputs", help="Onde salvar o índice")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    catalog_dir = Path(args.catalog_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    embs, paths = embed_folder(catalog_dir, device=args.device)

    # Salva embeddings e caminhos
    np.save(out_dir / "embeddings.npy", embs)
    with open(out_dir / "paths.pkl", "wb") as f:
        pickle.dump(paths, f)

    # Treina índice de vizinhos
    nn_model = build_nn(embs)
    with open(out_dir / "nn.index.pkl", "wb") as f:
        pickle.dump(nn_model, f)

    print(f"[OK] {len(paths)} imagens indexadas.")
    print(f"[OK] Saídas em: {out_dir.resolve()}")

if __name__ == "__main__":
    main()
