import streamlit as st
import numpy as np
import pickle
from PIL import Image
import torch
import torch.nn as nn
from torchvision import models
from io import BytesIO
from pathlib import Path

@st.cache_resource
def load_backbone(device):
    weights = models.ResNet50_Weights.IMAGENET1K_V2
    net = models.resnet50(weights=weights)
    net.fc = nn.Identity()
    net.eval().to(device)
    preprocess = weights.transforms()
    return net, preprocess

@st.cache_resource
def load_index(index_dir="outputs"):
    embs = np.load(Path(index_dir) / "embeddings.npy")
    with open(Path(index_dir) / "paths.pkl", "rb") as f:
        paths = pickle.load(f)
    with open(Path(index_dir) / "nn.index.pkl", "rb") as f:
        nn_model = pickle.load(f)
    return embs, paths, nn_model

def embed_image_bytes(file, device, preprocess, net):
    img = Image.open(file).convert("RGB")
    x = preprocess(img).unsqueeze(0).to(device)
    with torch.no_grad():
        feat = net(x).cpu().numpy().squeeze()
    feat = feat / (np.linalg.norm(feat) + 1e-12)
    return img, feat.reshape(1, -1).astype(np.float32)

def main():
    st.title("Recomendação por Imagem (aparência)")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net, preprocess = load_backbone(device)
    embs, paths, nn_model = load_index()

    uploaded = st.file_uploader("Envie uma imagem de consulta", type=["jpg", "jpeg", "png", "webp"])
    topk = st.slider("Top-K", 1, 12, 6)

    if uploaded:
        img, q = embed_image_bytes(uploaded, device, preprocess, net)
        st.subheader("Consulta")
        st.image(img, width=250)

        dists, idxs = nn_model.kneighbors(q, n_neighbors=min(topk, len(paths)))
        sims = 1.0 - dists[0]

        st.subheader("Mais similares")
        for rank, (i, s) in enumerate(zip(idxs[0], sims), start=1):
            st.write(f"#{rank} – similaridade {s:0.3f}")
            st.image(paths[i], width=250, caption=paths[i])

if __name__ == "__main__":
    main()
