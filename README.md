📂 Estrutura do Projeto
image-recs/
├─ data/
│  ├─ catalog/        # catálogo de imagens (produtos a serem recomendados)
│  └─ queries/        # imagens de teste/consulta
├─ outputs/           # embeddings, índices e metadados
├─ build_index.py     # script para gerar embeddings e índice
├─ recommend.py       # script de recomendação por linha de comando
├─ app.py             # (opcional) interface Streamlit
├─ requirements.txt   # dependências do projeto
└─ README.md

⚙️ Instalação

1. Clone o repositório e crie o ambiente virtual:

git clone <URL_DO_REPO>
cd image-recs
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

2. Instale as dependências:

pip install -r requirements.txt

3. Adicione suas imagens na pasta:

data/catalog/