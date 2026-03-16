"""Configurações centralizadas do projeto Plant Disease Detector."""

from pathlib import Path

# Paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATASET_DIR = DATA_DIR / "PlantVillage"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "best_model.pth"

# Hiperparâmetros de treinamento
BATCH_SIZE = 32
LEARNING_RATE = 1e-4
NUM_EPOCHS = 30
EARLY_STOPPING_PATIENCE = 5
NUM_WORKERS = 4
TRAIN_SPLIT = 0.8
VAL_SPLIT = 0.1
TEST_SPLIT = 0.1

# Imagem
IMAGE_SIZE = 224
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

# Modelo
MODEL_NAME = "resnet50"  # resnet50 | efficientnet_b0 | mobilenet_v2
PRETRAINED = True

# Mapeamento de doenças para metadados (patógeno, sintomas, tratamento)
DISEASE_METADATA = {
    "Apple___Apple_scab": {
        "planta": "Maçã",
        "doenca": "Sarna da macieira",
        "patogeno": "Fungo (Venturia inaequalis)",
        "sintomas": ["manchas oliváceas nas folhas", "lesões escuras nos frutos", "deformação foliar"],
        "tratamento": "Aplicar fungicida à base de captan ou mancozeb. Remover folhas caídas. Podar para melhorar ventilação.",
    },
    "Apple___Black_rot": {
        "planta": "Maçã",
        "doenca": "Podridão negra",
        "patogeno": "Fungo (Botryosphaeria obtusa)",
        "sintomas": ["manchas foliares marrons com bordas roxas", "necrose em frutos", "cancros em ramos"],
        "tratamento": "Remover frutos mumificados e ramos infectados. Aplicar fungicida cúprico na dormência.",
    },
    "Apple___Cedar_apple_rust": {
        "planta": "Maçã",
        "doenca": "Ferrugem do cedro",
        "patogeno": "Fungo (Gymnosporangium juniperi-virginianae)",
        "sintomas": ["manchas amarelo-alaranjadas nas folhas", "galhas em juníperos", "lesões em frutos"],
        "tratamento": "Remover juníperos próximos. Aplicar fungicida à base de miclobutanil.",
    },
    "Apple___healthy": {
        "planta": "Maçã",
        "doenca": "Saudável",
        "patogeno": "Nenhum",
        "sintomas": [],
        "tratamento": "Planta saudável. Manter boas práticas de manejo.",
    },
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": {
        "planta": "Milho",
        "doenca": "Mancha de Cercospora",
        "patogeno": "Fungo (Cercospora zeae-maydis)",
        "sintomas": ["manchas retangulares cinzas", "necrose foliar", "amarelamento"],
        "tratamento": "Rotação de culturas. Aplicar fungicida estrobirulina. Usar híbridos resistentes.",
    },
    "Corn_(maize)___Common_rust_": {
        "planta": "Milho",
        "doenca": "Ferrugem comum",
        "patogeno": "Fungo (Puccinia sorghi)",
        "sintomas": ["pústulas marrom-avermelhadas nas folhas", "amarelamento", "necrose em infecções severas"],
        "tratamento": "Usar híbridos resistentes. Aplicar fungicida triazol em infecções precoces.",
    },
    "Corn_(maize)___Northern_Leaf_Blight": {
        "planta": "Milho",
        "doenca": "Helmintosporiose",
        "patogeno": "Fungo (Exserohilum turcicum)",
        "sintomas": ["lesões elípticas longas cinza-esverdeadas", "necrose foliar", "murcha parcial"],
        "tratamento": "Rotação de culturas. Aplicar fungicida à base de azoxistrobina.",
    },
    "Corn_(maize)___healthy": {
        "planta": "Milho",
        "doenca": "Saudável",
        "patogeno": "Nenhum",
        "sintomas": [],
        "tratamento": "Planta saudável. Manter boas práticas de manejo.",
    },
    "Grape___Black_rot": {
        "planta": "Uva",
        "doenca": "Podridão negra",
        "patogeno": "Fungo (Guignardia bidwellii)",
        "sintomas": ["manchas marrons circulares nas folhas", "necrose em bagas", "mumificação dos frutos"],
        "tratamento": "Remover frutos mumificados. Aplicar fungicida mancozeb antes da floração.",
    },
    "Grape___Esca_(Black_Measles)": {
        "planta": "Uva",
        "doenca": "Esca (Sarampo negro)",
        "patogeno": "Fungo (Phaeomoniella chlamydospora)",
        "sintomas": ["manchas intervenais nas folhas", "necrose marginal", "estrias escuras no lenho"],
        "tratamento": "Podar ramos infectados. Proteger feridas de poda com pasta fungicida.",
    },
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": {
        "planta": "Uva",
        "doenca": "Queima foliar",
        "patogeno": "Fungo (Pseudocercospora vitis)",
        "sintomas": ["manchas angulares marrom-avermelhadas", "necrose foliar", "desfolha precoce"],
        "tratamento": "Aplicar fungicida cúprico. Melhorar circulação de ar na parreira.",
    },
    "Grape___healthy": {
        "planta": "Uva",
        "doenca": "Saudável",
        "patogeno": "Nenhum",
        "sintomas": [],
        "tratamento": "Planta saudável. Manter boas práticas de manejo.",
    },
    "Potato___Early_blight": {
        "planta": "Batata",
        "doenca": "Pinta preta",
        "patogeno": "Fungo (Alternaria solani)",
        "sintomas": ["manchas concêntricas marrons nas folhas", "necrose foliar", "amarelamento"],
        "tratamento": "Aplicar fungicida clorotalonil. Rotação de culturas. Evitar irrigação por aspersão.",
    },
    "Potato___Late_blight": {
        "planta": "Batata",
        "doenca": "Requeima",
        "patogeno": "Oomiceto (Phytophthora infestans)",
        "sintomas": ["manchas aquosas nas folhas", "mofo branco na face inferior", "necrose rápida"],
        "tratamento": "Aplicar fungicida metalaxil + mancozeb. Destruir plantas voluntárias. Evitar excesso de umidade.",
    },
    "Potato___healthy": {
        "planta": "Batata",
        "doenca": "Saudável",
        "patogeno": "Nenhum",
        "sintomas": [],
        "tratamento": "Planta saudável. Manter boas práticas de manejo.",
    },
    "Tomato___Bacterial_spot": {
        "planta": "Tomate",
        "doenca": "Mancha bacteriana",
        "patogeno": "Bactéria (Xanthomonas vesicatoria)",
        "sintomas": ["manchas aquosas pequenas nas folhas", "lesões elevadas nos frutos", "desfolha"],
        "tratamento": "Aplicar bactericida cúprico. Usar sementes certificadas. Evitar irrigação por aspersão.",
    },
    "Tomato___Early_blight": {
        "planta": "Tomate",
        "doenca": "Pinta preta",
        "patogeno": "Fungo (Alternaria solani)",
        "sintomas": ["manchas concêntricas marrons", "amarelamento ao redor das lesões", "necrose foliar"],
        "tratamento": "Aplicar fungicida clorotalonil ou mancozeb. Rotação de culturas.",
    },
    "Tomato___Late_blight": {
        "planta": "Tomate",
        "doenca": "Requeima",
        "patogeno": "Oomiceto (Phytophthora infestans)",
        "sintomas": ["manchas aquosas irregulares", "mofo branco na face inferior", "necrose rápida do tecido"],
        "tratamento": "Aplicar fungicida metalaxil. Destruir restos culturais. Melhorar drenagem.",
    },
    "Tomato___Leaf_Mold": {
        "planta": "Tomate",
        "doenca": "Mofo foliar",
        "patogeno": "Fungo (Passalora fulva)",
        "sintomas": ["manchas amarelas na face superior", "mofo oliváceo na face inferior", "murcha foliar"],
        "tratamento": "Melhorar ventilação na estufa. Aplicar fungicida à base de cobre. Reduzir umidade.",
    },
    "Tomato___Septoria_leaf_spot": {
        "planta": "Tomate",
        "doenca": "Septoriose",
        "patogeno": "Fungo (Septoria lycopersici)",
        "sintomas": ["manchas foliares circulares com centro cinza", "necrose central", "amarelamento"],
        "tratamento": "Aplicar fungicida à base de cobre. Remover folhas infectadas. Melhorar circulação de ar.",
    },
    "Tomato___Spider_mites Two-spotted_spider_mite": {
        "planta": "Tomate",
        "doenca": "Ácaro rajado",
        "patogeno": "Ácaro (Tetranychus urticae)",
        "sintomas": ["pontuações amareladas nas folhas", "teias finas na face inferior", "bronzeamento foliar"],
        "tratamento": "Aplicar acaricida abamectina. Manter umidade adequada. Usar controle biológico com Phytoseiulus.",
    },
    "Tomato___Target_Spot": {
        "planta": "Tomate",
        "doenca": "Mancha alvo",
        "patogeno": "Fungo (Corynespora cassiicola)",
        "sintomas": ["manchas concêntricas com anéis", "necrose foliar", "lesões em frutos"],
        "tratamento": "Aplicar fungicida estrobirulina. Rotação de culturas. Remover restos culturais.",
    },
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": {
        "planta": "Tomate",
        "doenca": "Vírus do enrolamento amarelo",
        "patogeno": "Vírus (TYLCV) — transmitido por mosca-branca",
        "sintomas": ["enrolamento foliar para cima", "amarelamento intenso", "nanismo da planta"],
        "tratamento": "Controlar mosca-branca com inseticida imidacloprido. Usar variedades resistentes. Eliminar plantas infectadas.",
    },
    "Tomato___Tomato_mosaic_virus": {
        "planta": "Tomate",
        "doenca": "Mosaico do tomateiro",
        "patogeno": "Vírus (ToMV)",
        "sintomas": ["mosaico verde claro/escuro nas folhas", "deformação foliar", "redução de crescimento"],
        "tratamento": "Eliminar plantas infectadas. Desinfetar ferramentas. Usar sementes certificadas livres de vírus.",
    },
    "Tomato___healthy": {
        "planta": "Tomate",
        "doenca": "Saudável",
        "patogeno": "Nenhum",
        "sintomas": [],
        "tratamento": "Planta saudável. Manter boas práticas de manejo.",
    },
}

# Fallback para classes não mapeadas
DEFAULT_METADATA = {
    "planta": "Desconhecida",
    "doenca": "Não identificada",
    "patogeno": "Não determinado",
    "sintomas": ["sintomas não catalogados"],
    "tratamento": "Consulte um agrônomo para diagnóstico presencial.",
}
