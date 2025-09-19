from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import torch
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import io
import pickle

app = FastAPI(title="Pest Detection API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

try:
    obj = torch.load("Model.pkl", map_location="cpu")
except Exception:
    with open("Model.pkl", "rb") as f:
        obj = pickle.load(f)

net = models.resnet50(pretrained=False)
num_ftrs = net.fc.in_features
net.fc = torch.nn.Linear(num_ftrs, 102)

if isinstance(obj, dict) and "state_dict" in obj:
    net.load_state_dict(obj["state_dict"])
elif isinstance(obj, dict):
    net.load_state_dict(obj)
else:
    net = obj

model = net
model.eval()

class_names = [
    "rice leaf roller", "rice leaf caterpillar", "paddy stem maggot", "asiatic rice borer",
    "yellow rice borer", "rice gall midge", "Rice Stemfly", "brown plant hopper",
    "white backed plant hopper", "small brown plant hopper", "rice water weevil",
    "rice leafhopper", "grain spreader thrips", "rice shell pest", "grub", "mole cricket",
    "wireworm", "white margined moth", "black cutworm", "large cutworm", "yellow cutworm",
    "red spider", "corn borer", "army worm", "aphids", "Potosiabre vitarsis", "peach borer",
    "english grain aphid", "green bug", "bird cherry-oataphid", "wheat blossom midge",
    "penthaleus major", "longlegged spider mite", "wheat phloeothrips", "wheat sawfly",
    "cerodonta denticornis", "beet fly", "flea beetle", "cabbage army worm", "beet army worm",
    "Beet spot flies", "meadow moth", "beet weevil", "sericaorient alismots chulsky",
    "alfalfa weevil", "flax budworm", "alfalfa plant bug", "tarnished plant bug", "Locustoidea",
    "lytta polita", "legume blister beetle", "blister beetle", "therioaphis maculata Buckton",
    "odontothrips loti", "Thrips", "alfalfa seed chalcid", "Pieris canidia", "Apolygus lucorum",
    "Limacodidae", "Viteus vitifoliae", "Colomerus vitis", "Brevipoalpus lewisi McGregor",
    "oides decempunctata", "Polyphagotars onemus latus", "Pseudococcus comstocki Kuwana",
    "parathrene regalis", "Ampelophaga", "Lycorma delicatula", "Xylotrechus", "Cicadella viridis",
    "Miridae", "Trialeurodes vaporariorum", "Erythroneura apicalis", "Papilio xuthus",
    "Panonchus citri McGregor", "Phyllocoptes oleiverus ashmead", "Icerya purchasi Maskell",
    "Unaspis yanonensis", "Ceroplastes rubens", "Chrysomphalus aonidum", "Parlatoria zizyphus Lucus",
    "Nipaecoccus vastalor", "Aleurocanthus spiniferus", "Tetradacus c Bactrocera minax",
    "Dacus dorsalis(Hendel)", "Bactrocera tsuneonis", "Prodenia litura", "Adristyrannus",
    "Phyllocnistis citrella Stainton", "Toxoptera citricidus", "Toxoptera aurantii",
    "Aphis citricola Vander Goot", "Scirtothrips dorsalis Hood", "Dasineura sp",
    "Lawana imitata Melichar", "Salurnis marginella Guerr", "Deporaus marginatus Pascoe",
    "Chlumetia transversa", "Mango flat beak leafhopper", "Rhytidodera bowrinii white",
    "Sternochetus frigidus", "Cicadellidae"
]

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

@app.post("/predict/")
async def predict(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        img_t = transform(image).unsqueeze(0)
        with torch.no_grad():
            outputs = model(img_t)
            if isinstance(outputs, (list, tuple)):
                outputs = outputs[0]
            if not torch.is_tensor(outputs):
                return JSONResponse(content={"error": f"Model returned {type(outputs)}"}, status_code=500)
            probs = torch.nn.functional.softmax(outputs, dim=1)[0]
            conf, predicted_class = torch.max(probs, 0)
        return {"class": class_names[int(predicted_class.item())], "confidence": float(conf.item())}
    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
