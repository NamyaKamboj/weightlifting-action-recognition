import json, torch, numpy as np, matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from src.models.stgcn import Model as STGCNModel
from src.data.dataset import Fit3DDataset
from torch.utils.data import DataLoader

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
LM = json.load(open('data/processed/label_map.json'))
NC = len(LM)
IDX_TO_LABEL = {v: k for k, v in LM.items()}

stgcn = STGCNModel(in_channels=2, num_class=NC,
                   graph_args={'layout':'ntu-rgb+d','strategy':'spatial'},
                   edge_importance_weighting=True).to(device)
stgcn.load_state_dict(torch.load('checkpoints/stgcn_clean_best_s0.pth', map_location=device))
stgcn.eval()

ds = Fit3DDataset('data/processed', 'test', training=False)
loader = DataLoader(ds, batch_size=16, shuffle=False)

ys, preds = [], []
with torch.no_grad():
    for x, y in loader:
        preds.extend(stgcn(x.to(device)).argmax(1).cpu().numpy())
        ys.extend(y.numpy())

cm = confusion_matrix(ys, preds)
fig, ax = plt.subplots(figsize=(12, 10))
disp = ConfusionMatrixDisplay(cm, display_labels=[IDX_TO_LABEL[i] for i in range(NC)])
disp.plot(ax=ax, cmap='Blues', xticks_rotation=90, colorbar=False)
plt.tight_layout()
plt.savefig('assets/fig_confusion.png', dpi=120, bbox_inches='tight')
print("saved")