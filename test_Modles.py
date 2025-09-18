from ultralytics import YOLO
import matplotlib.pyplot as plt

# ====== LOAD MODEL ======
model = YOLO(r"models/yolo5_last.pt")  # đổi đường dẫn model của bạn

# ====== VALIDATION ======
results = model.val(data=r"training\tennis-ball-detection-6\data.yaml", split="val", imgsz=640, batch=16)

# ====== IN KẾT QUẢ ======
precision = results.results_dict['metrics/precision(B)']
recall    = results.results_dict['metrics/recall(B)']
map50     = results.results_dict['metrics/mAP50(B)']
map5095   = results.results_dict['metrics/mAP50-95(B)']

print(f"📊 Precision   : {precision:.3f}")
print(f"📊 Recall      : {recall:.3f}")
print(f"📊 mAP@0.5     : {map50:.3f}")
print(f"📊 mAP@0.5:0.95: {map5095:.3f}")

# ====== VẼ BIỂU ĐỒ ======
metrics = ['Precision', 'Recall', 'mAP50', 'mAP50-95']
values = [precision, recall, map50, map5095]

plt.bar(metrics, values, color="skyblue")
plt.title("Model Evaluation Metrics")
plt.ylim(0,1)
plt.show()
