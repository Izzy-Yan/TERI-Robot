# coral_service.py
import sys
import json
import cv2
import numpy as np
from pycoral.adapters import classify
from pycoral.utils.edgetpu import make_interpreter
from pycoral.utils.dataset import read_label_file

# Load your model and labels
MODEL_PATH = "mobilenet_v2_1.0_224_inat_bird_edgetpu.tflite"  # replace with your model
LABEL_PATH = "labels.txt"  # replace with your label file

interpreter = make_interpreter(MODEL_PATH)
interpreter.allocate_tensors()

labels = read_label_file(LABEL_PATH)

def predict(frame):
    # Resize to model input
    img = cv2.resize(frame, (224, 224))
    img = img.astype(np.uint8)
    classify.set_input(interpreter, img)
    interpreter.invoke()
    classes = classify.get_classes(interpreter, top_k=1)
    if classes:
        class_id = classes[0].id
        score = classes[0].score
        return {"label": labels.get(class_id, "unknown"), "score": float(score)}
    return {"label": "none", "score": 0.0}

# Loop to receive frames from stdin
for line in sys.stdin:
    try:
        data = json.loads(line)
        # For now we assume a placeholder, you can send frame info or preprocessed data
        # frame = np.array(data["frame"], dtype=np.uint8)
        # For testing, we just send a dummy response
        result = {"label": "dummy", "score": 1.0}
        print(json.dumps(result))
        sys.stdout.flush()
    except Exception as e:
        print(json.dumps({"error": str(e)}))
        sys.stdout.flush()
