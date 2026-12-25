from pycoral.utils.edgetpu import make_interpreter
from pycoral.adapters import common, classify

class IntentClassifier:
    def __init__(self, model_path, label_path):
        self.interpreter = make_interpreter(model_path)
        self.interpreter.allocate_tensors()

        with open(label_path, "r") as f:
            self.labels = [line.strip() for line in f.readlines()]

    def predict(self, text: str) -> str:
        # Convert text ? fixed embedding (simple hash / tokenizer)
        vector = self.text_to_vector(text)

        common.set_input(self.interpreter, vector)
        self.interpreter.invoke()

        classes = classify.get_classes(self.interpreter, top_k=1)
        return self.labels[classes[0].id]

    def text_to_vector(self, text):
        # Simple, fast embedding (no tokenizer bloat)
        vec = [0] * 128
        for i, c in enumerate(text.encode("utf-8")[:128]):
            vec[i] = c / 255.0
        return vec
