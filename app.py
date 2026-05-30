from flask import Flask, request, jsonify
from PIL import Image
import torch
import torchvision
from torchvision import models, transforms
import numpy as np

app = Flask(__name__)

# Load pre-trained model
model = models.densenet121(pretrained=True)
model.eval()

transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

@app.route('/analyze', methods=['POST'])
def analyze_image():
    image_file = request.files['image']
    image = Image.open(image_file)
    image = transform(image)
    image = image.unsqueeze(0)
    output = model(image)
    _, predicted = torch.max(output, 1)
    report = generate_report(predicted.item())
    return jsonify({'report': report})

def generate_report(class_id):
    # This function generates a report based on the class id
    # For demonstration purposes, it returns a dummy report
    return 'This is a report for class ' + str(class_id)

if __name__ == '__main__':
    app.run(debug=True)