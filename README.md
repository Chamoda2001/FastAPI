# Iris Flower Classification API

This API provides classification of iris flowers into three species (setosa, versicolor, virginica) based on four features: sepal length, sepal width, petal length, and petal width.

## Model Details
- Algorithm: Random Forest Classifier
- Accuracy: ~96% (on test set)

## API Endpoints

### Health Check
- `GET /` - Returns API status

### Prediction
- `POST /predict` - Accepts iris features and returns species prediction
  - Input: JSON with sepal_length, sepal_width, petal_length, petal_width
  - Output: Predicted species with confidence score

### Model Information
- `GET /model-info` - Returns model metadata

## How to Run

1. Install dependencies:
```bash
pip install -r requirements.txtaS