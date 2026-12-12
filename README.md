# Dental Checkup System Using CNN

A TensorFlow/Keras CNN pipeline that identifies a dental image as one of five classes:

- `Caries`
- `Healthy_Teeth`
- `Fractured_Teeth`
- `Impacted_Teeth`
- `Infection`

## Workflow

1. `preprocess_image.py`
   - Reads images from `dataset/organized_original`
   - Converts them to RGB, pads/resizes to `224 x 224`
   - Removes exact duplicates and corrupt images
   - Saves clean images to `dataset/processed`

2. `split_dataset.py`
   - Creates stratified `train`, `validation`, and `test` folders in `dataset/dataset_split`
   - Default split: 70% train, 15% validation, 15% test

3. `train_cnn.py`
   - Trains a compact CNN with data augmentation
   - Uses class weights because the original classes are imbalanced
   - Validates during training
   - Evaluates on the test set
   - Saves the best model to `models/dental_cnn_model.keras`

4. `predict_image.py`
   - Loads a new case image
   - Applies the same image preparation used during preprocessing
   - Displays the predicted class and confidence

## Commands

All commands below are run from the project root.

### Run the full pipeline

```powershell
.\venv\Scripts\python.exe src\main.py --preprocess --force-split --epochs 15 --image "path\to\new\image.jpg"
```

If you do not want to preprocess again:

```powershell
.\venv\Scripts\python.exe src\main.py --force-split --epochs 15 --image "path\to\new\image.jpg"
```

### Run each step manually

```powershell
.\venv\Scripts\python.exe src\preprocess_image.py
.\venv\Scripts\python.exe src\split_dataset.py --force
.\venv\Scripts\python.exe src\train_cnn.py --epochs 15
.\venv\Scripts\python.exe src\predict_image.py --image "path\to\new\image.jpg"
```

To identify a folder of new images:

```powershell
.\venv\Scripts\python.exe src\predict_image.py --image "path\to\new_cases_folder"
```

To skip training and only run prediction:

```powershell
.\venv\Scripts\python.exe src\main.py --predict-only --image "path\to\new\image.jpg"
```

## Outputs

### Model

- `models/dental_cnn_model.keras`
- `models/class_labels.json`

### Results

- `results/dataset_split_summary.csv`
- `results/training_log.csv`
- `results/training_history.png`
- `results/test_classification_report.txt`
- `results/confusion_matrix.csv`
- `results/confusion_matrix.png`
- `results/training_summary.json`
- `results/prediction_results.csv`

## Notes

- Training uses CPU TensorFlow on native Windows. Reduce `--epochs` or increase `--batch-size` if needed.
- The model is trained from scratch, so no internet download or pretrained weights are required.
- `--force-split` is required when the split folders already contain files.
