# Dental Image Classification System Using CNN

## 1. Project Overview

Build a complete AI-powered Dental Image Classification System using Convolutional Neural Networks (CNN).

The application should allow authenticated users to upload dental images (JPG format), analyze them using a trained deep learning model, and identify the presence of dental conditions among five predefined classes.

The project must have:

- **Frontend:** React.js
- **Backend:** Python FastAPI
- **Machine Learning:** CNN (Convolutional Neural Network)
- **Deep Learning Framework:** PyTorch
- **Database:** PostgreSQL
- **Authentication:** JWT-based authentication
- **Image Processing:** OpenCV and Pillow

The system should have a modern, professional, responsive UI with a clean dashboard and an intuitive image-analysis interface.

The primary objective is to achieve the highest possible classification performance, targeting approximately 90% or higher where supported by the dataset.

Do not implement unnecessary model comparisons or complicated machine-learning pipelines. Keep the implementation simple, maintainable, and production-oriented.

---

## 2. Dataset Information

The dataset is available in the following directory structure:

```text
dataset/
├── original/
│   ├── Caries/                 # 119 JPG images
│   ├── Fractured_Teeth/        # 13 JPG images
│   ├── Healthy_Teeth/          # 223 JPG images
│   ├── Impacted_Teeth/         # 87 JPG images
│   └── Infection/              # 23 JPG images
│
└── augmented/
    ├── train/
    │   ├── images/             # 558 images
    │   └── labels/             # 558 YOLO annotation files
    │
    ├── valid/
    │   ├── images/             # 23 images
    │   └── labels/             # 23 YOLO annotation files
    │
    └── test/
        ├── images/             # 23 images
        └── labels/             # 23 YOLO annotation files
```

### Original Dataset Distribution

| Class | Original Images |
|---|---:|
| Caries | 119 |
| Fractured_Teeth | 13 |
| Healthy_Teeth | 223 |
| Impacted_Teeth | 87 |
| Infection | 23 |
| **Total** | **465** |

### Dataset Requirements

1. Inspect the original dataset and existing augmented dataset before training.
2. Understand the YOLO annotation format and determine whether the annotations represent image-level labels or object-level bounding boxes.
3. Do not blindly treat YOLO bounding-box annotations as image-level multilabel annotations.
4. Determine whether the intended task is:
   - Multiclass classification: one class per image.
   - Multilabel classification: multiple dental conditions can exist in one image.
5. Implement the correct output layer and loss function based on the actual annotation semantics.
6. If multiple labels can apply to one image, implement multilabel classification using:
   - Sigmoid activation.
   - Binary Cross Entropy with Logits Loss (`BCEWithLogitsLoss`).
7. If exactly one label applies to each image, use:
   - Softmax activation.
   - Cross Entropy Loss.
8. Ensure that all five classes are supported.
9. Handle the severe class imbalance, particularly Fractured_Teeth and Infection.

---

## 3. CNN Model Development

Develop a CNN-based image classification model using PyTorch.

### Model Requirements

1. Use a pretrained CNN architecture with transfer learning.
2. Prefer EfficientNet-B0 as the initial architecture.
3. Replace the final classification layer to support the five dental classes.
4. Fine-tune the network using the available dental dataset.
5. Use ImageNet pretrained weights.
6. Implement appropriate image preprocessing and normalization.
7. Resize images to a consistent input size, preferably 224 × 224.
8. Implement data augmentation to improve generalization.

### Data Augmentation

Use suitable transformations such as:

- Random horizontal flipping where anatomically appropriate.
- Random rotation.
- Random resized cropping.
- Brightness and contrast adjustment.
- Small-scale geometric transformations.
- Normalization.

Avoid aggressive transformations that change the actual dental characteristics or produce unrealistic dental images.

### Class Imbalance Handling

The dataset is significantly imbalanced.

Implement suitable techniques:

- Class-weighted loss.
- Weighted sampling where appropriate.
- Controlled augmentation of minority classes.
- Ensure all classes are represented during training.

Do not simply duplicate images to increase the dataset size.

### Data Leakage Prevention

This is particularly important.

1. Split the original images into training, validation, and test datasets before generating augmented versions.
2. Ensure augmented versions of the same original image never appear across different splits.
3. Use stratified splitting where possible.
4. Keep the test dataset independent and untouched during training and hyperparameter tuning.
5. If the existing YOLO dataset contains augmented versions of original images, inspect and identify their source images before reusing them.
6. If image provenance cannot be established, create a clean split from the original dataset.

### Training Configuration

Implement:

- Early stopping.
- Learning rate scheduling.
- AdamW optimizer.
- Suitable batch size depending on available hardware.
- Model checkpointing.
- Best validation checkpoint saving.
- Training and validation loss tracking.
- Training and validation metric tracking.

### Model Performance Target

Target approximately 90% or higher performance if the dataset supports it.

Prioritize:

- Macro F1-score.
- Micro F1-score.
- Precision.
- Recall.
- Per-class performance.
- Exact Match Ratio for multilabel classification.
- Hamming Loss for multilabel classification.

Do not optimize only for overall accuracy because the dataset is imbalanced.

Save the trained model and all required preprocessing configuration for inference.

Suggested model output:

```text
ml/
├── training/
│   ├── train.py
│   ├── dataset.py
│   ├── model.py
│   ├── augmentation.py
│   ├── evaluate.py
│   └── config.py
│
├── weights/
│   └── dental_cnn_best.pth
│
├── results/
│   ├── training_history.json
│   ├── classification_report.json
│   └── confusion_matrix.png
│
└── requirements.txt
```

---

## 4. Model Prediction and Inference

Once training is completed, implement a prediction service.

The prediction service should:

1. Accept an uploaded dental image.
2. Validate the image format.
3. Preprocess the image using exactly the same transformations used during model training.
4. Load the trained CNN model.
5. Perform inference.
6. Return predictions for all five classes.
7. Return confidence scores for each class.
8. Identify the predicted dental condition or conditions according to the selected classification approach.

For multilabel classification:

- Use independently configurable probability thresholds for each class.
- Return every class whose probability exceeds its threshold.
- Support multiple predicted conditions in one image.

For multiclass classification:

- Return the class with the highest probability.
- Return the probability distribution across all five classes.

Example API response for multilabel classification:

```json
{
  "success": true,
  "prediction": {
    "Caries": 0.94,
    "Fractured_Teeth": 0.08,
    "Healthy_Teeth": 0.03,
    "Impacted_Teeth": 0.12,
    "Infection": 0.87
  },
  "detected_classes": [
    "Caries",
    "Infection"
  ],
  "model_version": "1.0"
}
```

The confidence values above are illustrative.

Do not interpret model confidence as a medically confirmed diagnosis. Clearly communicate that predictions are AI-assisted results requiring professional dental assessment.

---

## 5. Backend Development – FastAPI

Develop a clean and modular FastAPI backend.

### Backend Structure

```text
backend/
├── app/
│   ├── main.py
│   │
│   ├── api/
│   │   ├── auth.py
│   │   ├── users.py
│   │   └── predictions.py
│   │
│   ├── core/
│   │   ├── config.py
│   │   ├── security.py
│   │   └── database.py
│   │
│   ├── models/
│   │   └── user.py
│   │
│   ├── schemas/
│   │   ├── auth.py
│   │   ├── user.py
│   │   └── prediction.py
│   │
│   ├── services/
│   │   ├── auth_service.py
│   │   └── prediction_service.py
│   │
│   ├── ml/
│   │   ├── model.py
│   │   ├── inference.py
│   │   └── preprocessing.py
│   │
│   └── utils/
│       └── image_validation.py
│
├── uploads/
├── requirements.txt
├── .env.example
└── README.md
```

### Authentication

Implement secure JWT-based authentication.

Required features:

- User registration.
- User login.
- Password hashing using bcrypt or Argon2.
- JWT access tokens.
- Protected API endpoints.
- Current authenticated user information.
- Logout support through client-side token removal and appropriate token handling.

Only authenticated users should be allowed to access the image-analysis functionality.

### Required API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/api/auth/register` | Register user |
| POST | `/api/auth/login` | Authenticate user |
| GET | `/api/auth/me` | Get authenticated user |
| POST | `/api/predictions/analyze` | Upload and analyze dental image |
| GET | `/api/predictions/history` | Get user's prediction history |
| GET | `/api/predictions/{id}` | Get individual prediction details |
| DELETE | `/api/predictions/{id}` | Delete prediction history |

### Image Upload

Implement:

- JPG/JPEG image support.
- File size validation.
- Image content validation.
- Secure filename generation.
- Image preprocessing.
- Prediction execution.
- Prediction history storage.

Store uploaded image references and prediction results in PostgreSQL.

Do not store large image binary data directly in database tables. Use filesystem or object storage and save the file reference in the database.

---

## 6. Frontend Development – React

Build a modern and professional React application.

### UI Technology

Use:

- React.js.
- Vite.
- Tailwind CSS.
- React Router.
- Axios.
- Lucide React icons.
- Recharts for dashboard visualizations where useful.

### UI Design Requirements

The interface should look like a modern AI-powered healthcare analytics application.

Design characteristics:

- Clean and minimal layout.
- Professional healthcare-inspired color palette.
- Modern typography.
- Smooth transitions and hover effects.
- Responsive design.
- Proper spacing and visual hierarchy.
- Consistent cards, buttons, forms, and navigation.
- Light theme as the default.

Avoid unnecessarily complicated animations or decorative components.

### Required Pages

#### 1. Login Page

- Email and password.
- Login button.
- Form validation.
- Error handling.
- Link to registration.

#### 2. Registration Page

- Full name.
- Email.
- Password.
- Confirm password.
- Registration validation.

#### 3. Dashboard

Display:

- Total images analyzed.
- Recent predictions.
- Distribution of detected dental conditions.
- Class-wise prediction statistics.
- Quick access to image analysis.

#### 4. Image Analysis Page

This is the primary feature of the application.

Implement:

- Drag-and-drop image upload.
- Browse image functionality.
- Image preview.
- JPG/JPEG validation.
- Analyze button.
- Loading indicator during inference.
- Prediction results display.

Display prediction results in a visually attractive format.

Each class should show:

- Class name.
- Confidence percentage.
- Visual confidence indicator.
- Detection status.

For multilabel classification, clearly distinguish detected and non-detected classes.

Example:

```text
Dental Image Analysis

Caries              94%
Fractured Teeth      8%
Healthy Teeth        3%
Impacted Teeth      12%
Infection           87%

Detected Conditions:
✓ Caries
✓ Infection
```

#### 5. Prediction History

Display:

- Previously analyzed images.
- Prediction date.
- Detected conditions.
- Prediction details.
- Image preview.
- Individual prediction details.

#### 6. User Profile

Display:

- User information.
- Email.
- Account details.
- Logout functionality.

### Frontend Structure

```text
frontend/
├── src/
│   ├── components/
│   │   ├── layout/
│   │   ├── dashboard/
│   │   ├── analysis/
│   │   └── common/
│   │
│   ├── pages/
│   │   ├── Login.jsx
│   │   ├── Register.jsx
│   │   ├── Dashboard.jsx
│   │   ├── ImageAnalysis.jsx
│   │   ├── PredictionHistory.jsx
│   │   └── Profile.jsx
│   │
│   ├── services/
│   │   ├── api.js
│   │   ├── auth.js
│   │   └── predictions.js
│   │
│   ├── context/
│   │   └── AuthContext.jsx
│   │
│   ├── hooks/
│   ├── utils/
│   ├── App.jsx
│   └── main.jsx
│
├── package.json
└── README.md
```

---

## 7. Database Design

Use PostgreSQL.

Create the following tables:

### Users

- id
- full_name
- email
- hashed_password
- is_active
- created_at
- updated_at

### Predictions

- id
- user_id
- image_path
- prediction_results (JSONB)
- detected_classes (JSONB)
- model_version
- created_at

Establish the appropriate relationship between users and predictions.

---

## 8. Security and Validation

Implement:

- Password hashing.
- JWT authentication.
- Protected routes.
- Secure image upload.
- File size restrictions.
- Image format validation.
- API request validation.
- Environment-based configuration.
- CORS configuration.
- SQL injection protection through ORM.
- Appropriate error handling.

Never expose secret keys, database credentials, or other sensitive configuration in frontend code.

---

## 9. Project Execution and Setup

Provide complete installation and execution instructions.

The project should support the following workflow:

### Step 1: Install dependencies

Install Python backend dependencies and React frontend dependencies.

### Step 2: Configure database

Configure PostgreSQL connection using environment variables.

### Step 3: Train CNN model

Run the training script using the provided dataset.

Example:

```bash
python ml/training/train.py
```

### Step 4: Evaluate the model

Generate evaluation metrics and save the best-performing model.

### Step 5: Start FastAPI

```bash
uvicorn app.main:app --reload
```

### Step 6: Start React

```bash
npm run dev
```

### Step 7: Use the application

- Register an account.
- Log in.
- Upload a dental image.
- Run image analysis.
- View classification results.
- Review prediction history.

---

## 10. Development Guidelines

Follow these requirements throughout development:

1. Build a complete, working application rather than providing isolated code snippets.
2. Keep frontend, backend, and machine-learning code properly separated.
3. Use reusable React components.
4. Use modular FastAPI routers and services.
5. Avoid unnecessary abstractions and overengineering.
6. Do not implement comparisons between multiple CNN architectures.
7. Do not introduce unnecessary technologies or services.
8. Do not hardcode credentials, API URLs, or configuration values.
9. Implement meaningful error handling.
10. Ensure the trained model is loaded once during FastAPI application startup rather than reloaded for every prediction.
11. Make sure the model used for inference is exactly the model produced during training.
12. Keep the application ready for future deployment.

---

## 11. Expected Final Deliverables

Provide a complete working project containing:

1. CNN model training implementation.
2. Dataset loading and preprocessing.
3. Class imbalance handling.
4. Model evaluation and performance reports.
5. Saved trained model weights.
6. FastAPI backend.
7. JWT authentication.
8. PostgreSQL integration.
9. React frontend.
10. Modern dashboard.
11. Image upload and prediction interface.
12. Prediction history.
13. Complete installation instructions.
14. Environment configuration examples.
15. README documentation.

### Final Acceptance Criteria

The project will be considered complete when:

- The CNN model successfully trains using the provided dental dataset.
- The model can predict the five dental classes.
- The correct multiclass or multilabel classification approach is implemented.
- Model evaluation is performed on an independent test set.
- Performance is optimized toward the 90% target without data leakage.
- Users can register and authenticate.
- Authenticated users can upload dental images.
- Images are analyzed by the trained CNN model.
- Prediction results and confidence scores are displayed.
- Prediction history is saved and accessible.
- The frontend is responsive and professionally designed.
- The complete application runs locally using the documented setup instructions.

**Important:** Focus on building a functional, accurate, maintainable dental image classification application. Avoid unnecessary complexity, additional model comparisons, and unrelated features.