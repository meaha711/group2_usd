# AI-Based Food Recognition and Nutritional Intelligence for the Indian Market

This project is part of the AAI-521 (Applied Computer Vision for AI) course in the Applied Artificial Intelligence program at the University of San Diego (USD).

**Project status: Completed**

Take a photo of an Indian dish and get back its name, its category, and estimated calories, protein, carbs and fat for one standard serving.

## Contents

- [Installation](#installation)
- [Project intro and objective](#project-intro-and-objective)
- [Partners and contributors](#partners-and-contributors)
- [Methods used](#methods-used)
- [Technologies](#technologies)
- [Project description](#project-description)
- [Results](#results)
- [Limitations and future work](#limitations-and-future-work)
- [Repository structure](#repository-structure)
- [AI declaration](#ai-declaration)
- [License](#license)
- [Acknowledgments](#acknowledgments)

## Installation

The whole project is one Jupyter notebook: [`Final_Project_Team2/Indian_Food_Nutrition_Team2.ipynb`](Final_Project_Team2/Indian_Food_Nutrition_Team2.ipynb). Both datasets download automatically when it runs. You don't need a Kaggle account or any manual download.

### Option 1: Google Colab (recommended)

1. Open the notebook in [Google Colab](https://colab.research.google.com/) (**File → Open notebook → GitHub** and paste this repository's URL).
2. Choose **Runtime → Change runtime type → T4 GPU**.
3. In the first code cell, remove the `#` so the install line runs: `!pip install -q datasets kagglehub`.
4. In the `ROOT = Path(...)` cell, set `ROOT = Path("/content")`.
5. Choose **Runtime → Run all**.

### Option 2: Run locally

You need Python 3.10 or later. A GPU is optional, but training on a CPU is much slower.

```bash
git clone https://github.com/meaha711/group2_usd.git
cd group2_usd
pip install torch torchvision datasets kagglehub scikit-learn matplotlib pillow numpy jupyter
jupyter notebook Final_Project_Team2/Indian_Food_Nutrition_Team2.ipynb
```

Before running:

- Change the `ROOT = Path(...)` cell to a folder on your machine, such as `ROOT = Path("./local_run")`. Cleaned images go to `ROOT/data/clean/` and the trained model to `ROOT/models/food_cnn.pt`.
- The **Demo on your own photo** cells at the end use `google.colab.files.upload()`, which only works in Colab. Locally, skip those cells and call `describe(predict(Image.open("your_photo.jpg")), servings=1)` instead.
- The notebook picks the device automatically: NVIDIA GPU (`cuda`), Apple Silicon (`mps`), or CPU.

Storage: the Hugging Face dataset alone is about 1.6 GB, so allow a few GB of free disk space.

## Project intro and objective

Most calorie-tracking apps are built around Western food. Someone eating dal makhani, chole bhature or jalebi usually has to search for the dish by hand, and the nutrition values are often missing or wrong. The main purpose of this project is to close that gap for Indian cuisine with a single photo. A computer-vision model recognises the dish among 96 Indian dishes, and a nutrition table turns the prediction into calories and macronutrients per standard serving.

A system like this could support diet tracking, diabetes and weight management, and food-logging apps for Indian users, and it shows how transfer learning performs on a cuisine that standard datasets cover poorly.

## Partners and contributors

Team 2:

| Member | Role | Part |
|---|---|---|
| **Sanjay Kumar** (team lead) | Model building, training and evaluation | Part 2 |
| **Priyadharshini B** | Data collection, cleaning, preprocessing and dataset analysis | Part 1 |
| **Meaha J** | Nutrition and calorie mapping, and the demo | Part 3 |

## Methods used

- Computer vision
- Deep learning (transfer learning and fine-tuning of convolutional neural networks)
- Machine learning (support vector machines, logistic regression)
- Classical image features (colour histograms, HOG, local binary patterns)
- Data cleaning and manipulation (corruption checks, near-duplicate removal with perceptual hashing, resizing)
- Data augmentation and class-imbalance handling (class weights, label smoothing)
- Model evaluation (accuracy, macro-F1, per-class reports, confusion matrices)
- Data visualisation

## Technologies

- Python
- PyTorch and torchvision (MobileNetV2 pre-trained on ImageNet)
- scikit-learn
- NumPy, Pillow, Matplotlib
- Hugging Face `datasets` and `kagglehub`
- Jupyter Notebook and Google Colab (T4 GPU)

## Project description

### Pipeline

```
Food photo ──► Part 1: clean and resize ──► Part 2: CNN classifier ──► Part 3: nutrition lookup ──► dish, category, kcal and macros
```

### Datasets

| Dataset | Source | Dishes | Images |
|---|---|---|---|
| Indian Food Images | Hugging Face [`rajistics/indian_food_images`](https://huggingface.co/datasets/rajistics/indian_food_images) | 20 popular dishes (burger, chai, chapati, dal makhani …) | 5,328 train / 941 test |
| Indian Food Images Dataset | Kaggle [`iamsouravbanerjee/indian-food-images-dataset`](https://www.kaggle.com/datasets/iamsouravbanerjee/indian-food-images-dataset) | 80 traditional dishes (adhirasam, basundi, bandar laddu …) | 4,000 (about 50 per dish), split 80/20 into train/test |

Four dishes appear in both datasets (chapati, dal makhani, jalebi and kadai paneer), so their images are merged into one class each. That gives **96 dishes** in total. The data are RGB photos of varying sizes, each labelled with its dish name. There are no tabular variables; the label is the dish.

### Part 1: Data collection, cleaning and preprocessing (Priyadharshini B)

Every image goes through four checks:

1. **Corrupt files** that can't be opened are dropped (none were found).
2. **Images under 64 px** on their shortest side are dropped (none were found).
3. **Near-duplicates** are removed with a 64-bit average hash, so the same photo can't appear in both training and testing. This removed **625 duplicates** (422 from train, 203 from test).
4. Every image is converted to **RGB and resized to 224 × 224**, MobileNetV2's input size.

Result: **8,106 training images and 1,538 test images**, saved as `data/clean/{train,test}/<dish>/`.

The original photos ranged from 129 to 7,360 px wide (median 680 px). The dataset is **heavily imbalanced**. The 20 Hugging Face dishes have 110–370 training images each, while the 76 Kaggle-only dishes have only 27–44. This imbalance drove several modelling choices in Part 2.

### Part 2: Model building, training and evaluation (Sanjay Kumar)

The question: how much does deep transfer learning gain over classical hand-crafted features on this task, and does fine-tuning help beyond a frozen feature extractor? Three approaches were compared on the same held-out test set:

| | Approach | Features | Classifier |
|---|---|---|---|
| A | Classical baseline | HSV colour histogram + HOG (shape and edges) + LBP (texture), 960 features | SVM (RBF, C = 10, balanced class weights) |
| B | Frozen transfer learning | ImageNet MobileNetV2, 1,280 pooled features | Logistic regression (C = 0.5, balanced class weights) |
| C | Fine-tuned transfer learning | MobileNetV2 with the first 14 blocks frozen and the rest retrained | New 96-class head (dropout 0.3 + linear) |

Fine-tuning set-up for model C:
- **Class-weighted cross-entropy with label smoothing (0.1)**, so mistakes on rare dishes cost more.
- **Augmentation:** random resized crop, horizontal flip, ±15° rotation, and colour jitter on brightness, contrast and saturation.
- **AdamW** (learning rate 1e-3, weight decay 1e-4) with a cosine learning-rate schedule, batch size 32, **8 epochs** on a T4 GPU.
- The training loss fell from 4.11 to 2.01 over the 8 epochs.

The trained model is saved to `models/food_cnn.pt` with its class list.

### Part 3: Nutrition mapping and demo (Meaha J)

- A nutrition table with **one row for each of the 96 dishes**. Columns: dish, category, serving, grams, calories, protein, carbs and fat. Values are approximate, per standard serving, based on IFCT/USDA-style references.
- The dishes fall into **12 categories**: Sweet (45), Curry (20), Bread (6), Snack (6), Main course (4), Street food (4), South Indian (3), Fast food (2), Beverage (2), Rice (2), Starter (1) and Breakfast (1).
- An assertion checks that every class the model can predict has a nutrition row.
- `predict()` returns the top 3 dishes with their probabilities. `describe()` formats the dish, category, serving, calories and macros, and **scales everything by the number of servings**.
- **Low-confidence warning:** if the model is less than 40% confident, the output also lists the next most likely dishes.

Example output:

```
Dish     : Chai  (36% confident)
Category : Beverage
Serving  : 1 x 1 cup (150 ml) (~150 g)
Calories : 90 kcal
Macros   : protein 3 g | carbs 12 g | fat 3 g
Not sure : could also be chana masala (7%), aloo matar (5%)
```

### Challenges

- **Class imbalance:** 76 of the 96 dishes have fewer than 45 training images. Class weights, label smoothing and augmentation were used to handle it, and macro-F1 is reported so rare dishes count equally.
- **Visually similar dishes:** many curries and milk-based sweets look alike in a photo.
- **Portion size can't be seen in a photo,** so nutrition is given per standard serving and the user scales it.
- **Compute:** fine-tuning is slow on a CPU, so the final run was done on a Google Colab T4 GPU.

## Results

Results on the held-out test set (1,538 images, 96 dishes):

| Approach | Accuracy | Macro-F1 |
|---|---|---|
| A. Colour + HOG + LBP → SVM | 0.250 | 0.125 |
| B. Frozen MobileNetV2 → logistic regression | 0.652 | 0.518 |
| **C. Fine-tuned MobileNetV2** | **0.689** | **0.584** |

For reference, random guessing across 96 classes would score about 1%.

- Transfer learning beats classical features by a wide margin (+40 accuracy points), and fine-tuning adds a further 3.7 points of accuracy and 0.07 macro-F1 over the frozen extractor.
- **Strongest dishes** (F1): burger 0.94, fried rice 0.89, momos 0.88, pizza 0.88, masala dosa 0.87, chai 0.87. These have many images and a distinctive look.
- **Weakest dishes:** paneer butter masala, ledikeni and pithe (F1 0.00), and malapua (0.15). These are rare sweets and curries with only 3–7 test images each.
- The row-normalised confusion matrix shows most predictions on the diagonal, and most errors fall between visually similar dishes.
- In the demo on four random test images (naan, burger, dal makhani and chai), all four were predicted correctly, with confidence from 36% to 72%.

## Limitations and future work

- Collect more images for the weakest, data-poor dishes.
- Try larger backbones (such as EfficientNet or ViT) and longer training.
- Estimate portion size from the image itself, for example with a reference object or depth, instead of assuming one standard serving.
- Replace the approximate nutrition values with values linked to the IFCT 2017 tables for each dish.

## Repository structure

```
group2_usd/
├── README.md
└── Final_Project_Team2/
    └── Indian_Food_Nutrition_Team2.ipynb   # Parts 1–3: data, models, nutrition and demo
```

Files the notebook creates when it runs (not stored in the repository):

```
ROOT/
├── data/clean/{train,test}/<dish>/*.jpg    # cleaned 224×224 images
└── models/food_cnn.pt                      # fine-tuned MobileNetV2 + class list
```

## AI declaration

For Part 2, an AI assistant (Claude Code) did the following:

- copied the Part 2 cells, with their saved outputs, from the notebook downloaded from Google Colab into this repository's notebook
- committed the result to a branch, which was opened as a pull request

Part 2 was run on Google Colab on a T4 GPU, and the outputs in the notebook are from that run. Running it again locally on a CPU would have taken too long, so the Colab outputs were copied in so the work could be committed easily. The AI did not change any code or results.

The AI assistant also helped write this README.

## License

This project was created for academic coursework at the University of San Diego and is not released under an open-source license. The datasets are subject to the licenses of their original sources on Hugging Face and Kaggle.

## Acknowledgments

We thank our AAI-521 professor and the teaching staff at the University of San Diego for their guidance and feedback. We also thank the creators of the Hugging Face `rajistics/indian_food_images` and Kaggle `iamsouravbanerjee/indian-food-images-dataset` datasets, and the PyTorch and scikit-learn communities.
