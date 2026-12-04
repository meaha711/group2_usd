# group2_usd

## AI-Based Food Recognition and Nutritional Intelligence for the Indian Market

**Team 2:** Priyadharshini B, Meaha J, Sanjay Kumar (lead)

The project takes a photo of food and returns the Indian dish, its category, and the estimated calories and macros (protein, carbs, fat) for a standard serving.

Everything is in one notebook: [`Final_Project_Team2/Indian_Food_Nutrition_Team2.ipynb`](Final_Project_Team2/Indian_Food_Nutrition_Team2.ipynb).

| Part | Owner | Work |
|---|---|---|
| 1 | Priyadharshini B | Data collection, cleaning, preprocessing and dataset analysis. Combines the Hugging Face `rajistics/indian_food_images` and Kaggle `iamsouravbanerjee/indian-food-images-dataset` datasets into 96 dishes, removes corrupt, tiny and duplicate images, and resizes everything to 224x224. |
| 2 | Sanjay Kumar | Model building, training and evaluation. Compares three approaches: A) a colour histogram + HOG + LBP baseline with an SVM, B) frozen MobileNetV2 features with logistic regression, and C) fine-tuned MobileNetV2 with augmentation and class weights. Reports accuracy, macro-F1, a per-class report and a confusion matrix. |
| 3 | Meaha J | Nutrition and calorie mapping, plus the demo. |

## AI declaration

For Part 2, an AI assistant (Claude Code) did the following:

- copied the Part 2 cells, with their saved outputs, from the notebook downloaded from Google Colab into this repository's notebook
- committed the result to a branch, which was opened as a pull request

Part 2 was run on Google Colab on a T4 GPU, and the outputs in the notebook are from that run. Running it again locally on a CPU would have taken too long, so the Colab outputs were copied in so the work could be committed easily. The AI did not change any code or results.
