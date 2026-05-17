import os
import joblib
import pandas as pd
import tensorflow as tf

from tensorflow.keras.models import load_model

# =========================================================
# Global Variables
# =========================================================

ACTIVE_MODELS = {}
MODEL_ANALYTICS = None

# =========================================================
# Available AI Models
# =========================================================

AVAILABLE_MODELS = {

    'VGG16': {
        'display_name': 'VGG16 Deep Learning Model',
        'description': 'Transfer learning based CNN model',
        'accuracy': 0.8431,
        'model_file': 'final_vgg16_model.h5',
        'framework': 'keras'
    },

    'ResNet50': {
        'display_name': 'ResNet50 Architecture',
        'description': 'Residual neural network for MRI analysis',
        'accuracy': 0.7843,
        'model_file': 'final_resnet50_model.h5',
        'framework': 'keras'
    },

    'MobileNetV2': {
        'display_name': 'MobileNetV2 Network',
        'description': 'Lightweight image classification model',
        'accuracy': 0.8039,
        'model_file': 'final_mobilenet_model.h5',
        'framework': 'keras'
    },

    'Random Forest': {
        'display_name': 'Random Forest Classifier',
        'description': 'Machine learning classification algorithm',
        'accuracy': 0.89,
        'model_file': 'random_forest_model.pkl',
        'framework': 'sklearn'
    }
}

# =========================================================
# Load All Models
# =========================================================

def initialize_ai_models():

    global ACTIVE_MODELS
    global MODEL_ANALYTICS

    try:

        print("=" * 60)
        print("INITIALIZING AI MODELS")
        print("=" * 60)

        # -----------------------------------------------
        # Load Individual Models
        # -----------------------------------------------

        for model_key, model_data in AVAILABLE_MODELS.items():

            model_path = f'models/{model_data["model_file"]}'

            if not os.path.exists(model_path):

                print(f"[MISSING] {model_key} file not found")
                continue

            try:

                # Load TensorFlow / Keras Models
                if model_data['framework'] == 'keras':

                    ACTIVE_MODELS[model_key] = load_model(
                        model_path,
                        compile=False
                    )

                    print(f"[SUCCESS] {model_key} loaded")

                # Load Scikit-learn Models
                elif model_data['framework'] == 'sklearn':

                    ACTIVE_MODELS[model_key] = joblib.load(model_path)

                    print(f"[SUCCESS] {model_key} loaded")

            except Exception as loading_error:

                print(
                    f"[FAILED] Could not load "
                    f"{model_key}: {loading_error}"
                )

        # -----------------------------------------------
        # Load Comparison Dataset
        # -----------------------------------------------

        comparison_file = 'models/model_comparison.csv'

        if os.path.exists(comparison_file):

            try:

                MODEL_ANALYTICS = pd.read_csv(comparison_file)

                print("[SUCCESS] Model comparison data loaded")

            except Exception as csv_error:

                print(
                    f"[WARNING] Failed to read comparison CSV: "
                    f"{csv_error}"
                )

        # -----------------------------------------------
        # Final Summary
        # -----------------------------------------------

        print("\n" + "=" * 60)
        print("MODEL LOADING SUMMARY")
        print("=" * 60)

        print(f"Total Models Loaded: {len(ACTIVE_MODELS)}")

        if ACTIVE_MODELS:
            print("\nLoaded Models:")
            for loaded_model in ACTIVE_MODELS.keys():
                print(f"• {loaded_model}")
        else:
            print("No models were loaded successfully.")

    except Exception as main_error:

        print("\n[CRITICAL ERROR]")
        print(main_error)

# =========================================================
# Main Execution
# =========================================================

if __name__ == '__main__':

    print("\nTesting AI model loading...\n")

    initialize_ai_models()

    print("\nModel loading process completed.\n")