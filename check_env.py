import os
import sys

print("=" * 50)
print("PYTHON ENVIRONMENT CHECK")
print("=" * 50)

# =====================================================
# Python Interpreter
# =====================================================

print(f"\nPython Executable:\n{sys.executable}")

# =====================================================
# Package Verification
# =====================================================

required_packages = [
    'tensorflow',
    'joblib',
    'pandas',
    'cv2',
    'numpy',
    'sklearn',
    'matplotlib'
]

missing_packages = []

print("\nChecking Required Packages...\n")

for package_name in required_packages:

    try:
        __import__(package_name)

        print(f"[INSTALLED] {package_name}")

    except Exception as package_error:

        print(
            f"[MISSING] {package_name} "
            f"-> {package_error.__class__.__name__}"
        )

        missing_packages.append(package_name)

# =====================================================
# Model File Verification
# =====================================================

print("\n" + "=" * 50)
print("MODEL FILE CHECK")
print("=" * 50)

model_files = [
    'models/final_vgg16_model.h5',
    'models/final_resnet50_model.h5',
    'models/final_mobilenet_model.h5',
    'models/random_forest_model.pkl',
    'models/model_comparison.csv'
]

for model_path in model_files:

    file_exists = os.path.exists(model_path)

    status = "FOUND" if file_exists else "NOT FOUND"

    print(f"[{status}] {model_path}")

# =====================================================
# Random Forest Model Loading Test
# =====================================================

print("\n" + "=" * 50)
print("RANDOM FOREST TEST")
print("=" * 50)

if 'joblib' not in missing_packages:

    try:
        import joblib

        rf_model = joblib.load(
            'models/random_forest_model.pkl'
        )

        print("\n[SUCCESS] Random Forest Model Loaded")
        print(f"Model Type: {type(rf_model)}")

    except Exception as model_error:

        print(
            f"\n[ERROR] Failed to load Random Forest model:\n"
            f"{model_error}"
        )

else:

    print(
        "\n[SKIPPED] joblib package not installed"
    )

print("\nEnvironment verification completed.")