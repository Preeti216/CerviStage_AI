"""
CerviStage AI - Setup and Initialization Script
"""

import os
import sys
from pathlib import Path


def print_banner():
    """Print welcome banner."""
    print("=" * 60)
    print("CERVISTAGE AI - Setup")
    print("=" * 60)
    print()


def check_dependencies():
    """Check if required packages are installed."""
    print("Checking dependencies...")

    required = ['django', 'torch', 'torchvision', 'pillow', 'numpy', 'pandas', 'scikit-learn']
    missing = []

    for package in required:
        try:
            __import__(package)
            print(f"  ✓ {package}")
        except ImportError:
            print(f"  ✗ {package} (missing)")
            missing.append(package)

    if missing:
        print(f"\nMissing packages: {', '.join(missing)}")
        print("Run: pip install -r requirements.txt")
        return False

    print("✓ All dependencies installed")
    return True


def check_dataset():
    """Check if dataset is configured."""
    print("\nChecking dataset configuration...")

    try:
        from ml.config import DATASET_PATH, POINTS_DIR, YOLO_DIR

        if not os.path.exists(DATASET_PATH):
            print(f"  ✗ Dataset path not found: {DATASET_PATH}")
            print("  Please update ml/config.py with your dataset path")
            return False

        print(f"  ✓ Dataset path: {DATASET_PATH}")

        if os.path.exists(POINTS_DIR):
            print(f"  ✓ Points directory found")
        else:
            print(f"  ✗ Points directory not found")

        if os.path.exists(YOLO_DIR):
            print(f"  ✓ YOLO directory found")
        else:
            print(f"  ✗ YOLO directory not found")

        return True

    except ImportError:
        print("  ✗ Could not import ml.config")
        return False


def setup_django():
    """Setup Django database and static files."""
    print("\nSetting up Django...")

    try:
        import django
        os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'cervistage.settings')
        django.setup()

        from django.core.management import call_command

        # Run migrations
        print("  Running migrations...")
        call_command('migrate', '--run-syncdb', verbosity=0)

        # Collect static files
        print("  Collecting static files...")
        call_command('collectstatic', '--noinput', verbosity=0)

        print("✓ Django setup complete")
        return True

    except Exception as e:
        print(f"  ✗ Django setup failed: {e}")
        return False


def create_directories():
    """Create necessary directories."""
    print("\nCreating directories...")

    from ml.config import create_output_directories

    try:
        create_output_directories()
        print("✓ Output directories created")
        return True
    except Exception as e:
        print(f"✗ Error creating directories: {e}")
        return False


def main():
    """Main setup function."""
    print_banner()

    # Check dependencies
    if not check_dependencies():
        return False

    # Create directories
    if not create_directories():
        return False

    # Check dataset
    dataset_ok = check_dataset()

    # Setup Django
    if not setup_django():
        return False

    print("\n" + "=" * 60)
    print("SETUP COMPLETE")
    print("=" * 60)
    print()

    if not dataset_ok:
        print("⚠️  Dataset not configured. Please update ml/config.py")
        print()

    print("Next steps:")
    print("1. Configure dataset path in ml/config.py if needed")
    print("2. Train the model: python -m ml.training.train")
    print("3. Run the server: python manage.py runserver")
    print("4. Open browser: http://localhost:8000")
    print()

    return True


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
