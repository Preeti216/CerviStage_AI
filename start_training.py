"""
Simple wrapper to start the training script and avoid PowerShell issues
"""
import sys
import warnings
warnings.filterwarnings('ignore')

# Add parent directory to path
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

if __name__ == '__main__':
    from ml.training import train
    train.main()
