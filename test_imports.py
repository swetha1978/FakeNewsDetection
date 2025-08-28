# Test all imports
try:
    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt
    import seaborn as sns
    import nltk
    from nltk.corpus import stopwords
    from nltk.stem import PorterStemmer
    from sklearn.feature_extraction.text import TfidfVectorizer
    
    print("✅ All imports successful!")
    print("pandas:", pd.__version__)
    print("numpy:", np.__version__)
    print("seaborn:", sns.__version__)
    print("nltk:", nltk.__version__)
    
    # Download NLTK data
    nltk.download('stopwords')
    print("✅ NLTK stopwords downloaded")
    
except ImportError as e:
    print("❌ Import failed:", e)
    print("Run: pip install pandas numpy matplotlib seaborn nltk scikit-learn")