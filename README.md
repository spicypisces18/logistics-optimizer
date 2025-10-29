## Setup Instructions

### 1. Clone Repository
```bash
git clone 
cd logistics-optimizer
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Prepare Data

Ensure all CSV files are in the `data/` folder.

### 4. Train Models (Optional)

Models are pre-trained, but to retrain:
```bash
python modules/ml_models.py
```

### 5. Run Dashboard
```bash
streamlit run app.py
```

The dashboard will open at `http://localhost:8501`
