"""
Script para entrenar el modelo con datos históricos
"""

import pandas as pd
import numpy as np
from ml_ticket_predictor import AdvancedTicketPredictor

def generate_sample_data(n=2000):
    """Genera datos de ejemplo para demostración"""
    np.random.seed(42)
    
    return pd.DataFrame({
        'device_id': [f'DEV_{i}' for i in range(n)],
        'processor_gen': np.random.choice([6,7,8,9,10], n, p=[0.1,0.2,0.4,0.2,0.1]),
        'ram_gb': np.random.choice([4,8,16,32], n, p=[0.1,0.4,0.4,0.1]),
        'tpm_version': np.random.choice([1.2, 2.0], n, p=[0.2, 0.8]),
        'disk_type': np.random.choice(['SSD', 'HDD'], n, p=[0.7, 0.3]),
        'age_months': np.random.randint(12, 72, n),
        'department': np.random.choice(['IT', 'Sales', 'HR', 'Finance', 'Operations'], n),
        'user_trust_level': np.random.randint(1, 6, n),
        'user_tech_skill': np.random.randint(1, 6, n),
        'had_ticket': np.random.choice([0,1], n, p=[0.65, 0.35]),
    })

if __name__ == "__main__":
    print("🚀 Generando datos de entrenamiento...")
    data = generate_sample_data(2000)
    
    print("📊 Entrenando modelo...")
    predictor = AdvancedTicketPredictor()
    results = predictor.train(data)
    
    print(f"\n✅ Modelo listo!")
    print(f"   Accuracy: {results['accuracy']:.2%}")
    print(f"   AUC: {results['auc']:.2%}")
    
    # Probar predicción
    test_devices = pd.DataFrame({
        'device_id': ['TEST_001', 'TEST_002'],
        'processor_gen': [8, 6],
        'ram_gb': [16, 8],
        'tpm_version': [2.0, 1.2],
        'disk_type': ['SSD', 'HDD'],
        'age_months': [24, 48],
        'department': ['IT', 'Sales'],
        'user_trust_level': [4, 2],
        'user_tech_skill': [5, 2]
    })
    
    predictions = predictor.predict(test_devices, wave_id=1)
    
    print(f"\n📈 Predicciones para prueba:")
    for pred in predictions:
        print(f"   {pred.device_id}: {pred.probability_ticket:.1%} - {pred.recommended_action}")
