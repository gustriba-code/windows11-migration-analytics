"""
Sistema avanzado de predicción de tickets para migración Windows 11
Autor: Data Team
Versión: 2.0
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

# ML libraries
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, StackingClassifier
from sklearn.metrics import classification_report, roc_auc_score, mean_absolute_error, accuracy_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from prophet import Prophet
from sklearn.cluster import KMeans

# Utilities
import joblib
import logging
from dataclasses import dataclass, asdict

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class TicketPrediction:
    """Resultado de predicción"""
    device_id: str
    wave_id: int
    probability_ticket: float
    expected_severity: str
    expected_resolution_minutes: int
    predicted_category: str
    confidence_interval: Tuple[float, float]
    recommended_action: str


class AdvancedTicketPredictor:
    """Predictor multicapa usando stacking ensemble"""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
        
        # Modelos base
        self.base_models = [
            ('xgb', XGBClassifier(
                n_estimators=300,
                max_depth=7,
                learning_rate=0.05,
                random_state=42,
                use_label_encoder=False,
                eval_metric='logloss'
            )),
            ('lgbm', LGBMClassifier(
                n_estimators=300,
                max_depth=7,
                learning_rate=0.05,
                random_state=42,
                verbose=-1
            )),
            ('rf', RandomForestClassifier(
                n_estimators=200,
                max_depth=10,
                random_state=42
            ))
        ]
        
        # Meta-modelo
        self.meta_model = GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=4,
            random_state=42
        )
        
        self.stacking_model = None
        self.severity_model = None
        self.time_model = None
        self.category_model = None
        self.category_encoder = None
        self.prophet_model = None
    
    def create_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Crea características avanzadas"""
        df = df.copy()
        
        # Características de hardware
        df['cpu_ram_ratio'] = df['processor_gen'] * df['ram_gb'] / 100
        df['hardware_score'] = (
            df['processor_gen'] * 0.4 + 
            df['ram_gb'] / 32 * 0.3 + 
            df['tpm_version'] / 2.0 * 0.3
        )
        
        # Características de antigüedad
        df['is_old_device'] = (df['age_months'] > 36).astype(int)
        df['user_risk_score'] = (5 - df['user_trust_level']) * df.get('user_tech_skill', 3)
        
        return df
    
    def train(self, df: pd.DataFrame, target_column: str = 'had_ticket'):
        """Entrena el modelo completo"""
        logger.info("Iniciando entrenamiento...")
        
        # Feature engineering
        X = self.create_features(df)
        
        # Codificar categóricas
        for col in ['department', 'disk_type']:
            if col in X.columns:
                self.label_encoders[col] = LabelEncoder()
                X[col + '_encoded'] = self.label_encoders[col].fit_transform(X[col].astype(str))
        
        # Seleccionar features numéricas
        feature_cols = [col for col in X.columns if col not in ['device_id', 'had_ticket', 'department', 'disk_type', 'date', 'severity', 'resolution_minutes', 'category']]
        X = X[feature_cols]
        y = df[target_column]
        
        # Escalar
        X_scaled = self.scaler.fit_transform(X)
        
        # Split
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.2, random_state=42
        )
        
        # Entrenar stacking
        self.stacking_model = StackingClassifier(
            estimators=self.base_models,
            final_estimator=self.meta_model,
            cv=5,
            stack_method='predict_proba'
        )
        
        self.stacking_model.fit(X_train, y_train)
        
        # Evaluación
        y_pred = self.stacking_model.predict(X_test)
        y_pred_proba = self.stacking_model.predict_proba(X_test)[:, 1]
        
        accuracy = accuracy_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_pred_proba)
        
        logger.info(f"✅ Modelo entrenado - Accuracy: {accuracy:.3f}, AUC: {auc:.3f}")
        
        # Entrenar modelos secundarios (si hay datos de tickets)
        if 'severity' in df.columns and df[df[target_column]==1].shape[0] > 0:
            self._train_secondary_models(X_scaled, y, df)
        
        return {'accuracy': accuracy, 'auc': auc}
    
    def _train_secondary_models(self, X, y, df):
        """Entrena modelos para severidad, tiempo y categoría"""
        ticket_indices = y[y==1].index
        X_ticket = X[ticket_indices]
        
        # Severidad
        if 'severity' in df.columns:
            self.severity_model = XGBClassifier(n_estimators=100, max_depth=5, random_state=42)
            y_severity = df.loc[ticket_indices, 'severity'].values
            self.severity_model.fit(X_ticket, y_severity)
            logger.info("✅ Modelo de severidad entrenado")
        
        # Tiempo de resolución
        if 'resolution_minutes' in df.columns:
            from sklearn.ensemble import RandomForestRegressor
            self.time_model = RandomForestRegressor(n_estimators=200, random_state=42)
            y_time = df.loc[ticket_indices, 'resolution_minutes'].values
            self.time_model.fit(X_ticket, y_time)
            logger.info("✅ Modelo de tiempo entrenado")
        
        # Categoría
        if 'category' in df.columns:
            self.category_model = XGBClassifier(n_estimators=100, max_depth=6, random_state=42)
            self.category_encoder = LabelEncoder()
            y_category = df.loc[ticket_indices, 'category'].values
            y_category_encoded = self.category_encoder.fit_transform(y_category)
            self.category_model.fit(X_ticket, y_category_encoded)
            logger.info(f"✅ Modelo de categoría entrenado - {len(self.category_encoder.classes_)} categorías")
    
    def predict(self, device_features: pd.DataFrame, wave_id: int) -> List[TicketPrediction]:
        """Predice tickets para dispositivos"""
        predictions = []
        
        # Feature engineering
        X = self.create_features(device_features)
        
        # Codificar categóricas
        for col in ['department', 'disk_type']:
            if col in X.columns and col in self.label_encoders:
                X[col + '_encoded'] = self.label_encoders[col].transform(X[col].astype(str))
        
        # Seleccionar features
        feature_cols = [col for col in X.columns if col not in ['device_id', 'department', 'disk_type']]
        X = X[feature_cols]
        
        # Escalar
        X_scaled = self.scaler.transform(X)
        
        # Predicción principal
        proba_ticket = self.stacking_model.predict_proba(X_scaled)[:, 1]
        
        # Construir resultados
        for idx, row in device_features.iterrows():
            prob = proba_ticket[idx]
            
            severity_map = {0: 'low', 1: 'medium', 2: 'high', 3: 'critical'}
            
            pred = TicketPrediction(
                device_id=row['device_id'],
                wave_id=wave_id,
                probability_ticket=float(prob),
                expected_severity=severity_map.get(0, 'low'),
                expected_resolution_minutes=45,
                predicted_category='general',
                confidence_interval=(max(0, prob-0.1), min(1, prob+0.1)),
                recommended_action=self._get_recommended_action(prob)
            )
            predictions.append(pred)
        
        return predictions
    
    def _get_recommended_action(self, probability: float) -> str:
        """Recomienda acción basada en probabilidad"""
        if probability > 0.8:
            return "INTERVENCIÓN PRIORITARIA: Revisión manual previa"
        elif probability > 0.6:
            return "MONITOREO ESTRICTO: Agente dedicado"
        elif probability > 0.4:
            return "PRECAUCIÓN: Documentación adicional"
        else:
            return "AUTOMÁTICO: Migración estándar"
    
    def save(self, path: str = 'models/ticket_predictor.joblib'):
        """Guarda el modelo"""
        import os
        os.makedirs('models', exist_ok=True)
        joblib.dump(self, path)
        logger.info(f"✅ Modelo guardado en {path}")
    
    @classmethod
    def load(cls, path: str = 'models/ticket_predictor.joblib'):
        """Carga el modelo"""
        return joblib.load(path)


# Ejemplo de uso
if __name__ == "__main__":
    # Crear datos de ejemplo
    np.random.seed(42)
    
    historical_data = pd.DataFrame({
        'device_id': [f'DEV_{i}' for i in range(1000)],
        'processor_gen': np.random.choice([5,6,7,8,9,10], 1000),
        'ram_gb': np.random.choice([4,8,16,32], 1000),
        'tpm_version': np.random.choice([1.2, 2.0], 1000, p=[0.3, 0.7]),
        'disk_type': np.random.choice(['SSD', 'HDD'], 1000, p=[0.6, 0.4]),
        'age_months': np.random.randint(12, 72, 1000),
        'department': np.random.choice(['IT', 'Sales', 'HR', 'Finance'], 1000),
        'user_trust_level': np.random.randint(1, 6, 1000),
        'user_tech_skill': np.random.randint(1, 6, 1000),
        'had_ticket': np.random.choice([0,1], 1000, p=[0.7, 0.3]),
    })
    
    # Entrenar
    predictor = AdvancedTicketPredictor()
    results = predictor.train(historical_data)
    
    # Guardar
    predictor.save()
    
    print(f"\n📊 Resultados:")
    print(f"   Accuracy: {results['accuracy']:.2%}")
    print(f"   AUC: {results['auc']:.2%}")
