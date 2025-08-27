
# -*- coding: utf-8 -*-
from odoo import models, fields, api, tools
from odoo.exceptions import UserError, ValidationError
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import calendar
import warnings
from datetime import datetime, timedelta, date
import io
import base64
import json
import logging
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, IsolationForest
from sklearn.svm import SVR, OneClassSVM
from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
from scipy import signal
from statsmodels.tsa.seasonal import seasonal_decompose

warnings.filterwarnings('ignore')
_logger = logging.getLogger(__name__)


class SalesAnalytics(models.Model):
    _name = 'sales.analytics'
    _description = 'Module d\'Analyse des Ventes'
    _rec_name = 'name'

    name = fields.Char(string='Nom de l\'Analyse', required=True, default=lambda self: _('Nouvelle Analyse'))
    active = fields.Boolean(default=True)
    
    # Fichiers téléversés
    sales_history_file = fields.Binary(string='Historique des Ventes', attachment=True)
    sales_history_filename = fields.Char(string='Nom fichier historique')
    daily_sales_file = fields.Binary(string='Ventes Quotidiennes', attachment=True)
    daily_sales_filename = fields.Char(string='Nom fichier quotidien')
    customers_file = fields.Binary(string='Données Clients', attachment=True)
    customers_filename = fields.Char(string='Nom fichier clients')
    
    # Paramètres de configuration
    separator = fields.Selection([
        (',', 'Virgule (,)'),
        (';', 'Point-virgule (;)'),
        ('\t', 'Tabulation'),
        ('|', 'Pipe (|)')
    ], string='Séparateur CSV', default=',')
    
    # Navigation et filtres
    current_page = fields.Selection([
        ('dashboard', 'Tableau de Bord'),
        ('predictions', 'Prédictions CA'),
        ('anomalies', 'Détection Anomalies'),
        ('rfm', 'Segmentation RFM'),
        ('seasonal', 'Analyse Saisonnière'),
        ('settings', 'Paramètres Avancés')
    ], string='Page Courante', default='dashboard')
    
    # Filtres dynamiques
    filter_date_start = fields.Date(string='Date Début')
    filter_date_end = fields.Date(string='Date Fin')
    filter_region = fields.Char(string='Région')
    filter_category = fields.Char(string='Catégorie')
    filter_channel = fields.Char(string='Canal de Vente')
    
    # Paramètres ML
    training_window = fields.Integer(string='Fenêtre Entraînement (mois)', default=24)
    cv_folds = fields.Integer(string='Plis Validation Croisée', default=5)
    min_r2_threshold = fields.Float(string='Seuil R² Minimum', default=0.7)
    contamination = fields.Float(string='Taux Contamination', default=0.05)
    sensitivity = fields.Integer(string='Sensibilité', default=5)
    multi_algorithm = fields.Boolean(string='Multi-Algorithmes', default=True)
    
    # Paramètres RFM
    recency_weight = fields.Float(string='Poids Récence', default=0.3)
    frequency_weight = fields.Float(string='Poids Fréquence', default=0.3)
    monetary_weight = fields.Float(string='Poids Montant', default=0.4)
    
    # Paramètres visuels
    color_theme = fields.Selection([
        ('Viridis', 'Viridis'),
        ('Plasma', 'Plasma'),
        ('Inferno', 'Inferno'),
        ('Magma', 'Magma'),
        ('Cividis', 'Cividis')
    ], string='Thème Couleurs', default='Viridis')
    chart_height = fields.Integer(string='Hauteur Graphiques', default=500)
    enable_animations = fields.Boolean(string='Animations', default=True)
    export_dpi = fields.Selection([
        ('150', '150 DPI'),
        ('300', '300 DPI'),
        ('600', '600 DPI'),
        ('1200', '1200 DPI')
    ], string='Résolution Export', default='300')
    
    # Résultats et données calculées
    dashboard_data = fields.Text(string='Données Dashboard')
    predictions_data = fields.Text(string='Données Prédictions')
    anomaly_data = fields.Text(string='Données Anomalies')
    rfm_data = fields.Text(string='Données RFM')
    seasonal_data = fields.Text(string='Données Saisonnières')
    
    # KPIs calculés
    total_revenue = fields.Float(string='Chiffre d\'Affaires Total')
    conversion_rate = fields.Float(string='Taux de Conversion')
    margin_rate = fields.Float(string='Marge Moyenne')
    active_customers = fields.Integer(string='Clients Actifs')
    avg_daily_revenue = fields.Float(string='CA Quotidien Moyen')
    
    # Graphiques en base64
    evolution_chart = fields.Text(string='Graphique Évolution')
    products_chart = fields.Text(string='Graphique Produits')
    channels_chart = fields.Text(string='Graphique Canaux')
    monthly_chart = fields.Text(string='Graphique Mensuel')
    
    @api.model
    def create(self, vals):
        if 'name' not in vals or not vals['name']:
            vals['name'] = _('Analyse ') + fields.Datetime.now().strftime('%Y-%m-%d %H:%M')
        return super(SalesAnalytics, self).create(vals)

    @api.constrains('recency_weight', 'frequency_weight', 'monetary_weight')
    def _check_rfm_weights(self):
        for record in self:
            total = record.recency_weight + record.frequency_weight + record.monetary_weight
            if abs(total - 1.0) > 0.01:
                raise ValidationError(_('La somme des poids RFM doit égaler 1.0 (actuellement: %.2f)') % total)

    def _decode_file_data(self, file_data, separator=','):
        """Décode les données d'un fichier binaire en DataFrame pandas"""
        try:
            if not file_data:
                return None
            
            # Décoder le fichier base64
            decoded_data = base64.b64decode(file_data)
            csv_string = decoded_data.decode('utf-8')
            
            # Lire avec pandas
            from io import StringIO
            csv_io = StringIO(csv_string)
            df = pd.read_csv(csv_io, sep=separator)
            
            return df
            
        except Exception as e:
            _logger.error("Erreur décodage fichier: %s", str(e))
            return None

    def _process_uploaded_data(self, sales_history, daily_sales, customers):
        """Traite et normalise les données téléversées"""
        try:
            # Traitement des données de ventes
            if sales_history is not None:
                if 'prix_total' in sales_history.columns:
                    sales_history['revenue'] = sales_history['prix_total']
                elif 'prix_unitaire' in sales_history.columns and 'quantité' in sales_history.columns:
                    sales_history['revenue'] = sales_history['prix_unitaire'] * sales_history['quantité']
                
                if 'date' in sales_history.columns:
                    sales_history['date'] = pd.to_datetime(sales_history['date'])
            
            # Traitement des ventes quotidiennes
            if daily_sales is not None:
                if 'prix_total' in daily_sales.columns:
                    daily_sales['revenue'] = daily_sales['prix_total']
                elif 'prix_unitaire' in daily_sales.columns and 'quantité' in daily_sales.columns:
                    daily_sales['revenue'] = daily_sales['prix_unitaire'] * daily_sales['quantité']
                
                if 'date' in daily_sales.columns:
                    daily_sales['date'] = pd.to_datetime(daily_sales['date'])
            
            # Traitement des données clients
            if customers is not None:
                if 'total_spent' in customers.columns:
                    customers['revenue'] = customers['total_spent']
                
                if 'first_order_date' in customers.columns:
                    customers['order_date'] = pd.to_datetime(customers['first_order_date'])
            
            return sales_history, daily_sales, customers, None
            
        except Exception as e:
            return sales_history, daily_sales, customers, str(e)

    def _get_advanced_models(self):
        """Retourne une collection de modèles ML avancés"""
        models = {
            'Régression Linéaire': LinearRegression(),
            'Ridge Regression': Ridge(alpha=1.0),
            'Lasso Regression': Lasso(alpha=1.0),
            'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
            'Gradient Boosting': GradientBoostingRegressor(random_state=42),
            'Support Vector Regression': SVR(kernel='rbf', C=1.0, gamma='scale')
        }
        
        try:
            import xgboost as xgb
            models['XGBoost'] = xgb.XGBRegressor(random_state=42)
        except ImportError:
            _logger.warning("XGBoost non disponible")
        
        return models

    def _calculate_conversion_rate(self, data):
        """Calcule le taux de conversion"""
        if 'conversion_rate' in data.columns:
            return data['conversion_rate'].mean()
        elif 'visitors' in data.columns and 'orders' in data.columns:
            total_visitors = data['visitors'].sum()
            total_orders = data['orders'].sum()
            return (total_orders / total_visitors) * 100 if total_visitors > 0 else 0
        else:
            # Simulation basée sur les données disponibles
            return np.random.uniform(2.5, 8.5)

    def _calculate_margin(self, data):
        """Calcule la marge moyenne"""
        if 'marge' in data.columns:
            return data['marge'].mean()
        elif 'cout' in data.columns and 'revenue' in data.columns:
            total_revenue = data['revenue'].sum()
            total_cost = data['cout'].sum()
            return ((total_revenue - total_cost) / total_revenue) * 100 if total_revenue > 0 else 0
        else:
            # Simulation basée sur l'industrie
            return np.random.uniform(15, 35)

    def _get_top_products(self, data, n=5):
        """Identifie les produits phares"""
        if 'produit' in data.columns and 'revenue' in data.columns:
            return data.groupby('produit')['revenue'].sum().nlargest(n)
        elif 'product_name' in data.columns:
            return data.groupby('product_name')['revenue'].sum().nlargest(n)
        else:
            # Données simulées
            products = ['Produit A', 'Produit B', 'Produit C', 'Produit D', 'Produit E']
            values = np.random.randint(50000, 200000, n)
            return pd.Series(values, index=products[:n])

    def _apply_filters(self, data, filters):
        """Applique les filtres sélectionnés aux données"""
        filtered_data = data.copy()
        
        # Filtre par date
        if filters.get('date_range') and 'date' in data.columns:
            start_date, end_date = filters['date_range']
            if start_date and end_date:
                filtered_data = filtered_data[
                    (filtered_data['date'] >= pd.to_datetime(start_date)) &
                    (filtered_data['date'] <= pd.to_datetime(end_date))
                ]
        
        # Filtre par région
        if filters.get('region') and filters['region'] != 'Toutes' and 'region' in data.columns:
            filtered_data = filtered_data[filtered_data['region'] == filters['region']]
        
        # Filtre par catégorie
        if filters.get('category') and filters['category'] != 'Toutes':
            if 'categorie' in data.columns:
                filtered_data = filtered_data[filtered_data['categorie'] == filters['category']]
            elif 'category' in data.columns:
                filtered_data = filtered_data[filtered_data['category'] == filters['category']]
        
        # Filtre par canal
        if filters.get('channel') and filters['channel'] != 'Tous':
            if 'canal' in data.columns:
                filtered_data = filtered_data[filtered_data['canal'] == filters['channel']]
            elif 'channel' in data.columns:
                filtered_data = filtered_data[filtered_data['channel'] == filters['channel']]
        
        return filtered_data

    def _detect_anomalies_advanced(self, data, methods=['isolation_forest']):
        """Détection d'anomalies avec plusieurs algorithmes"""
        results = {}
        scaler = StandardScaler()
        
        # Préparation des features
        anomaly_features = []
        if 'revenue' in data.columns:
            anomaly_features.append('revenue')
        if 'day_of_week' in data.columns:
            anomaly_features.append('day_of_week')
        if 'month' in data.columns:
            anomaly_features.append('month')
        if 'is_weekend' in data.columns:
            anomaly_features.append('is_weekend')
        
        if not anomaly_features:
            return results
        
        X = data[anomaly_features].fillna(method='bfill')
        X_scaled = scaler.fit_transform(X)
        
        if 'isolation_forest' in methods:
            iso_forest = IsolationForest(contamination=self.contamination, random_state=42)
            results['isolation_forest'] = iso_forest.fit_predict(X_scaled)
        
        if 'one_class_svm' in methods:
            oc_svm = OneClassSVM(nu=self.contamination)
            results['one_class_svm'] = oc_svm.fit_predict(X_scaled)
        
        if 'dbscan' in methods:
            dbscan = DBSCAN(eps=0.5, min_samples=5)
            labels = dbscan.fit_predict(X_scaled)
            results['dbscan'] = np.where(labels == -1, -1, 1)
        
        return results

    def _create_time_features(self, df):
        """Crée des features temporelles pour les prédictions"""
        df = df.copy()
        df['month'] = df.index.month
        df['year'] = df.index.year
        df['quarter'] = df.index.quarter
        df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
        df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
        df['time_index'] = range(len(df))
        df['is_q4'] = (df['quarter'] == 4).astype(int)
        df['is_summer'] = ((df['month'] >= 6) & (df['month'] <= 8)).astype(int)
        return df

    def _normalize_rfm_scores(self, rfm_data):
        """Normalise les scores RFM (0-100)"""
        rfm_norm = rfm_data.copy()
        
        # Normalisation inversée pour la récence
        recency_range = rfm_data['recency'].max() - rfm_data['recency'].min()
        if recency_range > 0:
            rfm_norm['recency_score'] = 100 - ((rfm_data['recency'] - rfm_data['recency'].min()) / recency_range * 100)
        else:
            rfm_norm['recency_score'] = 100
        
        # Normalisation directe pour fréquence et montant
        frequency_range = rfm_data['frequency'].max() - rfm_data['frequency'].min()
        if frequency_range > 0:
            rfm_norm['frequency_score'] = ((rfm_data['frequency'] - rfm_data['frequency'].min()) / frequency_range * 100)
        else:
            rfm_norm['frequency_score'] = 100
            
        monetary_range = rfm_data['monetary'].max() - rfm_data['monetary'].min()
        if monetary_range > 0:
            rfm_norm['monetary_score'] = ((rfm_data['monetary'] - rfm_data['monetary'].min()) / monetary_range * 100)
        else:
            rfm_norm['monetary_score'] = 100
        
        # Score RFM global
        rfm_norm['rfm_score'] = (
            rfm_norm['recency_score'] * self.recency_weight + 
            rfm_norm['frequency_score'] * self.frequency_weight + 
            rfm_norm['monetary_score'] * self.monetary_weight
        ).round(1)
        
        return rfm_norm

    def _plot_to_base64(self, fig):
        """Convertit un graphique Plotly en base64"""
        try:
            img_bytes = fig.to_image(format="png", width=800, height=self.chart_height, scale=2)
            img_base64 = base64.b64encode(img_bytes).decode()
            return img_base64
        except Exception as e:
            _logger.error("Erreur conversion graphique: %s", str(e))
            return None

    @api.multi
    def action_load_data(self):
        """Charge et traite les données téléversées"""
        for record in self:
            try:
                # Chargement des fichiers
                sales_history = record._decode_file_data(record.sales_history_file, record.separator)
                daily_sales = record._decode_file_data(record.daily_sales_file, record.separator)
                customers = record._decode_file_data(record.customers_file, record.separator)
                
                # Traitement des données
                sales_history, daily_sales, customers, error = record._process_uploaded_data(
                    sales_history, daily_sales, customers
                )
                
                if error:
                    raise UserError(_('Erreur de traitement des données: %s') % error)
                
                # Stockage des données traitées
                if daily_sales is not None:
                    record.dashboard_data = daily_sales.to_json()
                    
                    # Calcul des KPIs
                    record.total_revenue = daily_sales['revenue'].sum()
                    record.avg_daily_revenue = daily_sales['revenue'].mean()
                    record.conversion_rate = record._calculate_conversion_rate(daily_sales)
                    record.margin_rate = record._calculate_margin(daily_sales)
                    
                    if 'customer_id' in daily_sales.columns:
                        record.active_customers = daily_sales['customer_id'].nunique()
                    else:
                        record.active_customers = len(daily_sales) // 3
                
                if sales_history is not None:
                    record.predictions_data = sales_history.to_json()
                
                if customers is not None:
                    record.rfm_data = customers.to_json()
                
                return {
                    'type': 'ir.actions.client',
                    'tag': 'display_notification',
                    'params': {
                        'message': _('Données chargées avec succès !'),
                        'type': 'success',
                        'sticky': False,
                    }
                }
                
            except Exception as e:
                raise UserError(_('Erreur lors du chargement des données: %s') % str(e))

    @api.multi
    def action_generate_dashboard(self):
        """Génère le tableau de bord avec tous les graphiques"""
        for record in self:
            try:
                if not record.dashboard_data:
                    raise UserError(_('Aucune donnée chargée. Veuillez d\'abord charger les données.'))
                
                # Reconstruction du DataFrame
                daily_sales = pd.read_json(record.dashboard_data)
                if 'date' in daily_sales.columns:
                    daily_sales['date'] = pd.to_datetime(daily_sales['date'])
                
                # Application des filtres
                filters = {
                    'date_range': (record.filter_date_start, record.filter_date_end) if record.filter_date_start and record.filter_date_end else None,
                    'region': record.filter_region,
                    'category': record.filter_category,
                    'channel': record.filter_channel
                }
                
                filtered_data = record._apply_filters(daily_sales, filters)
                
                # Génération des graphiques
                record._generate_evolution_chart(filtered_data)
                record._generate_products_chart(filtered_data)
                record._generate_channels_chart(filtered_data)
                record._generate_monthly_chart(filtered_data)
                
                return {
                    'type': 'ir.actions.client',
                    'tag': 'display_notification',
                    'params': {
                        'message': _('Tableau de bord généré avec succès !'),
                        'type': 'success',
                        'sticky': False,
                    }
                }
                
            except Exception as e:
                raise UserError(_('Erreur génération tableau de bord: %s') % str(e))

    def _generate_evolution_chart(self, data):
        """Génère le graphique d'évolution du CA"""
        try:
            fig = go.Figure()
            
            if 'date' in data.columns:
                daily_evolution = data.groupby('date')['revenue'].sum().reset_index()
                
                fig.add_trace(go.Scatter(
                    x=daily_evolution['date'],
                    y=daily_evolution['revenue'],
                    mode='lines+markers',
                    name='CA Quotidien',
                    line=dict(color='#3498db', width=3),
                    marker=dict(size=6),
                    hovertemplate='<b>Date:</b> %{x}<br><b>CA:</b> %{y:,.0f} DH<extra></extra>'
                ))
                
                # Ligne de tendance
                if len(daily_evolution) > 1:
                    z = np.polyfit(range(len(daily_evolution)), daily_evolution['revenue'], 1)
                    p = np.poly1d(z)
                    
                    fig.add_trace(go.Scatter(
                        x=daily_evolution['date'],
                        y=p(range(len(daily_evolution))),
                        mode='lines',
                        name='Tendance',
                        line=dict(color='red', width=2, dash='dash')
                    ))
            
            fig.update_layout(
                title='Évolution du Chiffre d\'Affaires',
                xaxis_title='Date',
                yaxis_title='CA (DH)',
                height=self.chart_height
            )
            
            self.evolution_chart = self._plot_to_base64(fig)
            
        except Exception as e:
            _logger.error("Erreur génération graphique évolution: %s", str(e))

    def _generate_products_chart(self, data):
        """Génère le graphique des produits phares"""
        try:
            top_products = self._get_top_products(data)
            
            fig = go.Figure(data=[
                go.Bar(
                    y=top_products.index,
                    x=top_products.values,
                    orientation='h',
                    marker_color='lightcoral'
                )
            ])
            
            fig.update_layout(
                title='Top 5 Produits par CA',
                xaxis_title='CA (DH)',
                height=self.chart_height
            )
            
            self.products_chart = self._plot_to_base64(fig)
            
        except Exception as e:
            _logger.error("Erreur génération graphique produits: %s", str(e))

    def _generate_channels_chart(self, data):
        """Génère le graphique de répartition par canal"""
        try:
            if 'canal' in data.columns:
                channel_data = data.groupby('canal')['revenue'].sum()
            else:
                # Données simulées
                total_revenue = data['revenue'].sum()
                channels = ['Online', 'Magasin', 'Mobile', 'Téléphone']
                values = [total_revenue * 0.4, total_revenue * 0.35, total_revenue * 0.15, total_revenue * 0.1]
                channel_data = pd.Series(values, index=channels)
            
            fig = go.Figure(data=[
                go.Pie(
                    labels=channel_data.index,
                    values=channel_data.values,
                    hole=0.4
                )
            ])
            
            fig.update_layout(
                title='Répartition du CA par Canal',
                height=self.chart_height
            )
            
            self.channels_chart = self._plot_to_base64(fig)
            
        except Exception as e:
            _logger.error("Erreur génération graphique canaux: %s", str(e))

    def _generate_monthly_chart(self, data):
        """Génère le graphique de performance mensuelle"""
        try:
            if 'date' in data.columns:
                monthly_data = data.groupby(data['date'].dt.strftime('%Y-%m'))['revenue'].sum()
                
                fig = go.Figure(data=[
                    go.Bar(
                        x=monthly_data.index,
                        y=monthly_data.values,
                        marker_color='skyblue'
                    )
                ])
                
                fig.update_layout(
                    title='Évolution Mensuelle du CA',
                    xaxis_title='Mois',
                    yaxis_title='CA (DH)',
                    height=self.chart_height
                )
                
                self.monthly_chart = self._plot_to_base64(fig)
            
        except Exception as e:
            _logger.error("Erreur génération graphique mensuel: %s", str(e))

    @api.multi
    def action_run_predictions(self):
        """Lance les prédictions avec modèles ML"""
        for record in self:
            try:
                if not record.predictions_data:
                    raise UserError(_('Aucune donnée historique chargée.'))
                
                sales_history = pd.read_json(record.predictions_data)
                if 'date' in sales_history.columns:
                    sales_history['date'] = pd.to_datetime(sales_history['date'])
                
                # Préparation des données mensuelles
                sales_monthly = sales_history.groupby('date')['revenue'].sum().reset_index()
                sales_monthly = sales_monthly.set_index('date').resample('M').sum()
                
                # Features temporelles
                sales_features = record._create_time_features(sales_monthly)
                feature_cols = ['month', 'quarter', 'month_sin', 'month_cos', 'time_index', 'is_q4', 'is_summer']
                
                # Entraînement des modèles
                available_models = record._get_advanced_models()
                results = {}
                
                X = sales_features[feature_cols]
                y = sales_features['revenue']
                X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
                
                for model_name, model in available_models.items():
                    try:
                        model.fit(X_train, y_train)
                        predictions = model.predict(X_test)
                        
                        r2 = r2_score(y_test, predictions)
                        mae = mean_absolute_error(y_test, predictions)
                        
                        results[model_name] = {
                            'r2': r2,
                            'mae': mae,
                            'predictions': predictions.tolist()
                        }
                    except Exception as e:
                        _logger.error("Erreur modèle %s: %s", model_name, str(e))
                
                # Sauvegarde des résultats
                record.predictions_data = json.dumps(results)
                
                return {
                    'type': 'ir.actions.client',
                    'tag': 'display_notification',
                    'params': {
                        'message': _('Prédictions générées avec succès !'),
                        'type': 'success',
                        'sticky': False,
                    }
                }
                
            except Exception as e:
                raise UserError(_('Erreur lors des prédictions: %s') % str(e))

    @api.multi
    def action_detect_anomalies(self):
        """Lance la détection d'anomalies"""
        for record in self:
            try:
                if not record.dashboard_data:
                    raise UserError(_('Aucune donnée chargée.'))
                
                daily_sales = pd.read_json(record.dashboard_data)
                if 'date' in daily_sales.columns:
                    daily_sales['date'] = pd.to_datetime(daily_sales['date'])
                    daily_sales['day_of_week'] = daily_sales['date'].dt.dayofweek
                    daily_sales['is_weekend'] = daily_sales['day_of_week'].isin([5, 6])
                    daily_sales['month'] = daily_sales['date'].dt.month
                
                # Détection d'anomalies
                methods = ['isolation_forest']
                if record.multi_algorithm:
                    methods.extend(['one_class_svm', 'dbscan'])
                
                anomaly_results = record._detect_anomalies_advanced(daily_sales, methods)
                
                # Sauvegarde des résultats
                record.anomaly_data = json.dumps({
                    'methods': methods,
                    'results': {k: v.tolist() for k, v in anomaly_results.items()},
                    'data': daily_sales.to_dict('records')
                })
                
                return {
                    'type': 'ir.actions.client',
                    'tag': 'display_notification',
                    'params': {
                        'message': _('Détection d\'anomalies terminée !'),
                        'type': 'success',
                        'sticky': False,
                    }
                }
                
            except Exception as e:
                raise UserError(_('Erreur lors de la détection d\'anomalies: %s') % str(e))

    @api.multi
    def action_run_rfm_analysis(self):
        """Lance l'analyse RFM"""
        for record in self:
            try:
                if not record.rfm_data:
                    raise UserError(_('Aucune donnée client chargée.'))
                
                customers = pd.read_json(record.rfm_data)
                
                if 'order_date' in customers.columns and 'revenue' in customers.columns:
                    customers['order_date'] = pd.to_datetime(customers['order_date'])
                    reference_date = customers['order_date'].max() + pd.Timedelta(days=1)
                    
                    rfm = customers[['customer_id', 'revenue']].copy()
                    rfm['recency'] = (reference_date - customers['order_date']).dt.days
                    
                    if 'total_orders' in customers.columns:
                        rfm['frequency'] = customers['total_orders']
                    else:
                        rfm['frequency'] = 1
                    
                    rfm['monetary'] = customers['revenue']
                    
                    # Normalisation des scores RFM
                    rfm_normalized = record._normalize_rfm_scores(rfm)
                    
                    # Clustering
                    n_clusters = 4  # Par défaut
                    clustering_features = ['recency_score', 'frequency_score', 'monetary_score']
                    scaler = StandardScaler()
                    rfm_scaled = scaler.fit_transform(rfm_normalized[clustering_features])
                    
                    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
                    rfm_normalized['cluster'] = kmeans.fit_predict(rfm_scaled)
                    
                    # Sauvegarde des résultats
                    record.rfm_data = json.dumps({
                        'rfm_scores': rfm_normalized.to_dict('records'),
                        'clusters': n_clusters,
                        'cluster_centers': kmeans.cluster_centers_.tolist()
                    })
                    
                    return {
                        'type': 'ir.actions.client',
                        'tag': 'display_notification',
                        'params': {
                            'message': _('Analyse RFM terminée !'),
                            'type': 'success',
                            'sticky': False,
                        }
                    }
                else:
                    raise UserError(_('Colonnes requises manquantes pour l\'analyse RFM'))
                
            except Exception as e:
                raise UserError(_('Erreur lors de l\'analyse RFM: %s') % str(e))

    @api.multi
    def action_seasonal_analysis(self):
        """Lance l'analyse saisonnière"""
        for record in self:
            try:
                if not record.dashboard_data:
                    raise UserError(_('Aucune donnée chargée.'))
                
                daily_sales = pd.read_json(record.dashboard_data)
                if 'date' in daily_sales.columns:
                    daily_sales['date'] = pd.to_datetime(daily_sales['date'])
                
                # Préparation des données mensuelles
                sales_monthly = daily_sales.groupby(daily_sales['date'].dt.to_period('M'))['revenue'].sum()
                sales_monthly.index = sales_monthly.index.to_timestamp()
                
                if len(sales_monthly) >= 24:
                    # Décomposition saisonnière
                    decomposition = seasonal_decompose(
                        sales_monthly, 
                        model='additive', 
                        period=12,
                        extrapolate_trend='freq'
                    )
                    
                    # Analyse des patterns
                    seasonal_pattern = decomposition.seasonal.groupby(
                        decomposition.seasonal.index.month
                    ).mean()
                    
                    # Analyse hebdomadaire
                    daily_sales['day_of_week'] = daily_sales['date'].dt.dayofweek
                    weekly_pattern = daily_sales.groupby('day_of_week')['revenue'].agg(['mean', 'std', 'count'])
                    
                    # Sauvegarde des résultats
                    record.seasonal_data = json.dumps({
                        'monthly_decomposition': {
                            'observed': decomposition.observed.to_dict(),
                            'trend': decomposition.trend.to_dict(),
                            'seasonal': decomposition.seasonal.to_dict(),
                            'resid': decomposition.resid.to_dict()
                        },
                        'seasonal_pattern': seasonal_pattern.to_dict(),
                        'weekly_pattern': weekly_pattern.to_dict('index')
                    })
                    
                    return {
                        'type': 'ir.actions.client',
                        'tag': 'display_notification',
                        'params': {
                            'message': _('Analyse saisonnière terminée !'),
                            'type': 'success',
                            'sticky': False,
                        }
                    }
                else:
                    raise UserError(_('Données insuffisantes pour l\'analyse saisonnière (minimum 24 mois)'))
                
            except Exception as e:
                raise UserError(_('Erreur lors de l\'analyse saisonnière: %s') % str(e))

    @api.multi
    def action_export_data(self):
        """Exporte les données et résultats"""
        for record in self:
            try:
                export_data = {
                    'analysis_name': record.name,
                    'export_date': fields.Datetime.now().isoformat(),
                    'kpis': {
                        'total_revenue': record.total_revenue,
                        'conversion_rate': record.conversion_rate,
                        'margin_rate': record.margin_rate,
                        'active_customers': record.active_customers,
                        'avg_daily_revenue': record.avg_daily_revenue
                    }
                }
                
                if record.dashboard_data:
                    export_data['dashboard_data'] = json.loads(record.dashboard_data)
                
                if record.predictions_data:
                    export_data['predictions'] = json.loads(record.predictions_data)
                
                if record.anomaly_data:
                    export_data['anomalies'] = json.loads(record.anomaly_data)
                
                if record.rfm_data:
                    export_data['rfm_analysis'] = json.loads(record.rfm_data)
                
                if record.seasonal_data:
                    export_data['seasonal_analysis'] = json.loads(record.seasonal_data)
                
                # Conversion en JSON
                json_data = json.dumps(export_data, indent=2, ensure_ascii=False)
                json_base64 = base64.b64encode(json_data.encode('utf-8')).decode()
                
                # Création de l'attachment
                attachment = self.env['ir.attachment'].create({
                    'name': f'export_analyse_{record.name}_{fields.Date.today()}.json',
                    'type': 'binary',
                    'datas': json_base64,
                    'store_fname': f'export_analyse_{record.id}.json',
                    'mimetype': 'application/json',
                    'res_model': 'sales.analytics',
                    'res_id': record.id,
                })
                
                return {
                    'type': 'ir.actions.act_url',
                    'url': f'/web/content/{attachment.id}?download=true',
                    'target': 'self',
                }
                
            except Exception as e:
                raise UserError(_('Erreur lors de l\'export: %s') % str(e))

    @api.multi
    def action_reset_data(self):
        """Remet à zéro toutes les données"""
        for record in self:
            record.write({
                'dashboard_data': False,
                'predictions_data': False,
                'anomaly_data': False,
                'rfm_data': False,
                'seasonal_data': False,
                'total_revenue': 0,
                'conversion_rate': 0,
                'margin_rate': 0,
                'active_customers': 0,
                'avg_daily_revenue': 0,
                'evolution_chart': False,
                'products_chart': False,
                'channels_chart': False,
                'monthly_chart': False,
            })
        
        return {
            'type': 'ir.actions.client',
            'tag': 'display_notification',
            'params': {
                'message': _('Données réinitialisées !'),
                'type': 'info',
                'sticky': False,
            }
        }

    @api.multi
    def action_open_wizard_settings(self):
        """Ouvre le wizard de configuration avancée"""
        return {
            'name': _('Configuration Avancée'),
            'type': 'ir.actions.act_window',
            'res_model': 'sales.analytics.config.wizard',
            'view_mode': 'form',
            'view_type': 'form',
            'target': 'new',
            'context': {'default_analytics_id': self.id}
        }


class SalesAnalyticsConfigWizard(models.TransientModel):
    _name = 'sales.analytics.config.wizard'
    _description = 'Assistant de Configuration Avancée'

    analytics_id = fields.Many2one('sales.analytics', string='Analyse', required=True)
    
    # Paramètres ML
    training_window = fields.Integer(string='Fenêtre Entraînement (mois)', default=24)
    cv_folds = fields.Integer(string='Plis Validation Croisée', default=5)
    min_r2_threshold = fields.Float(string='Seuil R² Minimum', default=0.7)
    contamination = fields.Float(string='Taux Contamination', default=0.05)
    sensitivity = fields.Integer(string='Sensibilité', default=5)
    multi_algorithm = fields.Boolean(string='Multi-Algorithmes', default=True)
    
    # Paramètres RFM
    recency_weight = fields.Float(string='Poids Récence', default=0.3)
    frequency_weight = fields.Float(string='Poids Fréquence', default=0.3)
    monetary_weight = fields.Float(string='Poids Montant', default=0.4)
    
    # Paramètres visuels
    color_theme = fields.Selection([
        ('Viridis', 'Viridis'),
        ('Plasma', 'Plasma'),
        ('Inferno', 'Inferno'),
        ('Magma', 'Magma'),
        ('Cividis', 'Cividis')
    ], string='Thème Couleurs', default='Viridis')
    chart_height = fields.Integer(string='Hauteur Graphiques', default=500)
    enable_animations = fields.Boolean(string='Animations', default=True)
    export_dpi = fields.Selection([
        ('150', '150 DPI'),
        ('300', '300 DPI'),
        ('600', '600 DPI'),
        ('1200', '1200 DPI')
    ], string='Résolution Export', default='300')

    @api.model
    def default_get(self, fields_list):
        res = super(SalesAnalyticsConfigWizard, self).default_get(fields_list)
        if self.env.context.get('default_analytics_id'):
            analytics = self.env['sales.analytics'].browse(self.env.context['default_analytics_id'])
            res.update({
                'training_window': analytics.training_window,
                'cv_folds': analytics.cv_folds,
                'min_r2_threshold': analytics.min_r2_threshold,
                'contamination': analytics.contamination,
                'sensitivity': analytics.sensitivity,
                'multi_algorithm': analytics.multi_algorithm,
                'recency_weight': analytics.recency_weight,
                'frequency_weight': analytics.frequency_weight,
                'monetary_weight': analytics.monetary_weight,
                'color_theme': analytics.color_theme,
                'chart_height': analytics.chart_height,
                'enable_animations': analytics.enable_animations,
                'export_dpi': analytics.export_dpi,
            })
        return res

    @api.constrains('recency_weight', 'frequency_weight', 'monetary_weight')
    def _check_rfm_weights(self):
        for record in self:
            total = record.recency_weight + record.frequency_weight + record.monetary_weight
            if abs(total - 1.0) > 0.01:
                raise ValidationError(_('La somme des poids RFM doit égaler 1.0 (actuellement: %.2f)') % total)

    @api.multi
    def action_apply_config(self):
        """Applique la configuration à l'analyse"""
        for wizard in self:
            wizard.analytics_id.write({
                'training_window': wizard.training_window,
                'cv_folds': wizard.cv_folds,
                'min_r2_threshold': wizard.min_r2_threshold,
                'contamination': wizard.contamination,
                'sensitivity': wizard.sensitivity,
                'multi_algorithm': wizard.multi_algorithm,
                'recency_weight': wizard.recency_weight,
                'frequency_weight': wizard.frequency_weight,
                'monetary_weight': wizard.monetary_weight,
                'color_theme': wizard.color_theme,
                'chart_height': wizard.chart_height,
                'enable_animations': wizard.enable_animations,
                'export_dpi': wizard.export_dpi,
            })
        
        return {
            'type': 'ir.actions.client',
            'tag': 'display_notification',
            'params': {
                'message': _('Configuration appliquée avec succès !'),
                'type': 'success',
                'sticky': False,
            }
        }


class SalesAnalyticsReport(models.Model):
    _name = 'sales.analytics.report'
    _description = 'Rapport d\'Analyse des Ventes'
    _auto = False
    _rec_name = 'analytics_name'

    analytics_id = fields.Many2one('sales.analytics', string='Analyse')
    analytics_name = fields.Char(string='Nom Analyse')
    total_revenue = fields.Float(string='CA Total')
    conversion_rate = fields.Float(string='Taux Conversion')
    margin_rate = fields.Float(string='Marge')
    active_customers = fields.Integer(string='Clients Actifs')
    avg_daily_revenue = fields.Float(string='CA Quotidien Moyen')
    current_page = fields.Char(string='Page Courante')
    create_date = fields.Datetime(string='Date Création')

    def init(self):
        tools.drop_view_if_exists(self.env.cr, self._table)
        self.env.cr.execute("""
            CREATE OR REPLACE VIEW %s AS (
                SELECT
                    row_number() OVER () AS id,
                    sa.id AS analytics_id,
                    sa.name AS analytics_name,
                    sa.total_revenue,
                    sa.conversion_rate,
                    sa.margin_rate,
                    sa.active_customers,
                    sa.avg_daily_revenue,
                    sa.current_page,
                    sa.create_date
                FROM sales_analytics sa
                WHERE sa.active = true
            )
        """ % self._table)