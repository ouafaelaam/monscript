# -*- coding: utf-8 -*-
{
    'name': 'monscript',
    'version': '18.0.0.1',
    'category': 'Sales/Analytics',
    'summary': 'Outil d\'analyse avancée des ventes avec Machine Learning et BI',
    'description': '''
        Module d'analyse des ventes avec fonctionnalités avancées:
        ============================================================
        
        *  Tableau de bord interactif avec KPIs
        *  Prédictions ML (Random Forest, XGBoost, etc.)
        *  Détection automatique d'anomalies
        *  Segmentation RFM des clients
        *  Analyse saisonnière complète
        *  Interface moderne et responsive
        *  Graphiques interactifs
        *  Export des données et rapports
        
        Idéal pour les équipes sales et marketing qui veulent
        transformer leurs données en insights actionnables.
    ''',
    'author': 'Votre Entreprise',
    'website': 'https://www.votre-entreprise.com',
    'license': 'LGPL-3',
    'depends': [
        'base',
        'web',
        'sale',
    ],
    'data': [
        'security/ir.model.access.csv',
        'views/mon_vue.xml',
    ],
    'assets': {
        'web.assets_backend': [
            'monscript/static/src/css/sales_analytics.css',
            'monscript/static/src/js/sales_analytics.js',
        ],
    },
    'demo': [],
    'installable': True,
    'auto_install': False,
    'application': True,
    'sequence': 10,
    'price': 0,
    'currency': 'EUR',
    'images': ['static/description/icon.png'],
    'external_dependencies': {
        'python': []
    },
}