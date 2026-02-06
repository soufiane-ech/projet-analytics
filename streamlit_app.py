import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
import numpy as np
from matplotlib.ticker import FuncFormatter

# =============================
# CONFIGURATION
# =============================
st.set_page_config(
    page_title="Customer Behavior Analytics Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Style CSS professionnel type Power BI
st.markdown("""
<style>
    /* Style global */
    .main {
        padding: 0rem 1rem;
    }
    
    /* En-tête principal */
    .dashboard-header {
        background: linear-gradient(90deg, #1a1a2e 0%, #16213e 100%);
        padding: 2rem 2rem;
        border-radius: 0px;
        color: white;
        margin: -1rem -1rem 2rem -1rem;
        box-shadow: 0 2px 10px rgba(0,0,0,0.1);
    }
    
    /* Cards modernes */
    .metric-card {
        background: white;
        padding: 1.5rem;
        border-radius: 8px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.08);
        border-top: 4px solid;
        transition: transform 0.2s;
    }
    
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 8px rgba(0,0,0,0.12);
    }
    
    /* Section headers */
    .section-header {
        font-size: 1.5rem;
        font-weight: 600;
        color: #1a1a2e;
        margin: 2rem 0 1rem 0;
        padding-bottom: 0.5rem;
        border-bottom: 2px solid #e6e6e6;
    }
    
    /* Sidebar stylisée */
    .sidebar-header {
        background: linear-gradient(90deg, #2d4059 0%, #222831 100%);
        padding: 1.5rem;
        color: white;
        margin: -1rem -1rem 2rem -1rem;
        text-align: center;
    }
    
    /* Boutons */
    .stButton > button {
        background: linear-gradient(90deg, #00b4d8 0%, #0077b6 100%);
        color: white;
        font-weight: 500;
        border: none;
        border-radius: 4px;
        padding: 0.75rem 1.5rem;
        transition: all 0.3s;
    }
    
    .stButton > button:hover {
        background: linear-gradient(90deg, #0096c7 0%, #005a8c 100%);
        transform: translateY(-1px);
        box-shadow: 0 4px 12px rgba(0, 116, 217, 0.3);
    }
    
    /* File uploader amélioré */
    .uploadedFile {
        border: 2px dashed #0074D9;
        border-radius: 8px;
        padding: 2rem;
        background: #f8fafc;
        text-align: center;
        margin: 1rem 0;
    }
    
    /* Tabs stylisés - MODIFIÉ POUR TITRES PLUS GRANDS */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0px;
        background-color: #f8f9fa;
        padding: 8px;
        border-radius: 10px;
        height: 75px;
    }
    
    .stTabs [data-baseweb="tab"] {
        height: 59px;
        padding: 0 25px;
        background-color: transparent;
        border-radius: 8px;
        color: #495057;
        font-size: 18px; /* Augmenté */
        font-weight: 600; /* Plus gras */
        white-space: nowrap;
        display: flex;
        align-items: center;
        justify-content: center;
        flex: 1; /* Pour répartir sur toute la largeur */
        min-width: 0;
        letter-spacing: 0.5px; /* Espacement des lettres */
    }
    
    .stTabs [data-baseweb="tab"] span {
        font-size: 18px; /* Augmenté */
        margin-right: 8px; /* Espace entre icône et texte */
    }
    
    .stTabs [aria-selected="true"] {
        background-color: white !important;
        color: #0074D9 !important;
        font-weight: 700; /* Plus gras */
        box-shadow: 0 3px 12px rgba(0,0,0,0.18);
        font-size: 19px; /* Légèrement plus grand */
        border: 1px solid #e0e0e0;
    }
    
    /* Dataframe styling */
    .dataframe {
        border-radius: 8px;
        overflow: hidden;
        box-shadow: 0 2px 4px rgba(0,0,0,0.08);
    }
    
    /* Spinner */
    .stSpinner > div {
        border-color: #0074D9;
    }
</style>
""", unsafe_allow_html=True)

# Configuration des graphiques
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")
COLOR_PALETTE = ['#0074D9', '#FF4136', '#2ECC40', '#FF851B', '#7FDBFF', '#B10DC9', '#FFDC00', '#001f3f', '#39CCCC', '#01FF70']

# =============================
# EN-TÊTE PRINCIPAL
# =============================
st.markdown("""
<div class="dashboard-header">
    <div style="display: flex; align-items: center; gap: 1rem;">
        <div style="font-size: 2.5rem;"></div>
        <div>
            <h1 style="margin: 0; font-size: 2rem;">Customer Behavior Analytics Dashboard</h1>
            <p style="margin: 0.5rem 0 0 0; opacity: 0.9; font-size: 1.1rem;">
                Advanced Customer Segmentation • Purchase Scoring • Behavioral Insights
            </p>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

MODEL_DIR = "modelss"

# =============================
# SIDEBAR - UPLOAD & CONTROLS
# =============================
with st.sidebar:
    st.markdown('<div class="sidebar-header">📤 Data Management</div>', unsafe_allow_html=True)
    
    uploaded_file = st.file_uploader(
        "**Upload Customer Data File**",
        type=["csv", "xlsx"],
        help="Upload your customer data file (CSV or Excel format)",
        key="data_uploader"
    )
    
    if uploaded_file is not None:
        st.success(f"**✓ File loaded successfully**")
        st.caption(f"File: {uploaded_file.name}")
    
    st.markdown("---")
    
# =============================
# CHARGEMENT DES MODÈLES
# =============================
@st.cache_resource
def load_models():
    purchase_pipeline = joblib.load(os.path.join(MODEL_DIR, "purchase_pipeline.pkl"))
    kmeans = joblib.load(os.path.join(MODEL_DIR, "kmeans_model.pkl"))
    scaler_cluster = joblib.load(os.path.join(MODEL_DIR, "scaler_cluster.pkl"))
    return purchase_pipeline, kmeans, scaler_cluster

purchase_pipeline, kmeans, scaler_cluster = load_models()

# =============================
# CLUSTER BUSINESS NAMES
# =============================
CLUSTER_LABELS = {
    0: "Low Engagement Browsers",
    1: "Occasional Buyers",
    2: "Price-Sensitive Customers",
    3: "Loyal Customers",
    4: "High-Value / Premium Customers"
}

CLUSTER_COLORS = {
    0: '#FF6B6B',  # Rouge pour faible engagement
    1: '#4ECDC4',  # Turquoise pour acheteurs occasionnels
    2: '#45B7D1',  # Bleu clair pour sensibles au prix
    3: '#96CEB4',  # Vert pour clients fidèles
    4: '#FFEAA7'   # Jaune pour haute valeur
}

# =============================
# VÉRIFICATION DU FICHIER
# =============================
if uploaded_file is None:
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown("""
        <div style='text-align: center; padding: 4rem 2rem; background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%); border-radius: 12px;'>
            <div style='font-size: 4rem; margin-bottom: 1rem;'>📁</div>
            <h3 style='color: #2d4059;'>Ready for Analysis</h3>
            <p style='color: #666; max-width: 400px; margin: 0 auto;'>
                Upload your customer data file to unlock powerful analytics and insights
            </p>
            <div style='margin-top: 2rem; padding: 1rem; background: white; border-radius: 8px; display: inline-block;'>
                <strong>Supported formats:</strong> CSV, Excel (.xlsx)
            </div>
        </div>
        """, unsafe_allow_html=True)
    st.stop()

# =============================
# LECTURE DES DONNÉES
# =============================
try:
    if uploaded_file.name.endswith(".csv"):
        df = pd.read_csv(uploaded_file)
    else:
        df = pd.read_excel(uploaded_file)
    
    st.sidebar.success(f"✅ **{len(df):,}** records loaded")
    
except Exception as e:
    st.error(f"**Error reading file:** {str(e)}")
    st.stop()

# =============================
# REQUIRED COLUMNS
# =============================
required_columns = [
    "id",
    "Age","AnnualIncome","NumberOfPurchases","TimeSpentOnWebsite",
    "CustomerTenureYears","LastPurchaseDaysAgo","Gender",
    "ProductCategory","PreferredDevice","Region","ReferralSource",
    "CustomerSegment","LoyaltyProgram","DiscountsAvailed",
    "SessionCount","CustomerSatisfaction"
]

missing = [c for c in required_columns if c not in df.columns]
if missing:
    st.error(f"**Missing required columns:**")
    st.error(", ".join(missing))
    st.warning("Please ensure your dataset contains all required columns.")
    st.stop()

# =============================
# PRÉDICTIONS
# =============================
with st.spinner("🔄 Running analytics models..."):
    # Purchase prediction
    X_purchase = df[required_columns[1:]]
    df["purchase_probability"] = purchase_pipeline.predict_proba(X_purchase)[:, 1]
    df["PurchaseStatus"] = purchase_pipeline.predict(X_purchase)
    
    # Cluster prediction
    cluster_features = [
        "AnnualIncome","NumberOfPurchases","TimeSpentOnWebsite",
        "CustomerTenureYears","LastPurchaseDaysAgo",
        "SessionCount","DiscountsAvailed","CustomerSatisfaction"
    ]
    
    X_cluster_scaled = scaler_cluster.transform(df[cluster_features])
    df["CustomerCluster"] = kmeans.predict(X_cluster_scaled)
    df["ClusterName"] = df["CustomerCluster"].map(CLUSTER_LABELS)

# =============================
# DASHBOARD PRINCIPAL - ONGLETS
# =============================
# Supprimer l'onglet Insights et garder seulement 4 onglets
tab1, tab2, tab3, tab4 = st.tabs([
    "📈 OVERVIEW ", 
    "🎯 SEGMENTATION ", 
    "📊 BEHAVIOR ", 
    "❤️ LOYALTY "
])

# =============================
# TAB 1: OVERVIEW
# =============================
with tab1:
    st.markdown('<div class="section-header">Executive Summary</div>', unsafe_allow_html=True)
    
    # Métriques principales
    conversion_rate = df["PurchaseStatus"].mean() * 100
    abandon_rate = 100 - conversion_rate
    
    col1, col2, col3, col4, col5 = st.columns(5)
    
    metric_styles = [
        ("#0074D9", "#1a1a2e"),  # Clients analysés
        ("#FF4136", "#b33939"),  # Taux d'abandon
        ("#2ECC40", "#218c74"),  # Taux de conversion
        ("#FF851B", "#cc8e35"),  # Probabilité moyenne
        ("#B10DC9", "#8c7ae6")   # Clusters détectés
    ]
    
    metrics = [
        (len(df), "Customers Analyzed"),
        (f"{abandon_rate:.1f}%", "Abandonment Rate"),
        (f"{conversion_rate:.1f}%", "Conversion Rate"),
        (f"{df['purchase_probability'].mean():.3f}", "Avg Probability"),
        (df["CustomerCluster"].nunique(), "Segments Detected")
    ]
    
    for idx, ((value, label), (color, border_color)) in enumerate(zip(metrics, metric_styles)):
        with [col1, col2, col3, col4, col5][idx]:
            st.markdown(f"""
            <div class="metric-card" style="border-top-color: {border_color};">
                <div style="font-size: 0.85rem; color: #666; font-weight: 500; margin-bottom: 0.5rem;">{label}</div>
                <div style="font-size: 1.8rem; font-weight: 700; color: {color};">{value}</div>
            </div>
            """, unsafe_allow_html=True)
    
    # Distribution des probabilités - Style Power BI
    st.markdown("### Probability Distribution Analysis")
    
    col1, col2 = st.columns([3, 1])
    
    with col1:
        fig, ax = plt.subplots(figsize=(10, 5))
        
        # Histogramme avec courbe KDE
        sns.histplot(df["purchase_probability"], bins=30, kde=True, 
                     color='#0074D9', alpha=0.7, ax=ax, edgecolor='white', linewidth=0.5)
        
        # Ligne de moyenne
        mean_prob = df["purchase_probability"].mean()
        ax.axvline(mean_prob, color='#FF4136', linestyle='--', linewidth=2, 
                  label=f'Mean: {mean_prob:.3f}')
        
        # Seuils de décision
        ax.axvline(0.5, color='#2ECC40', linestyle=':', linewidth=1.5, alpha=0.7, label='Decision Threshold')
        ax.axvline(0.7, color='#FF851B', linestyle=':', linewidth=1.5, alpha=0.7, label='High Potential')
        
        ax.set_xlabel("Purchase Probability", fontsize=12, fontweight='medium')
        ax.set_ylabel("Number of Customers", fontsize=12, fontweight='medium')
        ax.set_title("Customer Purchase Probability Distribution", fontsize=14, fontweight='bold', pad=20)
        
        # Grille stylisée
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
        ax.legend(frameon=True, fancybox=True, shadow=True)
        
        # Style professionnel
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        plt.tight_layout()
        st.pyplot(fig)
    
    with col2:
        st.markdown("### 📊 Quick Stats")
        stats_data = {
            'Metric': ['Mean', 'Median', 'Std Dev', '25th Pctl', '75th Pctl', 'Skewness'],
            'Value': [
                f"{df['purchase_probability'].mean():.4f}",
                f"{df['purchase_probability'].median():.4f}",
                f"{df['purchase_probability'].std():.4f}",
                f"{df['purchase_probability'].quantile(0.25):.4f}",
                f"{df['purchase_probability'].quantile(0.75):.4f}",
                f"{df['purchase_probability'].skew():.3f}"
            ]
        }
        stats_df = pd.DataFrame(stats_data)
        st.dataframe(stats_df, use_container_width=True, hide_index=True)
        
        # Segments de potentiel
        high_pot = (df["purchase_probability"] >= 0.7).mean() * 100
        med_pot = ((df["purchase_probability"] >= 0.4) & (df["purchase_probability"] < 0.7)).mean() * 100
        low_pot = (df["purchase_probability"] < 0.4).mean() * 100
        
        st.metric("🔥 High Potential", f"{high_pot:.1f}%")
        st.metric("⚠️ Medium Potential", f"{med_pot:.1f}%")
        st.metric("❄️ Low Potential", f"{low_pot:.1f}%")

# =============================
# TAB 2: SEGMENTATION
# =============================
with tab2:
    st.markdown('<div class="section-header">Customer Segmentation Analysis</div>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # Répartition des clusters - Chart Power BI
        st.markdown("### Customer Segment Distribution")
        fig, ax = plt.subplots(figsize=(10, 5))
        
        cluster_counts = df["ClusterName"].value_counts()
        # Récupérer les indices numériques pour les couleurs
        cluster_indices = [df[df['ClusterName'] == name]['CustomerCluster'].iloc[0] for name in cluster_counts.index]
        colors = [CLUSTER_COLORS.get(idx, '#999999') for idx in cluster_indices]
        
        bars = ax.barh(cluster_counts.index.astype(str), cluster_counts.values, 
                       color=colors, edgecolor='white', linewidth=1)
        
        # Ajouter les valeurs sur les barres
        for bar in bars:
            width = bar.get_width()
            ax.text(width + (max(cluster_counts.values) * 0.01), 
                   bar.get_y() + bar.get_height()/2,
                   f'{int(width):,}', 
                   va='center', ha='left', fontweight='bold', fontsize=10)
        
        ax.set_xlabel("Number of Customers", fontsize=12, fontweight='medium')
        ax.set_title("Customer Segment Distribution", fontsize=14, fontweight='bold', pad=20)
        
        # Supprimer les bordures
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_visible(False)
        
        plt.tight_layout()
        st.pyplot(fig)
    
    with col2:
        st.markdown("### 📋 Segment Details")
        for cluster_id, cluster_name in CLUSTER_LABELS.items():
            if cluster_id in df["CustomerCluster"].unique():
                count = (df["CustomerCluster"] == cluster_id).sum()
                percentage = (count / len(df)) * 100
                with st.expander(f"{cluster_name} ({count:,})"):
                    st.metric("Customers", f"{count:,}", f"{percentage:.1f}%")
                    st.caption(f"Avg Probability: {df[df['CustomerCluster'] == cluster_id]['purchase_probability'].mean():.3f}")
    
    # Profil moyen par segment - Tableau professionnel
    st.markdown("### 📊 Segment Profile Comparison")
    
    cluster_summary = (
        df.groupby("ClusterName")
        .agg({
            "Age": "mean",
            "AnnualIncome": "mean",
            "CustomerSatisfaction": "mean",
            "NumberOfPurchases": "mean",
            "purchase_probability": "mean"
        })
        .round(2)
    )
    
    cluster_summary.columns = ["Avg Age", "Avg Income", "Avg Satisfaction", "Avg Purchases", "Avg Purchase Prob"]
    
    # Afficher avec style
    st.dataframe(
        cluster_summary.style
        .format({
            "Avg Age": "{:.1f}",
            "Avg Income": "${:,.0f}",
            "Avg Satisfaction": "{:.2f}",
            "Avg Purchases": "{:.1f}",
            "Avg Purchase Prob": "{:.3f}"
        }),
        use_container_width=True
    )
    
    # Radar chart ou mini-graphiques
    st.markdown("### 📈 Segment Performance Metrics")
    
    metrics_to_compare = ["Age", "AnnualIncome", "CustomerSatisfaction", "NumberOfPurchases"]
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.flatten()
    
    for idx, metric in enumerate(metrics_to_compare):
        ax = axes[idx]
        data = df.groupby("ClusterName")[metric].mean().sort_values(ascending=True)
        
        # Récupérer les indices numériques pour les couleurs
        cluster_indices = [df[df['ClusterName'] == name]['CustomerCluster'].iloc[0] for name in data.index]
        colors = [CLUSTER_COLORS.get(idx, '#999999') for idx in cluster_indices]
        
        bars = ax.barh(data.index, data.values, color=colors, edgecolor='white', linewidth=0.5)
        
        # Ajouter les valeurs
        for bar in bars:
            width = bar.get_width()
            ax.text(width + (max(data.values) * 0.01), 
                   bar.get_y() + bar.get_height()/2,
                   f'{width:.1f}', 
                   va='center', ha='left', fontsize=9)
        
        ax.set_title(metric.replace("AnnualIncome", "Income").replace("NumberOfPurchases", "Purchases"), 
                    fontsize=11, fontweight='bold')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_visible(False)
        ax.grid(axis='x', alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    st.pyplot(fig)

# =============================
# TAB 3: BEHAVIOR - CORRIGÉ
# =============================
with tab3:
    st.markdown('<div class="section-header">Customer Behavior Analysis</div>', unsafe_allow_html=True)
    
    # Créer une copie avec les labels
    df_plot = df.copy()
    df_plot['PurchaseStatus_Label'] = df_plot['PurchaseStatus'].map({0: 'No Purchase', 1: 'Purchase'})
    
    # Créer deux colonnes avec plus d'espace
    col1, spacer, col2 = st.columns([1.8, 0.2, 1.8])
    
    with col1:
        st.markdown("#### 🛒 Purchase Behavior")
        fig, ax = plt.subplots(figsize=(9, 5))
        
        # Bar plot avec erreurs standards - plus lisible
        purchase_stats = df_plot.groupby("PurchaseStatus_Label")["NumberOfPurchases"].agg(['mean', 'std', 'count'])
        
        x_pos = np.arange(len(purchase_stats))
        bars = ax.bar(x_pos, purchase_stats['mean'], 
                     color=['#FF6B6B', '#4ECDC4'], 
                     edgecolor='white', linewidth=1.5, 
                     width=0.8, alpha=0.8)
        
        
        
        # Ajouter les valeurs sur les barres
        for i, (bar, mean_val, count_val) in enumerate(zip(bars, purchase_stats['mean'], purchase_stats['count'])):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, height + (max(purchase_stats['mean']) * 0.02),
                   f'{mean_val:.1f}\n(n={count_val:,})', 
                   ha='center', va='bottom', fontsize=10, fontweight='bold')
        
        # Configuration des axes
        ax.set_xticks(x_pos)
        ax.set_xticklabels(purchase_stats.index, fontsize=12, fontweight='medium')
        ax.set_ylabel("Average Number of Purchases", fontsize=12, fontweight='medium')
        ax.set_title("Average Purchases by Customer Status", fontsize=14, fontweight='bold', pad=15)
        
        # Style amélioré
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        
        # Ajuster les limites de l'axe Y
        ax.set_ylim(0, max(purchase_stats['mean']) * 1.25)
        
        # Ajouter une légende d'information
        total_difference = purchase_stats['mean']['Purchase'] - purchase_stats['mean']['No Purchase']
        ax.text(0.02, 0.98, f"Difference: +{total_difference:.1f} purchases", 
               transform=ax.transAxes, fontsize=10,
               verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        plt.tight_layout()
        st.pyplot(fig)
    
    with col2:
        st.markdown("#### ⏱️ Engagement Time")
        fig, ax = plt.subplots(figsize=(9, 5))
        
        # Bar plot pour le temps d'engagement
        engagement_stats = df_plot.groupby("PurchaseStatus_Label")["TimeSpentOnWebsite"].agg(['mean', 'std', 'count'])
        
        x_pos = np.arange(len(engagement_stats))
        bars = ax.bar(x_pos, engagement_stats['mean'], 
                     color=['#FF6B6B', '#4ECDC4'], 
                     edgecolor='white', linewidth=1.5, 
                     width=0.8, alpha=0.8)
        
        
        
        # Ajouter les valeurs sur les barres
        for i, (bar, mean_val, count_val) in enumerate(zip(bars, engagement_stats['mean'], engagement_stats['count'])):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, height + (max(engagement_stats['mean']) * 0.02),
                   f'{mean_val:.1f} min\n(n={count_val:,})', 
                   ha='center', va='bottom', fontsize=10, fontweight='bold')
        
        # Configuration des axes
        ax.set_xticks(x_pos)
        ax.set_xticklabels(engagement_stats.index, fontsize=12, fontweight='medium')
        ax.set_ylabel("Average Time Spent (minutes)", fontsize=12, fontweight='medium')
        ax.set_title("Average Engagement Time by Customer Status", fontsize=14, fontweight='bold', pad=15)
        
        # Style amélioré
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        
        # Ajuster les limites de l'axe Y
        ax.set_ylim(0, max(engagement_stats['mean']) * 1.25)
        
        # Ajouter une légende d'information
        time_difference = engagement_stats['mean']['Purchase'] - engagement_stats['mean']['No Purchase']
        ax.text(0.02, 0.98, f"Difference: +{time_difference:.1f} minutes", 
               transform=ax.transAxes, fontsize=10,
               verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        plt.tight_layout()
        st.pyplot(fig)
    
    # Graphique d'inactivité amélioré
    st.markdown("### 📅 Customer Inactivity Analysis")
    col1, col2 = st.columns([2, 1])
    
    with col1:
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Scatter plot avec régression polynomiale (meilleur ajustement)
        x = df["LastPurchaseDaysAgo"]
        y = df["purchase_probability"]
        
        # Nuage de points avec transparence
        scatter = ax.scatter(x, y, c=y, cmap='RdYlGn', 
                           alpha=0.6, s=40, edgecolors='white', linewidth=0.5)
        
       
        
        
        
        ax.set_xlabel("Days Since Last Purchase", fontsize=12, fontweight='medium')
        ax.set_ylabel("Purchase Probability", fontsize=12, fontweight='medium')
        ax.set_title("Inactivity Impact on Purchase Probability", fontsize=14, fontweight='bold')
        
        # Légende
        ax.legend(loc='upper right', frameon=True, fancybox=True)
        
        # Grille stylisée
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        # Ajouter une statistique de corrélation
        if len(x) > 1:
            correlation = np.corrcoef(x, y)[0, 1]
            ax.text(0.02, 0.98, f"Correlation: {correlation:.3f}", 
                   transform=ax.transAxes, fontsize=10,
                   verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        plt.tight_layout()
        st.pyplot(fig)
    
    with col2:
        st.markdown("### 📊 Inactivity Statistics")
        
        # Créer un conteneur avec marges pour éviter le chevauchement
        container = st.container()
        
        with container:
            # Section 1: Statistiques générales dans une card
            st.markdown("""
            <div style='background: white; padding: 1rem; border-radius: 10px; box-shadow: 0 2px 4px rgba(0,0,0,0.08); margin-bottom: 1.5rem;'>
                <h4 style='color: #1a1a2e; margin-bottom: 1rem; text-align: center;'>📈 General Statistics</h4>
            """, unsafe_allow_html=True)
            
            # Statistiques en grille 2x2
            col_stat1, col_stat2 = st.columns(2)
            
            with col_stat1:
                st.markdown(f"""
                <div style='text-align: center; padding: 0.8rem; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); border-radius: 8px; color: white; margin-bottom: 0.8rem;'>
                    <div style='font-size: 0.85rem; opacity: 0.9;'>Avg Inactivity</div>
                    <div style='font-size: 1.5rem; font-weight: bold;'>{df['LastPurchaseDaysAgo'].mean():.1f} days</div>
                </div>
                """, unsafe_allow_html=True)
                
                st.markdown(f"""
                <div style='text-align: center; padding: 0.8rem; background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%); border-radius: 8px; color: white; margin-bottom: 0.8rem;'>
                    <div style='font-size: 0.85rem; opacity: 0.9;'>Std Deviation</div>
                    <div style='font-size: 1.5rem; font-weight: bold;'>{df['LastPurchaseDaysAgo'].std():.1f}</div>
                </div>
                """, unsafe_allow_html=True)
            
            with col_stat2:
                st.markdown(f"""
                <div style='text-align: center; padding: 0.8rem; background: linear-gradient(135deg, #4ECDC4 0%, #44A08D 100%); border-radius: 8px; color: white; margin-bottom: 0.8rem;'>
                    <div style='font-size: 0.85rem; opacity: 0.9;'>Median</div>
                    <div style='font-size: 1.5rem; font-weight: bold;'>{df['LastPurchaseDaysAgo'].median():.1f} days</div>
                </div>
                """, unsafe_allow_html=True)
                
                # Pourcentage > 60 jours
                over_60 = (df['LastPurchaseDaysAgo'] > 60).mean() * 100
                st.markdown(f"""
                <div style='text-align: center; padding: 0.8rem; background: linear-gradient(135deg, #FFA726 0%, #F57C00 100%); border-radius: 8px; color: white; margin-bottom: 0.8rem;'>
                    <div style='font-size: 0.85rem; opacity: 0.9;'>Over 60 days</div>
                    <div style='font-size: 1.5rem; font-weight: bold;'>{over_60:.1f}%</div>
                </div>
                """, unsafe_allow_html=True)
            
            st.markdown("</div>", unsafe_allow_html=True)
            
            # Section 2: Comparaison acheteurs vs non-acheteurs
            st.markdown("""
            <div style='background: white; padding: 1rem; border-radius: 10px; box-shadow: 0 2px 4px rgba(0,0,0,0.08); margin-bottom: 1.5rem;'>
                <h4 style='color: #1a1a2e; margin-bottom: 1rem; text-align: center;'>🔄 Purchasers vs Non-Purchasers</h4>
            """, unsafe_allow_html=True)
            
            # Calculer les moyennes
            purchasers_avg = df[df['PurchaseStatus'] == 1]['LastPurchaseDaysAgo'].mean()
            non_purchasers_avg = df[df['PurchaseStatus'] == 0]['LastPurchaseDaysAgo'].mean()
            
            # Afficher les deux métriques côte à côte
            col_comp1, col_comp2 = st.columns(2)
            
            with col_comp1:
                st.markdown(f"""
                <div style='text-align: center; padding: 1rem; background: linear-gradient(135deg, #00b09b 0%, #96c93d 100%); border-radius: 8px; color: white;'>
                    <div style='font-size: 1.5rem; margin-bottom: 0.5rem;'>✅</div>
                    <div style='font-size: 0.9rem; opacity: 0.9;'>Purchasers</div>
                    <div style='font-size: 1.6rem; font-weight: bold; margin-top: 0.5rem;'>{purchasers_avg:.1f} days</div>
                    <div style='font-size: 0.75rem; opacity: 0.8; margin-top: 0.3rem;'>
                        {(df['PurchaseStatus'] == 1).sum():,} customers
                    </div>
                </div>
                """, unsafe_allow_html=True)
            
            with col_comp2:
                st.markdown(f"""
                <div style='text-align: center; padding: 1rem; background: linear-gradient(135deg, #ff416c 0%, #ff4b2b 100%); border-radius: 8px; color: white;'>
                    <div style='font-size: 1.5rem; margin-bottom: 0.5rem;'>❌</div>
                    <div style='font-size: 0.9rem; opacity: 0.9;'>Non-Purchasers</div>
                    <div style='font-size: 1.6rem; font-weight: bold; margin-top: 0.5rem;'>{non_purchasers_avg:.1f} days</div>
                    <div style='font-size: 0.75rem; opacity: 0.8; margin-top: 0.3rem;'>
                        {(df['PurchaseStatus'] == 0).sum():,} customers
                    </div>
                </div>
                """, unsafe_allow_html=True)
            
            st.markdown("</div>", unsafe_allow_html=True)

# =============================
# TAB 4: LOYALTY
# =============================
with tab4:
    st.markdown('<div class="section-header">Loyalty & Satisfaction Analysis</div>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 😊 Customer Satisfaction Impact")
        fig, ax = plt.subplots(figsize=(8, 5))
        
        # Bar plot avec erreurs
        satisfaction_means = df.groupby("CustomerSatisfaction")["purchase_probability"].mean()
        satisfaction_counts = df.groupby("CustomerSatisfaction").size()
        
        bars = ax.bar(satisfaction_means.index.astype(str), satisfaction_means.values,
                     color='#4ECDC4', edgecolor='white', linewidth=1, alpha=0.8)
        
        # Ajouter les valeurs
        for i, (bar, count) in enumerate(zip(bars, satisfaction_counts)):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, height + 0.01,
                   f'{height:.3f}\n({count:,})', 
                   ha='center', va='bottom', fontsize=9)
        
        ax.set_xlabel("Satisfaction Level", fontsize=12, fontweight='medium')
        ax.set_ylabel("Average Purchase Probability", fontsize=12, fontweight='medium')
        ax.set_title("Satisfaction vs Purchase Probability", fontsize=14, fontweight='bold')
        
        ax.set_ylim(0, max(satisfaction_means.values) * 1.2)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        plt.tight_layout()
        st.pyplot(fig)
    
    with col2:
        st.markdown("### 👑 Loyalty Program Impact")
        fig, ax = plt.subplots(figsize=(8, 5))
        
        loyalty_data = df.groupby("LoyaltyProgram").agg({
            "purchase_probability": "mean",
            "PurchaseStatus": "mean"
        })
        
        x = np.arange(len(loyalty_data))
        width = 0.35
        
        bars1 = ax.bar(x - width/2, loyalty_data["purchase_probability"], width,
                      label='Avg Probability', color='#0074D9', alpha=0.8)
        bars2 = ax.bar(x + width/2, loyalty_data["PurchaseStatus"], width,
                      label='Conversion Rate', color='#FF6B6B', alpha=0.8)
        
        ax.set_xlabel("Loyalty Program", fontsize=12, fontweight='medium')
        ax.set_ylabel("Value", fontsize=12, fontweight='medium')
        ax.set_title("Loyalty Program Performance", fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(loyalty_data.index.astype(str))
        ax.legend()
        
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        plt.tight_layout()
        st.pyplot(fig)
    
                # Matrice de corrélation - VERSION OPTIMISÉE
    st.markdown("### 🔗 Correlation Analysis")
    
    corr_features = [
        "purchase_probability",
        "CustomerSatisfaction",
        "LoyaltyProgram",
        "NumberOfPurchases",
        "TimeSpentOnWebsite",
        "CustomerTenureYears"
    ]
    
    # Créer une figure plus compacte et mieux proportionnée
    fig, ax = plt.subplots(figsize=(4.5, 4))
    
    corr_matrix = df[corr_features].corr()
    
    # Afficher uniquement la moitié inférieure (sans la diagonale)
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
    
    # Créer une heatmap très compacte
    heatmap = sns.heatmap(corr_matrix, mask=mask, annot=True, cmap='RdBu_r',
                         center=0, square=False, linewidths=0.3,
                         cbar_kws={"shrink": 0.4, "pad": 0.03, "aspect": 15},
                         ax=ax, fmt='.2f', annot_kws={"size": 7},
                         cbar=False)  # Supprimer la colorbar pour plus de compacité
    
    # Optimiser les labels
    labels = [label.replace('purchase_probability', 'Purchase Prob')
             .replace('CustomerSatisfaction', 'Satisfaction')
             .replace('LoyaltyProgram', 'Loyalty')
             .replace('NumberOfPurchases', 'Purchases')
             .replace('TimeSpentOnWebsite', 'Time Spent')
             .replace('CustomerTenureYears', 'Tenure') for label in corr_features]
    
    ax.set_xticklabels(labels, fontsize=7, rotation=45, ha='right')
    ax.set_yticklabels(labels, fontsize=7, rotation=0)
    
    ax.set_title("Feature Correlations", fontsize=9, fontweight='bold', pad=10)
    
    # Ajuster les marges pour plus de compacité
    plt.tight_layout(rect=[0.02, 0.02, 0.98, 0.98])
    
    # Ajouter une note explicative
    st.caption("Values show Pearson correlation coefficients (-1 to 1)")
    
    st.pyplot(fig)

# =============================
# SIDEBAR - EXPORT
# =============================
st.sidebar.markdown("---")
st.sidebar.markdown("### 📤 Export Results")

if st.sidebar.button("📊 Download Complete Analysis Report", use_container_width=True):
    csv = df[[
        "id", "PurchaseStatus", "purchase_probability",
        "CustomerCluster", "ClusterName", "CustomerSatisfaction",
        "LoyaltyProgram", "AnnualIncome", "Age"
    ]].to_csv(index=False)
    
    st.sidebar.download_button(
        label="⬇️ Download CSV Report",
        data=csv,
        file_name="customer_behavior_analysis_report.csv",
        mime="text/csv",
        use_container_width=True
    )

# =============================
# PIED DE PAGE
# =============================
st.sidebar.markdown("---")
st.sidebar.markdown("""
<div style='font-size: 0.8rem; color: #666; text-align: center;'>
    <strong>Dashboard v2.0</strong><br>
    Analytics Engine • Machine Learning<br>
    Last updated: Today<br>
    © 2024 Customer Analytics
</div>
""", unsafe_allow_html=True)

# =============================
# TOAST DE CONFIRMATION
# =============================
if uploaded_file is not None:
    st.toast("✅ Analysis complete! Explore insights in the tabs above.", icon="📊")