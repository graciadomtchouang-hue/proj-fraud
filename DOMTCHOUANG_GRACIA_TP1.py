import pandas as pd

df = pd.read_csv('creditcard.csv')

print(df.shape)
print(df.head())
print(df['Class'].value_counts())

#exploration des donnees
print(df.info())
print(df.describe())
print(df.isnull().sum())

#visualisation
import matplotlib.pyplot as plt
import seaborn as sns

# Graphique 1 : Distribution des classes
plt.figure(figsize=(6,4))
df['Class'].value_counts().plot(kind='bar', color=['steelblue','tomato'], edgecolor='black')
plt.title('Distribution des classes (0=Légitime, 1=Fraude)')
plt.xlabel('Classe')
plt.ylabel('Nombre de transactions')
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig('fig1_classes.png', dpi=100)
plt.show()

# Graphique 2 : Distribution du montant par classe
plt.figure(figsize=(8,4))
df[df['Class']==0]['Amount'].hist(bins=50, alpha=0.6, color='steelblue', label='Légitime')
df[df['Class']==1]['Amount'].hist(bins=50, alpha=0.6, color='tomato', label='Fraude')
plt.title('Distribution du montant des transactions')
plt.xlabel('Montant (€)')
plt.ylabel('Fréquence')
plt.xlim(0, 2500)
plt.legend()
plt.tight_layout()
plt.savefig('fig2_montant.png', dpi=100)
plt.show()

# Graphique 3 : Corrélations avec la cible
plt.figure(figsize=(12,4))
corr = df.corr()['Class'].drop('Class').sort_values()
corr.plot(kind='bar', color=['tomato' if c < 0 else 'steelblue' for c in corr], edgecolor='black')
plt.title('Corrélation des variables avec la classe cible')
plt.tight_layout()
plt.savefig('fig3_correlations.png', dpi=100)
plt.show()

#pre-traitement
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# Séparation features / cible
X = df.drop('Class', axis=1)
y = df['Class']

# Normalisation de Time et Amount
scaler = StandardScaler()
X['Amount'] = scaler.fit_transform(X[['Amount']])
X['Time'] = scaler.fit_transform(X[['Time']])

# Split stratifié 80/20
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Taille train : {X_train.shape[0]}")
print(f"Taille test  : {X_test.shape[0]}")
print(f"% fraudes train : {y_train.mean()*100:.3f}%")
print(f"% fraudes test  : {y_test.mean()*100:.3f}%")

#requilibrage des classes
import numpy as np

# Sur-échantillonnage de la classe minoritaire (fraudes)
fraud_idx = np.where(y_train == 1)[0]
legit_idx = np.where(y_train == 0)[0]

np.random.seed(42)
oversampled_fraud_idx = np.random.choice(fraud_idx, size=len(legit_idx), replace=True)
balanced_idx = np.concatenate([legit_idx, oversampled_fraud_idx])
np.random.shuffle(balanced_idx)

X_train_bal = X_train.iloc[balanced_idx]
y_train_bal = y_train.iloc[balanced_idx]

print(f"Taille après rééquilibrage : {X_train_bal.shape[0]}")
print(f"Distribution :\n{y_train_bal.value_counts()}")

#entrainement des donnees
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import classification_report, f1_score

# --- Modèle 1 : Arbre de Décision ---
dt = DecisionTreeClassifier(max_depth=5, random_state=42, class_weight='balanced')
dt.fit(X_train_bal, y_train_bal)
y_pred_dt = dt.predict(X_test)
print("=== Arbre de Décision ===")
print(classification_report(y_test, y_pred_dt, target_names=['Légitime','Fraude']))

# --- Modèle 2 : Random Forest ---
rf = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced', n_jobs=-1)
rf.fit(X_train_bal, y_train_bal)
y_pred_rf = rf.predict(X_test)
print("=== Random Forest ===")
print(classification_report(y_test, y_pred_rf, target_names=['Légitime','Fraude']))

# --- Modèle 3 : Gradient Boosting ---
gb = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3,
                                 random_state=42, validation_fraction=0.1,
                                 n_iter_no_change=10)
gb.fit(X_train_bal, y_train_bal)
y_pred_gb = gb.predict(X_test)
print("=== Gradient Boosting ===")
print(classification_report(y_test, y_pred_gb, target_names=['Légitime','Fraude']))

#matrice de confusion et courbes
from sklearn.metrics import confusion_matrix, roc_curve, auc

# --- Matrices de confusion ---
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
fig.suptitle('Matrices de Confusion', fontsize=14, fontweight='bold')

for ax, model_name, y_pred in zip(axes,
    ['Arbre de Décision', 'Random Forest', 'Gradient Boosting'],
    [y_pred_dt, y_pred_rf, y_pred_gb]):
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', ax=ax, cmap='Blues',
                xticklabels=['Légitime','Fraude'],
                yticklabels=['Légitime','Fraude'])
    ax.set_title(model_name)
    ax.set_ylabel('Réel')
    ax.set_xlabel('Prédit')

plt.tight_layout()
plt.savefig('fig4_confusion.png', dpi=100)
plt.show()

# --- Courbes ROC ---
plt.figure(figsize=(8, 6))

for model, name, color in zip(
    [dt, rf, gb],
    ['Arbre de Décision', 'Random Forest', 'Gradient Boosting'],
    ['darkorange', 'steelblue', 'green']):
    proba = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, proba)
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, color=color, linewidth=2,
             label=f'{name} (AUC = {roc_auc:.4f})')

plt.plot([0,1], [0,1], 'k--', linewidth=1, label='Aléatoire (AUC = 0.5)')
plt.xlabel('Taux de Faux Positifs (FPR)')
plt.ylabel('Taux de Vrais Positifs (TPR)')
plt.title('Courbes ROC - Comparaison des modèles')
plt.legend(loc='lower right')
plt.tight_layout()
plt.savefig('fig5_roc.png', dpi=100)
plt.show()

#importance des variables

# Importance des variables - Random Forest
plt.figure(figsize=(12, 5))
feat_imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
feat_imp[:15].plot(kind='bar', color='steelblue', edgecolor='black')
plt.title('Top 15 variables les plus importantes (Random Forest)')
plt.xlabel('Variables')
plt.ylabel('Importance')
plt.tight_layout()
plt.savefig('fig6_importance.png', dpi=100)
plt.show()

print("Top 5 variables :")
print(feat_imp[:5])

#sauvegarde du meilleur modele
import pickle

# Comparaison finale
print("=== COMPARAISON FINALE ===")
for name, y_pred in zip(
    ['Arbre de Décision', 'Random Forest', 'Gradient Boosting'],
    [y_pred_dt, y_pred_rf, y_pred_gb]):
    f1 = f1_score(y_test, y_pred)
    print(f"{name} → F1 fraude : {f1:.4f}")

# Sauvegarde du meilleur modèle (Random Forest)
with open('creditcard_fraud.pkl', 'wb') as f:
    pickle.dump(rf, f)

print("\nModèle sauvegardé : creditcard_fraud.pkl")

# Vérification : rechargement et test
with open('creditcard_fraud.pkl', 'rb') as f:
    model_charge = pickle.load(f)

test_pred = model_charge.predict(X_test[:5])
print(f"Test chargement OK → prédictions : {test_pred}")

