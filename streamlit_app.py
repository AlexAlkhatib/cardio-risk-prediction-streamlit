import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

warnings.filterwarnings("ignore")


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Cardiovascular Risk Prediction",
    page_icon="❤️",
    layout="wide"
)

st.title("❤️ Cardiovascular Risk Prediction")

st.markdown("""
Application d'exploration des données et de prédiction
du risque de maladie cardiovasculaire à partir d'un modèle
de Machine Learning.
""")

st.warning(
    "Cette application est un projet d'analyse et de démonstration. "
    "Une prédiction ne constitue pas un diagnostic médical et ne "
    "remplace pas l'avis d'un professionnel de santé."
)


# --------------------------------------------------
# 2. CHARGEMENT AUTOMATIQUE DES DONNÉES DEPUIS GITHUB
# --------------------------------------------------

DATA_URL = (
    "https://raw.githubusercontent.com/"
    "AlexAlkhatib/cardio-risk-prediction/"
    "main/data/dataset.csv"
)

st.sidebar.header("📂 Données")


@st.cache_data
def load_dataset(url):
    return pd.read_csv(url, low_memory=False)


try:
    dataset = load_dataset(DATA_URL)

except Exception as error:
    st.error(
        "Impossible de charger le dataset depuis GitHub. "
        "Vérifie que le dépôt est public et que le fichier "
        "data/dataset.csv existe bien sur la branche main."
    )
    st.exception(error)
    st.stop()


if dataset.empty:
    st.error("Le dataset téléchargé est vide.")
    st.stop()

st.sidebar.success("Dataset GitHub chargé avec succès !")


# --------------------------------------------------
# 3. NETTOYAGE DES DONNÉES
# --------------------------------------------------

dataset = dataset.copy()

dataset.drop(
    columns=["Unnamed: 0"],
    errors="ignore",
    inplace=True
)

if "num" not in dataset.columns:
    st.error(
        "La colonne 'num' est absente du dataset. "
        "Elle est nécessaire pour créer la variable cible."
    )
    st.stop()

dataset["num"] = pd.to_numeric(
    dataset["num"],
    errors="coerce"
)

dataset = dataset.dropna().copy()

if dataset.empty:
    st.error("Le dataset ne contient aucune ligne exploitable.")
    st.stop()

# Cible binaire :
# 0 = absence de maladie
# 1 = présence de maladie
dataset["target"] = np.where(dataset["num"] == 0, 0, 1)

# Variables explicatives
X = dataset.drop(columns=["target", "num"])
y = dataset["target"]

# Conversion des variables explicatives en valeurs numériques
X = X.apply(pd.to_numeric, errors="coerce")

# Suppression des lignes contenant des valeurs non numériques
valid_rows = X.notna().all(axis=1)

X = X.loc[valid_rows].copy()
y = y.loc[valid_rows].copy()
dataset = dataset.loc[valid_rows].copy()

if X.empty or X.shape[1] == 0 or y.nunique() < 2:
    st.error(
        "Les données ne permettent pas d'entraîner un modèle. "
        "Vérifie la colonne num et les variables explicatives."
    )
    st.stop()

if y.value_counts().min() < 2:
    st.error(
        "Il faut au moins deux observations dans chaque classe "
        "pour effectuer la séparation entraînement/test."
    )
    st.stop()

st.sidebar.success("Nettoyage des données terminé !")


# --------------------------------------------------
# 4. ENTRAÎNEMENT DES MODÈLES
# --------------------------------------------------

@st.cache_resource
def train_models(X, y):

    # Séparation entraînement/test
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Modèles
    models = {
        "KNN": Pipeline([
            ("scaler", StandardScaler()),
            ("model", KNeighborsClassifier())
        ]),

        "Gaussian Naive Bayes": Pipeline([
            ("scaler", StandardScaler()),
            ("model", GaussianNB())
        ]),

        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000))
        ])
    }

    results = []

    # Entraînement et évaluation des trois modèles
    for name, model in models.items():

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        results.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, predictions),
            "F1-Score": f1_score(
                y_test, predictions, zero_division=0
            ),
            "Precision": precision_score(
                y_test, predictions, zero_division=0
            ),
            "Recall": recall_score(
                y_test, predictions, zero_division=0
            )
        })

    # Pipeline Gaussian Naive Bayes
    final_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", GaussianNB())
    ])

    # Optimisation des hyperparamètres
    parameters = {
        "model__var_smoothing": np.logspace(-12, -6, 100)
    }

    # Adapter le nombre de folds aux observations disponibles
    min_class_count = int(y_train.value_counts().min())
    cv_folds = min(5, min_class_count)

    if cv_folds < 2:
        raise ValueError(
            "Pas assez d'observations dans chaque classe "
            "pour effectuer la validation croisée."
        )

    grid_search = GridSearchCV(
        estimator=final_pipeline,
        param_grid=parameters,
        cv=cv_folds,
        scoring="f1",
        n_jobs=-1
    )

    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_

    # Évaluation du modèle optimisé
    final_predictions = best_model.predict(X_test)

    final_results = {
        "Model": "Final Gaussian NB",
        "Accuracy": accuracy_score(y_test, final_predictions),
        "F1-Score": f1_score(
            y_test, final_predictions, zero_division=0
        ),
        "Precision": precision_score(
            y_test, final_predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, final_predictions, zero_division=0
        )
    }

    results.append(final_results)

    # Matrice de confusion
    cm = confusion_matrix(
        y_test,
        final_predictions,
        labels=[0, 1]
    )

    return (
        pd.DataFrame(results),
        best_model,
        cm,
        grid_search.best_params_,
        grid_search.best_score_,
        X.columns.tolist()
    )


# Entraîner les modèles
with st.spinner("Entraînement et optimisation des modèles..."):

    try:
        (
            results,
            best_model,
            cm,
            best_params,
            best_cv_score,
            feature_names
        ) = train_models(X, y)

    except Exception as error:
        st.error(f"Erreur pendant l'entraînement : {error}")
        st.stop()

st.sidebar.success("Modèles entraînés avec succès !")


# --------------------------------------------------
# 5. TABLEAU DE BORD
# --------------------------------------------------

st.header("📊 Tableau de bord")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Nombre de personnes", f"{len(dataset):,}")
col2.metric("Variables explicatives", len(X.columns))
col3.metric("Sans maladie", int((y == 0).sum()))
col4.metric("Avec maladie", int((y == 1).sum()))


# --------------------------------------------------
# 6. ONGLETS
# --------------------------------------------------

tab1, tab2, tab3, tab4 = st.tabs([
    "🔎 Exploration",
    "📈 Visualisations",
    "🤖 Performance des modèles",
    "❤️ Prédiction"
])


# --------------------------------------------------
# ONGLET 1 : EXPLORATION
# --------------------------------------------------

with tab1:

    st.subheader("Aperçu du dataset")

    st.dataframe(
        dataset.head(10),
        use_container_width=True
    )

    col1, col2 = st.columns(2)

    with col1:
        st.write("### Dimensions")
        st.write(f"Lignes : {dataset.shape[0]}")
        st.write(f"Colonnes : {dataset.shape[1]}")

    with col2:
        st.write("### Types de variables")
        st.dataframe(
            dataset.dtypes.astype(str).rename("Type"),
            use_container_width=True
        )

    st.write("### Valeurs manquantes")

    missing_values = dataset.isna().sum()
    missing_values = missing_values[missing_values > 0]

    if missing_values.empty:
        st.success(
            "Aucune valeur manquante après le nettoyage."
        )
    else:
        st.dataframe(missing_values)

    st.write("### Statistiques descriptives")

    st.dataframe(
        dataset.describe(include="all").T,
        use_container_width=True
    )

    st.write("### Variables catégorielles")

    categorical_columns = dataset.select_dtypes(
        include="object"
    ).columns.tolist()

    st.write(categorical_columns)


# --------------------------------------------------
# ONGLET 2 : VISUALISATIONS
# --------------------------------------------------

with tab2:

    st.subheader("Analyse exploratoire des données")

    # Répartition de la variable cible
    st.write("### Répartition des maladies cardiaques")

    target_counts = y.value_counts().sort_index()

    target_counts.index = [
        "Sans maladie" if value == 0 else "Avec maladie"
        for value in target_counts.index
    ]

    st.bar_chart(target_counts)

    # Distribution des âges
    if "age" in dataset.columns:

        st.write("### Distribution des âges")

        fig, ax = plt.subplots(figsize=(9, 4))

        sns.histplot(
            dataset["age"],
            bins=20,
            kde=True,
            ax=ax
        )

        ax.set_xlabel("Âge")
        ax.set_ylabel("Nombre de personnes")
        ax.set_title("Distribution des âges")

        st.pyplot(fig)
        plt.close(fig)

        st.write(
            f"Âge le plus fréquent : "
            f"{dataset['age'].mode().iloc[0]}"
        )

    # Répartition par sexe parmi les personnes avec maladie
    if "sex" in dataset.columns:

        st.write(
            "### Répartition par sexe des personnes avec maladie"
        )

        cardiac_data = dataset[dataset["target"] == 1]

        sex_counts = cardiac_data["sex"].value_counts().sort_index()

        sex_counts.index = [
            "Femmes (0)" if value == 0 else "Hommes (1)"
            for value in sex_counts.index
        ]

        st.bar_chart(sex_counts)

    # Corrélation des variables avec la cible
    st.write("### Corrélation avec la maladie cardiaque")

    correlations = (
        X.corrwith(y)
        .sort_values()
    )

    fig, ax = plt.subplots(figsize=(10, 5))

    correlations.plot(
        kind="bar",
        ax=ax
    )

    ax.set_title("Corrélation des variables avec la cible")
    ax.set_ylabel("Corrélation")
    ax.set_xlabel("Variables")
    ax.tick_params(axis="x", rotation=45)

    st.pyplot(fig)
    plt.close(fig)

    # Matrice de corrélation
    st.write("### Matrice de corrélation")

    fig, ax = plt.subplots(figsize=(11, 7))

    sns.heatmap(
        X.corr(),
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        ax=ax
    )

    st.pyplot(fig)
    plt.close(fig)

    # Relation entre âge et pression artérielle
    if "age" in dataset.columns and "trestbps" in dataset.columns:

        st.write("### Âge et pression artérielle au repos")

        fig, ax = plt.subplots(figsize=(9, 5))

        sns.scatterplot(
            data=dataset,
            x="age",
            y="trestbps",
            hue="sex" if "sex" in dataset.columns else None,
            ax=ax
        )

        ax.set_title("Âge et pression artérielle")

        st.pyplot(fig)
        plt.close(fig)


# --------------------------------------------------
# ONGLET 3 : PERFORMANCE DES MODÈLES
# --------------------------------------------------

with tab3:

    st.subheader("Comparaison des modèles")

    # Tableau des résultats
    st.dataframe(
        results.style.format({
            "Accuracy": "{:.2%}",
            "F1-Score": "{:.2%}",
            "Precision": "{:.2%}",
            "Recall": "{:.2%}"
        }),
        use_container_width=True
    )

    # Comparaison graphique
    st.write("### Comparaison des performances")

    chart_data = results.set_index("Model")[
        ["Accuracy", "F1-Score", "Precision", "Recall"]
    ]

    st.bar_chart(chart_data)

    # Meilleur modèle
    st.write("### Modèle optimisé")

    st.success(
        "Gaussian Naive Bayes optimisé avec GridSearchCV"
    )

    st.write(
        f"Meilleur score F1 en validation croisée : "
        f"{best_cv_score:.2%}"
    )

    st.write("Meilleurs hyperparamètres :")
    st.json(best_params)

    # Matrice de confusion
    st.write("### Matrice de confusion")

    fig, ax = plt.subplots(figsize=(6, 4))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Sans maladie", "Avec maladie"],
        yticklabels=["Sans maladie", "Avec maladie"],
        ax=ax
    )

    ax.set_xlabel("Prédiction")
    ax.set_ylabel("Valeur réelle")

    st.pyplot(fig)
    plt.close(fig)

    st.caption(
        "La matrice de confusion présente les résultats du modèle "
        "optimisé sur le jeu de test."
    )

    # Télécharger les résultats
    csv_results = results.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="📥 Télécharger les résultats CSV",
        data=csv_results,
        file_name="model_results.csv",
        mime="text/csv"
    )


# --------------------------------------------------
# ONGLET 4 : PRÉDICTION
# --------------------------------------------------

with tab4:

    st.subheader("Prédiction sur une nouvelle observation")

    st.markdown("""
    Renseigne les caractéristiques ci-dessous pour obtenir
    une prédiction du modèle.
    """)

    # Formulaire de saisie
    with st.form("prediction_form"):

        user_values = {}

        columns = st.columns(2)

        for index, feature in enumerate(feature_names):

            with columns[index % 2]:

                values = pd.to_numeric(
                    X[feature],
                    errors="coerce"
                ).dropna()

                minimum = float(values.min())
                maximum = float(values.max())
                median = float(values.median())

                unique_values = sorted(values.unique())

                is_integer = np.all(
                    np.isclose(
                        values.to_numpy(),
                        np.round(values.to_numpy())
                    )
                )

                # Variables entières avec peu de modalités
                if is_integer and len(unique_values) <= 15:

                    options = [
                        int(value) for value in unique_values
                    ]

                    default_index = min(
                        range(len(options)),
                        key=lambda i: abs(options[i] - median)
                    )

                    user_values[feature] = st.selectbox(
                        feature,
                        options=options,
                        index=default_index
                    )

                else:

                    # Variables continues
                    user_values[feature] = st.number_input(
                        feature,
                        min_value=minimum,
                        max_value=maximum,
                        value=median,
                        step=0.1
                    )

        submitted = st.form_submit_button(
            "❤️ Lancer la prédiction",
            use_container_width=True
        )

    if submitted:

        new_data = pd.DataFrame(
            [user_values],
            columns=feature_names
        )

        # Prédiction avec le pipeline complet
        prediction = best_model.predict(new_data)[0]

        probabilities = best_model.predict_proba(new_data)[0]

        probability = probabilities[
            list(best_model.classes_).index(1)
        ]

        st.markdown("---")
        st.subheader("Résultat de la prédiction")

        col1, col2 = st.columns(2)

        with col1:
            if prediction == 1:
                st.error(
                    "Le modèle prédit la présence d'une maladie cardiaque."
                )
            else:
                st.success(
                    "Le modèle prédit l'absence de maladie cardiaque."
                )

        with col2:
            st.metric(
                "Probabilité estimée de la classe 1",
                f"{probability:.2%}"
            )

        st.caption(
            "Cette probabilité est une estimation produite par le modèle. "
            "Elle ne représente pas nécessairement un risque médical "
            "individuel calibré."
        )

        st.write("### Données saisies")

        st.dataframe(
            new_data,
            use_container_width=True
        )


# --------------------------------------------------
# 7. PIED DE PAGE
# --------------------------------------------------

st.sidebar.markdown("---")
st.sidebar.caption("❤️ Cardiovascular Risk Prediction")
st.sidebar.caption("Projet de Machine Learning avec Streamlit")