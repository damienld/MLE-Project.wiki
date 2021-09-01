# Sommaire

[I.Introduction 3](#_Toc79094868)

[1)Problématique 3](#_Toc79094869)

[2)Présentation du jeu de données 3](#_Toc79094870)

[3)Environnement de développement 3](#_Toc79094871)

[II.Modélisation/Notebook 4](#_Toc79094872)

[1)Notebook fourni 4](#_Toc79094873)

[2)Adaptation du notebook à la problématique 4](#_Toc79094874)

[III.API 5](#_Toc79094875)

[1)Choix de FastAPI 5](#_Toc79094876)

[2)Description de l&#39;API 5](#_Toc79094877)

[3)Description de la classe ModelFromFiles 5](#_Toc79094878)

[4)Utilisation d&#39;un type Enum 6](#_Toc79094879)

[IV.Test de l API 6](#_Toc79094880)

[1)Description 6](#_Toc79094881)

[2)Tests effectués 7](#_Toc79094882)

[3)Résultats du test 8](#_Toc79094883)

[V.Docker 8](#_Toc79094884)

[1)Docker de l&#39;API 8](#_Toc79094885)

[a.Source 8](#_Toc79094886)

[b.Commandes 9](#_Toc79094887)

[2)Docker du script de test 9](#_Toc79094888)

[a.Source 9](#_Toc79094889)

[b.Commandes 10](#_Toc79094890)

[3)Docker Compose 10](#_Toc79094891)

[VI.K8S 11](#_Toc79094892)

[1)Deployment 11](#_Toc79094893)

[c.Présentation 11](#_Toc79094894)

[d.Source 11](#_Toc79094895)

[e.Commandes 11](#_Toc79094896)

[2)Service 12](#_Toc79094897)

[a.Présentation 12](#_Toc79094898)

[b.Source 12](#_Toc79094899)

[c.Commandes 12](#_Toc79094900)

[3)Ingress 13](#_Toc79094901)

[a.Présentation 13](#_Toc79094902)

[b.Source 13](#_Toc79094903)

[c.Commandes 13](#_Toc79094904)

[4)Accès 13](#_Toc79094905)

[VII.Conclusion 13](#_Toc79094906)

1.
# Introduction

1.
## Problématique

Le but de ce projet est de **mettre en production un modèle d&#39;analyse de sentiment** construit sur le jeu de données de commentaires sur Disneyland. [https://www.kaggle.com/arushchillar/disneyland-reviews](https://www.kaggle.com/arushchillar/disneyland-reviews)

L&#39;objectif ici est de déployer des modèles déjà fournis. Attention, en production, les modèles ne devront pas être relancés.

Une API devra permettre **d&#39;interroger les différents modèles**. Les utilisateurs pourront aussi interroger l&#39;API pour **accéder aux performances de l&#39;algorithme** sur les jeux de tests. Enfin, il faut permettre aux utilisateurs **d&#39;utiliser une identification basique**. On pourra utiliser la liste d&#39;utilisateurs/mots de passe suivante :

_alice: wonderland_

_bob: builder_

_clementine: mandarine_

1.
## Présentation du jeu de données

Le jeu de données inclut 42,000 avis sur 3 parcs Disneyland - Paris, Californie et Hong Kong, postés par des visiteurs sur Trip Advisor.

**Colonnes** :

_Review\_ID: unique id given to each review_

_ **Rating** __: ranging from 1 (unsatisfied) to 5 (satisfied)_ _ **=\&gt; target** _

_Year\_Month: when the reviewer visited the theme park_

_Reviewer\_Location: country of origin of visitor_

_Review\_Text: comments made by visitor_ _ **=\&gt; feature** _

_Disneyland\_Branch: location of Disneyland Park_

1.
## Environnement de développement

La formation nous a permis d&#39;utiliser différents outils de MLE sous Linux.

Ayant utilisé cet environnement lors des projets de validation des différentes parties de la formation, j&#39;ai décidé de transposer ces principes sous un **environnement Windows**.

Pour cela, j&#39;ai utilisé Visual Studio Code.

Cet IDE offre des fonctionnalités intéressantes pour un tel projet

- intelliSense

- débogage (pas à pas, points d&#39;arrêt ...)

- intégration de Docker (avec Docker Desktop)

- déploiement facilité dans le Cloud Azure

- nombreuses extensions selon les besoins

1.
# Modélisation/Notebook

1.
## Notebook fourni

Le jeu de données est partitionné en jeu d&#39;entraînement et jeu de test.

On applique un **CountVectorizer** sur les features (i.e. la colonne &quot;Review\_Text&quot;).

Le notebook fourni contient **4 modèles** distincts :

- **Modèle 1** : LogisticRegression() appliquée sur l&#39;ensemble des données d&#39;entraînement.

- **Modèles 2/3/4** : RandomForestClassifier(n\_estimators=20, max\_depth=5) appliqué uniquement sur les parcs HK/Californie/Paris

1.
## Adaptation du notebook à la problématique

2 objets sont nécessaires pour appliquer les modèles au sein de l&#39;API sans devoir les entraîner à chaque fois :

- le **CountVectorizer**

et

- le **Modèle**

qui auront été tous les deux générés à partir des données d&#39;entraînement.

On sauvegarde donc ces 2 objets en format **pickles** pour chacun des modèles.

On obtient alors les fichiers suivants qui seront stockés dans le sous- répertoire /model\_pickles/ :

- **count\_vectorizer{i}.pkl**

- **model{i}.pkl**

Ces fichiers permettront de faire des prédictions sur les données saisies par l&#39;utilisateur de l&#39;API.

De plus, afin d&#39;optimiser l&#39;API, 2 autres objets nécessaires au préprocessing des données sont sauvegardés dans ce même sous-répertoire :

- NLTKWordTokenizer.pkl

- stopwords.pkl

1.
# API

[damienld/MLE-Project: MLE Training Project (Datascientest) (github.com)](https://github.com/damienld/MLE-Project)

FastAPI a été utilisé pour développer l&#39;API.

![](RackMultipart20210901-4-114lsqm_html_a2af3a21cd481e11.png)

1.
## Description de l&#39;API

L&#39;API comporte 4 endpoint :

- &quot;/&quot; : retourne {score : 1} si l&#39;API fonctionne
- &quot;/get\_username&quot; : retourne le **username** actuellement utilisé _[nécessite une authentification préalable]_
- &quot;/get\_performance&quot; : retourne le **score** du modèle
- &quot;/text\_to\_sentiment/&quot; : retourne la **prédiction** (score de 1 à 5) associé au texte saisi _[nécessite une authentification préalable]_

1.
## Description de la classe ModelFromFiles

Les 2 derniers endpoint s&#39;appuient sur la classe «  **ModelFromFiles**  » définie dans le fichier **model\_to\_load.py**

Cette classe permet de :

- **Charger un modèle** (parmi les 4 existants) à partir des fichiers pré-enregistrés « count\_vectorizer{i}.pkl » et « model{i}.pkl »

- def \_load\_from\_pickles\_files(self)

- **Pré-processer un texte** afin de le rendre exploitable par le modèle

- def preprocess(self, text, pkl\_stopwords, pkl\_tokenizer)

- **Effectuer une prédiction** à partir d&#39;un texte

- def predict(self, text, pkl\_stopwords, pkl\_tokenizer)

1.
## Utilisation d&#39;un type Enum

Afin d&#39;empêcher la saisie d&#39;un numéro de modèle inexistant, il a été choisi d&#39;utiliser un type Enum :

class EnumModel(IntEnum):

    AllBranch = 1

    HK = 2

    California = 3

    Paris = 4

Ainsi, FastAPI renvoie automatiquement un code HTTP 422 si le numéro de modèle ne correspond pas lors de l&#39;appel d&#39;une des fonctions. Ceci évite de devoir contrôler cette valeur manuellement ou de définir des contraintes au niveau des paramètres de fonctions.

1.
# Test de l API

[damienld/MLE-Project\_test: TEST Project for MLE-Project (github.com)](https://github.com/damienld/MLE-Project_test)

1.
## Description

Le script api\_test.py doit être appelé avec les paramètres suivants :

1: &quot;127.0.0.1&quot; (ip address)

2: &quot;8000&quot; (port)

3: &quot;permissions&quot;(endpoint)

4: (sentence)

5: (model\_index)

6: (username)

7: (password)

Ce script se base sur un **dictionnaire**  :

- **Clé**  : concaténation des **paramètres** d&#39;appel possibles
- **Valeur**  : un tuple ( **code\_http\_attendu** , **score\_attendu** )

Lorsqu&#39;un test est lancé on cherche dans ce dictionnaire quels valeurs sont attendus (code http, score). Si ces valeurs sont correctes, le test est réussi.

1.
## Tests effectués

On teste les paramètres suivants (chaque paramètre est séparé par un « # »).

lst\_sentences est une liste de phrase à tester.

#test du endpoint « / » =\&gt; [code HTTP attendu = 200, score attendu = 1]

    &#39;####&#39;: (200, &#39;1&#39;)

#test =\&gt; bad username, 401 attendu

    &#39;text\_to\_sentiment#{sentence}#1#alice1#wonderland&#39;.format(sentence=lst\_sentences[0]): (401, &#39;&#39;)

#test =\&gt; bad password, 401 attendu

    &#39;text\_to\_sentiment#{sentence}#1#alice#wonderland1&#39;.format(sentence=lst\_sentences[0]): (401, &#39;&#39;)

#test bad model\_index=6 =\&gt; status 422 attendu

    &#39;text\_to\_sentiment#{sentence}#6#alice#wonderland&#39;.format(sentence=lst\_sentences[0]): (422, &#39;&#39;)

#test modèle 1=\&gt; score = 1

    &#39;text\_to\_sentiment#{sentence}#1#alice#wonderland&#39;.format(sentence=lst\_sentences[0]): (200, &#39;[1]&#39;)

#test modèle 1=\&gt; score = 3

    &#39;text\_to\_sentiment#{sentence}#1#alice#wonderland&#39;.format(sentence=lst\_sentences[1]): (200, &#39;[3]&#39;)

#test modèle 2=\&gt; score = 4

    &#39;text\_to\_sentiment#{sentence}#2#alice#wonderland&#39;.format(sentence=lst\_sentences[2]): (200, &#39;[4]&#39;)

#test modèle 3=\&gt; score = 3

    &#39;text\_to\_sentiment#{sentence}#3#alice#wonderland&#39;.format(sentence=lst\_sentences[3]): (200, &#39;[3]&#39;)

#test modèle 4=\&gt; score = 2

    &#39;text\_to\_sentiment#{sentence}#4#alice#wonderland&#39;.format(sentence=lst\_sentences[4]): (200, &#39;[2]&#39;) #test =\&gt; score = 2

1.
# Docker

Les images Docker sont disponibles sous Docker Hub.

[Docker MLE Project](https://hub.docker.com/repository/docker/dami1ld/mleproject)

[Docker MLE Project Test](https://hub.docker.com/repository/docker/dami1ld/mleprojecttest)

1.
## Docker de l&#39;API

1.
### Source

_For more information, please refer to https://aka.ms/vscode-docker-python_

FROM python:3.7-slim-buster

EXPOSE 8000

_Keeps Python from generating .pyc files in the container

ENV PYTHONDONTWRITEBYTECODE=1

_Turns off buffering for easier container logging

ENV PYTHONUNBUFFERED=1

_Install pip requirements

COPY requirements.txt .

RUN python -m pip install -r requirements.txt

_copy /model\_pickles and check

COPY model\_pickles/ /model\_pickles/

RUN ls -la /model\_pickles/\*

WORKDIR /app

COPY . /app

_Creates a non-root user with an explicit UID and adds permission to access the /app folder

_For more info, please refer to https://aka.ms/vscode-docker-python-configure-containers

RUN adduser -u 5678 --disabled-password --gecos &quot;&quot; appuser &amp;&amp; chown -R appuser /app

USER appuser

_During debugging, this entry point will be overridden. For more information, please refer to https://aka.ms/vscode-docker-python-debug

CMD [&quot;gunicorn&quot;, &quot;--bind&quot;, &quot;0.0.0.0:8000&quot;, &quot;-k&quot;, &quot;uvicorn.workers.UvicornWorker&quot;, &quot;api:app&quot;]

1.
### Commandes

docker image build . -t dami1ld/mleproject:latest

docker image push dami1ld/mleproject:latest

docker image pull dami1ld/mleproject:latest

1.
## Docker du script de test

1.
### Source

_For more information, please refer to https://aka.ms/vscode-docker-python

FROM python:3.7-slim-buster

_Keeps Python from generating .pyc files in the container

ENV PYTHONDONTWRITEBYTECODE=1

_Turns off buffering for easier container logging

ENV PYTHONUNBUFFERED=1

_Install pip requirements

COPY requirements.txt .

RUN python -m pip install -r requirements.txt

WORKDIR /app

COPY . /app

_Creates a non-root user with an explicit UID and adds permission to access the /app folder

_For more info, please refer to https://aka.ms/vscode-docker-python-configure-containers

RUN adduser -u 5678 --disabled-password --gecos &quot;&quot; appuser &amp;&amp; chown -R appuser /app

USER appuser

_During debugging, this entry point will be overridden. For more information, please refer to https://aka.ms/vscode-docker-python-debug

_!!! Replace $ by \$ as it is a special character

CMD python3 api\_test.py &quot;127.0.0.1&quot; &quot;8000&quot; &quot;&quot; &quot;&quot; &quot;&quot; &quot;&quot; &quot;&quot; \

&amp;&amp; python3 api\_test.py &quot;127.0.0.1&quot; &quot;8000&quot; &quot;text\_to\_sentiment&quot; &quot;Visited 21 5 2014. This park is a joke, three main rides were closed in one park…&quot; \

&amp;&amp; python3 api\_test.py &quot;127.0.0.1&quot; &quot;8000&quot; &quot;text\_to\_sentiment&quot; &quot;Visited 21 5 2014. This park is a joke, three main rides were closed in one park…&quot; 1 &quot;alice&quot; &quot;wonderland1&quot; \

&amp;&amp; python3 api\_test.py &quot;127.0.0.1&quot; &quot;8000&quot; &quot;text\_to\_sentiment&quot; &quot;Visited 21 5 2014. This park is a joke, three main rides were closed in one park…&quot; 6 &quot;alice&quot; &quot;wonderland&quot; \

&amp;&amp; python3 api\_test.py &quot;127.0.0.1&quot; &quot;8000&quot; &quot;text\_to\_sentiment&quot; &quot;Visited 21 5 2014. This park is a joke, three main rides were closed in one park…&quot; 1 &quot;alice&quot; &quot;wonderland&quot; \

1.
### Commandes

docker image build . -t dami1ld/mleprojecttest:latest

docker image push dami1ld/mleprojecttest:latest

docker image pull dami1ld/mleprojecttest:latest

1.
## Docker Compose

Le Docker Compose permet de lancer les 2 conteneurs. D&#39;abord le Docker de l&#39;API puis ensuite le Docker de test de l&#39;API qui affiche dans la console le résultat de chacun des tests.

Les 2 communiquent au travers du réseau « host »

version: &#39;3.4&#39;

services:

  mleproject:

    image: dami1ld/mleproject:latest

    network\_mode: host

  mleproject\_test:

    depends\_on:

      - mleproject

    image: dami1ld/mleprojecttest:latest

    network\_mode: host

1.
## Résultats du test

Sous Docker Desktop, on obtient par exemple (2 tests):

![](RackMultipart20210901-4-114lsqm_html_505c08f5aff1a352.png)

1.
# K8S

Les fichiers Kubernetes sont stockés dans le sous-répertoire /k8s/

1.
## Deployment

1.
### Présentation

Un fichier deployment.yml est créé. Il permet le lancement du conteneur de l&#39;API qui répondra aux requêtes sur le port 8000 du cluster. Ce conteneur sera répliqué 3 fois.

Le conteneur est chargé depuis l&#39;image stockée en ligne dans Docker Hub.

1.
### Source

apiVersion: apps/v1

kind: Deployment

metadata:

  name: mle-deployment

  labels:

    app: mle-api

spec:

  replicas: 3

  selector:

    matchLabels:

      app: mle-api

  template:

    metadata:

      labels:

        app: mle-api

    spec:

      containers:

      - name: mle-api

        image: dami1ld/mleproject:latest

        ports:

        - containerPort: 8000

1.
### Commandes

kubectl create -f deployment.yml

kubectl get deployment

( if needed: ) kubect delete deployments mle-deployment

![](RackMultipart20210901-4-114lsqm_html_65fbe8bb52beb9b9.png)

(Après quelques secondes les 3 répliques sont bien lancées.)

1.
## Service

1.
### Présentation

Un fichier service.yml est créé afin de rendre disponible les 3 répliques sur le port 8000 qui sera mappé au port 8000 défini pour le conteneur dans le Deployment.

.

1.
### Source

apiVersion: v1

kind: Service

metadata:

  name: mle-service

spec:

  type: ClusterIP

  ports:

  - port: 8000

    protocol: TCP

    targetPort: 8000

  selector:

    app: mle-api

1.
### Commandes

kubectl create -f service.yml

kubectl get deployment

( if needed: ) kubect delete service mle-service

![](RackMultipart20210901-4-114lsqm_html_41f21b1d8d9a8265.png)

1.
## Ingress

1.
### Présentation

Un fichier ingress.yml est créé afin de rendre le service disponible depuis l&#39;extérieur.

1.
### Source

apiVersion: networking.k8s.io/v1

kind: Ingress

metadata:

  name: mle-ingress

spec:

  defaultBackend:

    service:

      name: mle-service

      port:

        number: 8000

1.
### Commandes

kubectl create -f ingress.yml

kubectl get ingress

( if needed: ) kubect delete ingress mle-ingress

![](RackMultipart20210901-4-114lsqm_html_e7517617354115da.png)

1.
## Accès

[54.194.241.188:8001/api/v1/namespaces/default/services/mle-service/proxy/get\_performance?modelindex=1](http://54.194.241.188:8001/api/v1/namespaces/default/services/mle-service/proxy/get_performance?modelindex=1)

[Kubernetes Dashboard](http://54.194.241.188:8001/api/v1/namespaces/kubernetes-dashboard/services/http:kubernetes-dashboard:/proxy/#/service?namespace=default)

1.
# Conclusion

L&#39;API a été déployée dans le Cloud Azure [https://disneyreviews.azurewebsites.net/docs#/](https://disneyreviews.azurewebsites.net/docs#/) (attention le 1er appel peut prendre quelques minutes car la config serveur minimale est utilisée).

J&#39;aurais souhaité exploiter le workflow Github de publication automatique mais j&#39;ai manqué de temps pour creuser cette piste.

J&#39;aurais aussi souhaité stocker les username/password dans une BDD MySQL intégrée dans un autre container.

Et enfin j&#39;aurais aimé déployer la partie kubernetes dans Azure.

Ce fût une bonne expérience de tester les outils de développement Windows (VS Code, Docker Desktop, Azure) qui ont amélioré ma productivité lors du développement de ce projet.