package com.ml.microservices

import java.nio.FloatBuffer // Pour gérer les buffers mémoire natifs requis par ONNX

// Singleton pour gérer la session ONNX Runtime sur les executors Spark
object OnnxInferenceRunner {

  import ai.onnxruntime.{OrtEnvironment, OrtSession, OnnxTensor}

  // Environnement ONNX Runtime (créé une seule fois par JVM sur chaque machine)
  @transient private lazy val ortEnv: OrtEnvironment = // lazy val la session ne sera créée que lors de la première utilisation, et @transient évite sa sérialisation lors du passage sur les executors
  // @transient : indique que cette variable n'est pas partagée sur les env spark.
    OrtEnvironment.getEnvironment()

  @transient private var _session: OrtSession = _ // Stockage du modèle chargé (session ONNX) - initialisé à null
  @transient private var _loadedPath: String  = _ // Stockage le chemin du modèle actuel

  // Fonction de prédiction synchronisée pour éviter les accès concurrents sur le même executor
  def predict(modelPath: String, pixels: Seq[Double]): Array[Double] =
    synchronized { // vérouille l'accès à cette fonction - elle est utilisée qu'un seule fois
      // Chargement (ou rechargement) du modèle si nécessaire
      if (_session == null || _loadedPath != modelPath) {
        _session    = ortEnv.createSession(modelPath, new OrtSession.SessionOptions()) // charge les poids du modèles
        _loadedPath = modelPath // mets à jour son chemin
      }
      // Identification du nom de la couche d'entrée
      val inputName = _session.getInputNames.iterator().next()
      // Conversion des pixels Double en Float pour le moteur ONNX
      val floatPx   = pixels.map(_.toFloat).toArray // flaot est plus adapté pour les calculs ML
      // Définition de la forme du tenseur d'entrée [batch_size=1, height=150, width=150, channels=3]
      val shape     = Array(1L, 150L, 150L, 3L)
      // Création du tenseur à partir du buffer de pixels
      val tensor    = OnnxTensor.createTensor(ortEnv, FloatBuffer.wrap(floatPx), shape)
      try {
        // Exécution de l'inférence
        val results = _session.run(java.util.Collections.singletonMap(inputName, tensor))
        try {
          // Récupération et conversion des scores de sortie (probabilités par classe)
          val output = results.get(0).getValue.asInstanceOf[Array[Array[Float]]] // ONNX retourne un tableau 2D [batch_size, num_classes],
          output(0).map(_.toDouble) // Conversion en Double pour la cohérence avec le reste du pipeline
        } finally results.close() // Libération des résultats intermédiaires
      } finally tensor.close() // Libération de la mémoire du tenseur
    }
}
