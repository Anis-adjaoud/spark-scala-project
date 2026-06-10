package com.ml.microservices

import org.apache.spark.sql.{SparkSession, SaveMode, DataFrame}
import org.apache.spark.sql.functions._
import org.apache.spark.ml.feature.StringIndexer
import java.awt.image.BufferedImage
import javax.imageio.ImageIO
import java.io.{ByteArrayInputStream, FileInputStream, FileWriter}
import java.util.Properties

// MicroService3 — Inférence distribuée avec Spark + ONNX
object PredictService {

  def main(args: Array[String]): Unit = {

    val props = new Properties()
    props.load(new FileInputStream("config.properties"))

    // Récupération des chemins configurés
    val modelPath      = props.getProperty("path.model.onnx", "../python/models/intel_model_cnn.onnx")
    val trainInput     = props.getProperty("path.train.in")
    val testInput      = props.getProperty("path.test.in")
    val predInput      = props.getProperty("path.val.in")
    val predictionsOut = props.getProperty("path.predictions.out", "../data/model_input/predictions_parquet")

    val spark = SparkSession.builder()
      .appName("MicroService3-Inference")
      .master("local[*]")
      .config("spark.driver.memory", "4g") // Mémoire suffisante pour l'inférence locale
      .getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")

    import spark.implicits._

    println("=" * 60)
    println("  MicroService3 — Inférence ONNX")
    println("=" * 60)

    // PHASE 1 : Reconstruction du dictionnaire des classes (Mapping index -> nom)
    // On réutilise la même logique que Pretraitement pour garantir l'ordre des labels
    println(">>> Reconstruction du mapping label depuis les données d'entraînement...")
    val rawTrainForMapping = spark.read
      .format("binaryFile")
      .option("recursiveFileLookup", "true")
      .load(trainInput)
      .withColumn("path_norm", regexp_replace(col("path"), "\\\\", "/"))
      .withColumn("label_txt", element_at(split(col("path_norm"), "/"), -2))
      .select("label_txt")

    val indexer = new StringIndexer()
      .setInputCol("label_txt")
      .setOutputCol("label")
      .fit(rawTrainForMapping)

    val classesVal = indexer.labelsArray.flatten // Liste ordonnée des noms de dossiers (classes)

    println(">>> Mapping index → label (ordre réel du modèle) :")
    classesVal.zipWithIndex.foreach { case (name, idx) =>
      println(s"    $idx -> $name")
    }

    // PHASE 2 : UDF de prétraitement (identique à ImageUtils pour assurer la cohérence)
    val preprocessUDF = udf { (content: Array[Byte]) =>
      try {
        val IMG_SIZE = 150
        // bytes -> ByteArrayInputStream -> stream -> ImageIO.read -> pixels
        val orig    = ImageIO.read(new ByteArrayInputStream(content))
        // resize
        val resized = new BufferedImage(IMG_SIZE, IMG_SIZE, BufferedImage.TYPE_INT_RGB) // nouvelle image vide au format RGB
        val g = resized.createGraphics() // crée un contexte graphique
        g.drawImage(orig, 0, 0, IMG_SIZE, IMG_SIZE, null) // dessine l'image originale redimensionnée dans le contexte graphique
        g.dispose() // libère les ressources graphiquesn - delete
        val pixels = new Array[Double](IMG_SIZE * IMG_SIZE * 3) // tableau de pixels initialisé pour stocker les valeurs normalisées de R, G, B
        var idx = 0 // idx pour parcourir le tableau de pixels
        for (y <- 0 until IMG_SIZE; x <- 0 until IMG_SIZE) { // double boucle pour parcourir chaque pixel de l'image redimensionnée
          val c = resized.getRGB(x, y) // récupère la couleur du pixel (entier ARGB)
          pixels(idx)     = ((c >> 16) & 0xFF) / 255.0 // extrait le canal Rouge, normalise en [0,1] et stocke dans le tableau
          pixels(idx + 1) = ((c >>  8) & 0xFF) / 255.0 // extrait le canal Vert, normalise et stocke
          pixels(idx + 2) =  (c        & 0xFF) / 255.0 // extrait le canal Bleu, normalise et stocke
          idx += 3 // on avance de 3 index dans le tablea pixels
        }
        pixels
      } catch { case _: Exception => Array.empty[Double] }
    }

    // PHASE 3 : UDF d'inférence utilisant le runner singleton
    val modelPathVal = modelPath
    val inferenceUDF = udf { (pixels: Seq[Double]) =>
      OnnxInferenceRunner.predict(modelPathVal, pixels) // Appel de la méthode statique du runner pour obtenir les probabilités de classe à partir du vecteur de pixels
    }

    // Trouve l'index de la probabilité maximale
    val argmaxUDF = udf { (probs: Seq[Double]) =>
      if (probs == null || probs.isEmpty) -1
      else probs. // les probabilités de classe
        zipWithIndex. // associe chaque probabilité à son index
        maxBy(_._1) // prends la paire (probabilité, index) avec la probabilité maximale
        ._2 // retourne le label prédit (index de la classe avec la probabilité la plus élevée)
    }

    // Convertit l'index numérique en nom de classe texte
    val indexToLabelUDF = udf { (idx: Int) =>
      if (idx >= 0 && idx < classesVal.length) classesVal(idx)  // Si l'index est valide, retourne le nom de classe correspondant
      else "unknown" // Si l'index est hors des limites, retourne "unknown"
    }

    // Fonction pour charger les images brutes
    def loadRaw(path: String): DataFrame =
      spark.read
        .format("binaryFile")
        .option("recursiveFileLookup", "true")
        .load(path)
        .withColumn("path_norm", regexp_replace($"path", "\\\\", "/"))
        .withColumn("filename",  element_at(split($"path_norm", "/"), -1)) // Extraction du nom de fichier (dernier élément du chemin)

    // Détection automatique : évaluation (labels connus) ou prédiction pure (labels inconnus)
    val knownClasses = classesVal.toSet // Ensemble des classes connues pour la détection
    def detectMode(raw: DataFrame): String = { // vérifie le mode de fonctionnement en analysant un échantillon des chemins d'accès
      val sample = raw
        .withColumn("parent", element_at(split($"path_norm", "/"), -2)) // Extraction du dossier parent pour un échantillon de fichiers
        .select("parent").limit(10).collect().map(_.getString(0)) // Collecte des parents dans un tableau
      if (sample.exists(p => knownClasses.contains(p))) "evaluation" else "prediction" // Si au moins un parent correspond à une classe connue, on est en mode évaluation, sinon en mode prédiction
    }

    // Pipeline complet : Chargement -> Pixellisation -> Inférence -> Post-traitement
    // la fonction applyInference applique l'ensemble du processus de transformation et d'inférence sur un DataFrame brut, en fonction du mode détecté (évaluation ou prédiction)
    def applyInference(raw: DataFrame, mode: String): DataFrame = {
      val withLabel = if (mode == "evaluation") {
        raw.withColumn("label_txt", element_at(split($"path_norm", "/"), -2))
      } else {
        raw.withColumn("label_txt", lit("unknown"))
      }

      withLabel
        .withColumn("features",        preprocessUDF($"content")) // préprétraitement pour obtenir le vecteur de pixels
        .filter(size($"features") > 0)  // filtrage des lignes où le prétraitement a échoué (vecteur de pixels vide)
        .drop("content", "length", "modificationTime", "path") // nettoyage des colonnes inutiles pour l'inférence
        .withColumn("probabilities",   inferenceUDF($"features")) // application de l'UDF d'inférence pour obtenir les probabilités de classe
        .withColumn("predicted_index", argmaxUDF($"probabilities")) // extraction de l'index de la classe prédite (celle avec la probabilité maximale)
        // Extraction du score de confiance (probabilité max)
        // La fonction aggregate permet de parcourir la liste des probabilités et de garder la valeur maximale (la confiance associée à la prédiction)
        // on prend la probabilite maximale - max = 0, on parcour les probas, si probb > max, max = proba, sinon max reste le même
        .withColumn("confidence",      expr("aggregate(probabilities, cast(0.0 as double), (acc, x) -> if(x > acc, x, acc))"))
        .withColumn("predicted_label", indexToLabelUDF($"predicted_index")) // conversion de l'index prédit en nom de classe texte
        .drop("features", "predicted_index") // nettoyage final des colonnes intermédiaires pour ne garder que les informations essentielles : le label réel (si connu), le label prédit, la confiance et les probabilités complètes pour analyse ultérieure
    }

    // Rapports de performance
    def printEvalReport(df: DataFrame): Unit = {
      val total   = df.count() // Comptage du nombre total d'images traitées
      val correct = df.filter($"label_txt" === $"predicted_label").count() // Comptage du nombre d'images correctement classées (où le label réel correspond au label prédit)
      val acc     = if (total > 0) correct * 100.0 / total else 0.0 // Calcul de l'accuracy globale en pourcentage, avec une vérification pour éviter la division par zéro
      println(f"\n>>> Accuracy Globale : $acc%.2f%% ($correct/$total)")
      // Détail par classe : nombre total, nombre correct, et accuracy par classe
      df.groupBy("label_txt") // regroupement par classe réelle
        .agg(count("*").as("total"), // comptage total d'images par classe
          sum(when($"label_txt" === $"predicted_label", 1).otherwise(0)).as("correct") // comptage du nombre d'images correctement classées par classe (somme conditionnelle)
        )
        .withColumn("accuracy_%", round(col("correct") * 100.0 / col("total"), 2)).orderBy("label_txt").show()
    }

    def printPredReport(df: DataFrame): Unit = {
      println(s"\n>>> Distribution des prédictions :")
      // Affiche le nombre d'images prédites pour chaque classe, trié par volume décroissant
      df.groupBy("predicted_label").count().orderBy(desc("count")).show()
    }

    // --- EXECUTION ---
    println("\n>>> [1/2] Traitement du jeu de TEST (évaluation)...")
    val rawTest  = loadRaw(testInput)
    val testResults = applyInference(rawTest, detectMode(rawTest))
    testResults.cache() // Mise en cache pour éviter de recalculer plusieurs fois lors de l'affichage du rapport et de l'écriture finale
    printEvalReport(testResults)

    println("\n>>> [2/2] Traitement du jeu de PRÉDICTION (labels inconnus)...")
    val rawPred  = loadRaw(predInput)
    val predResults = applyInference(rawPred, detectMode(rawPred))
    predResults.cache()
    printPredReport(predResults)

    // Sauvegarde des prédictions consolidées
    // On sélectionne les colonnes d'intérêt et on ajoute une colonne "source" pour différencier les résultats de test et de prédiction
    val cols = Seq("filename", "path_norm", "label_txt", "predicted_label", "confidence", "probabilities")
    testResults
      .select(cols.map(col): _*) // sélectionne les colonnes d'intérêt
      .withColumn("source", lit("test")) // ajoute une colonne "source" avec la valeur "test" pour les résultats d'évaluation
      .union(predResults.select(cols.map(col): _*).withColumn("source", lit("pred"))) // combine les résultats de test et de prédiction en ajoutant une colonne "source" pour différencier les deux types de résultats
      .write.mode(SaveMode.Overwrite).parquet(predictionsOut)

    // Exportation du mapping au format JSON pour l'interface Streamlit
    val mappingPath = // On remplace le suffixe du fichier Parquet par .json pour créer un fichier de mapping lisible
      predictionsOut.replaceAll("/predictions_parquet$", "/label_mapping.json")

    // Création d'un contenu JSON simple qui associe chaque index à son nom de classe,
    // formaté pour être facilement lisible et utilisable par l'interface Streamlit
    val jsonContent = classesVal.zipWithIndex.map { case (name, idx) => s"""  "$idx": "$name"""" }.mkString("{\n", ",\n", "\n}")
    // Écriture du contenu JSON dans le fichier de mapping
    val fw = new FileWriter(mappingPath); fw.write(jsonContent); fw.close()
    
    println(s"\n>>> Mapping JSON et Parquet sauvegardés dans : $predictionsOut")
    spark.stop()
  }
}
