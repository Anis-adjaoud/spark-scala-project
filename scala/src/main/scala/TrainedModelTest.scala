import org.apache.spark.sql.{SparkSession, DataFrame} // Importation des classes de base Spark
import org.apache.spark.sql.functions._ // Importation des fonctions SQL Spark ($"", col, etc.)
import ai.onnxruntime._ // Importation de la bibliothèque ONNX Runtime pour l'IA
import scala.collection.JavaConverters._ // Pour convertir les Maps Scala en Maps Java (requis par ONNX)
import java.nio.FloatBuffer // Buffer mémoire optimisé pour transférer les pixels vers le moteur C++ d'ONNX

// Objet de test autonome pour valider le modèle exporté sans l'infrastructure des microservices
object TrainedModelTest {

  // Définition de l'UDF de prétraitement des images
  val preprocessImage = udf((content: Array[Byte]) => {
    try {
      val bais = new java.io.ByteArrayInputStream(content) // Création du flux binaire
      val originalImage = javax.imageio.ImageIO.read(bais) // Lecture de l'image JPG/PNG
      val IMG_SIZE = 150 // Taille cible 150x150 pixels

      // Création du canevas vide pour le redimensionnement
      val resizedImage = new java.awt.image.BufferedImage(IMG_SIZE, IMG_SIZE, java.awt.image.BufferedImage.TYPE_INT_RGB)
      val g = resizedImage.createGraphics() // Récupération du moteur de dessin
      g.drawImage(originalImage, 0, 0, IMG_SIZE, IMG_SIZE, null) // Dessin de l'original dans le nouveau format
      g.dispose() // Fermeture du moteur de dessin

      val pixels = new Array[Double](IMG_SIZE * IMG_SIZE * 3) // Préparation du tableau de pixels (3 canaux)
      var index = 0 // Curseur de position dans le tableau
      for (y <- 0 until IMG_SIZE) { // Boucle sur les lignes
        for (x <- 0 until IMG_SIZE) { // Boucle sur les colonnes
          val color = resizedImage.getRGB(x, y) // Extraction de la couleur ARGB du pixel
          pixels(index)     = ((color >> 16) & 0xFF) / 255.0 // Canal Rouge normalisé
          pixels(index + 1) = ((color >> 8)  & 0xFF) / 255.0 // Canal Vert normalisé
          pixels(index + 2) = (color & 0xFF)          / 255.0 // Canal Bleu normalisé
          index += 3 // Saut au pixel suivant
        }
      }
      pixels // Retour du tableau de pixels final
    } catch {
      case _: Exception => Array.empty[Double] // En cas de fichier corrompu, retourne un tableau vide
    }
  })

  // Classe de données (Case Class) pour structurer proprement les résultats de prédiction
  case class PredictionResult(features: Seq[Float], label: Double, prediction: Int)

  // Fonction principale d'inférence utilisant l'optimisation par partitions
  def predictWithOnnx(df: DataFrame, modelPath: String): DataFrame = {
    val spark = df.sparkSession
    import spark.implicits._

    // mapPartitions : On traite les données par blocs (partitions) plutôt que ligne par ligne
    df.mapPartitions(partition => {
      val env = OrtEnvironment.getEnvironment() // Récupération de l'environnement ONNX (une fois par partition)
      val session = env.createSession(modelPath) // Chargement du modèle en mémoire (une fois par partition)

      val results = partition.map(row => { // Parcours de chaque image dans la partition
        // Conversion du vecteur Double (Spark) en Float (ONNX)
        val features = row.getAs[Seq[Double]]("features").toArray.map(_.toFloat)
        // Création du tenseur d'entrée avec la forme [1 image, 150px, 150px, 3 couleurs]
        val tensor = OnnxTensor.createTensor(
          env,
          FloatBuffer.wrap(features),
          Array(1L, 150L, 150L, 3L)
        )
        // Exécution de la prédiction (On passe le nom de l'entrée attendu par le modèle Keras)
        val result = session.run(Map("flatten_input" -> tensor).asJava)
        // Récupération du résultat (tableau de probabilités pour les 6 classes)
        val output = result.get(0).getValue.asInstanceOf[Array[Array[Float]]]
        // Argmax : On cherche l'index de la probabilité la plus élevée
        val predictedClass = output(0).indexOf(output(0).max)

        // On encapsule les données dans notre objet PredictionResult
        PredictionResult(
          features = features.toSeq,
          label = row.getAs[Double]("label"), // Label réel pour comparaison
          prediction = predictedClass         // Classe prédite par l'IA
        )
      }).toList

      session.close() // Libération de la mémoire de la session ONNX à la fin de la partition
      results.iterator // Retour de l'itérateur de résultats

    }).toDF() // Conversion finale en DataFrame Spark
  }

  def main(args: Array[String]): Unit = {
    // Création de la session Spark locale
    val spark = SparkSession.builder()
      .appName("IntelImagePredict")
      .master("local[*]")
      .getOrCreate()

    import spark.implicits._

    // Configuration des chemins (à adapter selon l'environnement)
    val testInput  = "../data/datasets/intel_dataset/seg_test"
    val modelPath  = "../python/models/model.onnx"

    // Mapping statique des classes (doit être identique à celui utilisé lors de l'entraînement)
    val labelMapping = Map(0 -> "buildings", 1 -> "forest", 2 -> "glacier",
      3 -> "mountain", 4 -> "sea",    5 -> "street")

    println(">>> Chargement et prétraitement des images...")

    // Lecture des images brutes
    val rawTest = spark.read
      .format("binaryFile")
      .option("recursiveFileLookup", "true")
      .load(testInput)

    // Transformation en features (pixels) et extraction du label textuel
    val testProcessed = rawTest
      .withColumn("path_norm",  regexp_replace($"path", "\\\\", "/"))
      .withColumn("label_txt",  element_at(split($"path_norm", "/"), -2))
      .withColumn("features",   preprocessImage($"content"))
      .filter(size($"features") > 0)

    // Utilisation de StringIndexer pour transformer le texte en index (0, 1, 2...)
    val indexer = new org.apache.spark.ml.feature.StringIndexer()
      .setInputCol("label_txt")
      .setOutputCol("label")
      .fit(testProcessed)

    val testFinal = indexer.transform(testProcessed).select("features", "label")

    println(">>> Inférence avec le modèle ONNX...")

    // Lancement de la phase de prédiction
    val results = predictWithOnnx(testFinal, modelPath)

    println(">>> Résultats :")
    results.show(20) // Affichage des 20 premières lignes

    // Calcul de la précision globale (Accuracy)
    val total  = results.count()
    val correct = results.filter($"label" === $"prediction").count()
    val accuracy = correct.toDouble / total * 100

    println(s">>> Accuracy Globale : $correct / $total = ${"%.2f".format(accuracy)}%")

    // Affichage du détail par classe pour identifier les confusions
    println(">>> Détail des prédictions par classe :")
    results
      .groupBy($"prediction")
      .count()
      .orderBy($"prediction")
      .collect()
      .foreach(row => {
        val idx = row.getAs[Int]("prediction")
        val className = labelMapping.getOrElse(idx, "Inconnu")
        println(s"  Classe [$className] : ${row.getAs[Long]("count")} images détectées")
      })

    spark.stop() // Arrêt de la session Spark
  }
}
