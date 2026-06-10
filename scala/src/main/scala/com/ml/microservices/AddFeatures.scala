package com.ml.microservices

import org.apache.spark.sql.{SparkSession, SaveMode, DataFrame}
import org.apache.spark.sql.functions._
import org.apache.spark.sql.types._
import org.slf4j.LoggerFactory
import org.apache.logging.log4j.Level
import org.apache.logging.log4j.core.config.Configurator
import java.io.FileInputStream
import java.util.Properties

object AddFeatures {

  private val logger = LoggerFactory.getLogger(this.getClass.getName) // Crée un logger pour cette classe

  // UDF pour calculer des statistiques de couleur et de contraste sur le vecteur de pixels
  val computeStats = udf((pixels: Seq[Double]) => { // fonction utilisateur - personnalisée pour Spark - elle n'existe pas nativement
    val arr = pixels.toArray // Conversion en tableau pour accès rapide
    val n = arr.length / 3 // Nombre de pixels (chaque pixel a 3 composantes R,G,B)
    if (n == 0) {
      (0.0, 0.0, 0.0, 0.0) // Cas de sécurité pour éviter la division par zéro - image vide ou mal lue
    } else {
      var sumR = 0.0; var sumG = 0.0; var sumB = 0.0
      var sumGray = 0.0; var sumGraySq = 0.0
      var i = 0
      while (i < arr.length) { // Boucle while optimisée pour Spark
        // Extraction des canaux R, G, B
        val r = arr(i); val g = arr(i + 1); val b = arr(i + 2)
        sumR += r; sumG += g; sumB += b // Somme des canaux pour la moyenne
        // Calcul de la luminosité (gris) selon la pondération standard
        val gray = 0.299 * r + 0.587 * g + 0.114 * b // Formule de conversion en niveaux de gris
        // - chaque canal contribue différemment à la perception de la luminosité
        // - tout dépends de la sensibilité de l'oeil humain à chaque couleur
        sumGray   += gray
        sumGraySq += gray * gray // Pour le calcul de la variance
        i += 3
      }
      val meanGray = sumGray / n // Moyenne de luminance
      // Calcul de la variance du gris
      val variance = (sumGraySq / n) - meanGray * meanGray
      // Contraste = Écart-type (racine de la variance)
      val contrast = math.sqrt(if (variance < 0) 0.0 else variance)
      (sumR / n, sumG / n, sumB / n, contrast) // Retourne un tuple de 4 valeurs
    }
  })

  // Ajoute les nouvelles colonnes calculées au DataFrame
  def enrich(df: DataFrame): DataFrame =
    df.withColumn("stats",    computeStats(col("features"))) // Colonne structurée temporaire
      // eclate la colonne "stats" en 4 colonnes individuelles pour chaque statistique
      .withColumn("mean_r",   col("stats._1")) // Extraction de la moyenne Rouge
      .withColumn("mean_g",   col("stats._2")) // Moyenne Vert
      .withColumn("mean_b",   col("stats._3")) // Moyenne Bleu
      .withColumn("contrast", col("stats._4")) // Contraste
      .drop("stats") // Nettoyage de la colonne temporaire

  // Logique de lecture, enrichissement et écriture sécurisée
  def processAndWrite(
                       spark:            SparkSession,
                       inputPath:        String,
                       outputPath:       String,
                       splitName:        String,
                       targetPartitions: Int
                     ): Unit = {

    logger.info(s"[$splitName] Lecture  : $inputPath")
    val raw = spark.read.parquet(inputPath) // Lecture du fichier Parquet produit par MS1

    // Redécoupe les données en morceaux plus petit des données pour éviter les problèmes de mémoire (OOM)
    val repartitioned =
      if (targetPartitions > 0) raw.repartition(targetPartitions)
      else raw

    logger.info(s"[$splitName] Enrichissement des features...")
    val enriched = enrich(repartitioned) // Appel de la fonction d'enrichissement

    // Affichage un petit échantillon dans la console
    logger.info(s"[$splitName] Aperçu :")
    enriched
      .select("label", "mean_r", "mean_g", "mean_b", "contrast")
      .limit(5)
      .show(truncate = false) // sans couper les valeurs pour une meilleure lisibilité

    logger.info(s"[$splitName] Écriture : $outputPath")
    enriched.write
      .mode(SaveMode.Overwrite)
      .option("compression", "zstd") // Utilisation de l'algorithme de compression ZSTD (rapide et efficace)
      .parquet(outputPath)

    logger.info(s"[$splitName] Terminé.")
  }

  def main(args: Array[String]): Unit = {
    // Config logs
    Configurator.setLevel("org.apache.spark",  Level.ERROR)
    Configurator.setLevel("org.apache.hadoop", Level.ERROR)
    Configurator.setLevel("com.ml.microservices", Level.INFO)

    logger.info("Démarrage du Microservice AddFeatures...")

    // Chargement Config
    val props = new Properties()
    try {
      props.load(new FileInputStream("config.properties"))
    } catch {
      case e: Exception =>
        logger.error(s"Erreur config.properties : ${e.getMessage}")
        sys.exit(1)
    }

    val trainInput  = props.getProperty("path.train.out")
    val testInput   = props.getProperty("path.test.out")
    val trainOutput = props.getProperty("path.train.out.features")
    val testOutput  = props.getProperty("path.test.out.features")

    // Calcul automatique du nombre de partitions optimal (2x le nombre de coeurs CPU)
    // - Détecte le nombre de cœurs de l'ordinateur
    // - fait *2 pour le partions ( 2 partitions par coeur )
    val defaultPartitions = Runtime.getRuntime.availableProcessors() * 2
    val targetPartitions  = Option(props.getProperty("spark.target.partitions")) // config spark
      .map(_.toInt) // cast en int
      .getOrElse(defaultPartitions) // Si la config est absente, utilise la valeur par défaut

    logger.info(s"Partitions cible : $targetPartitions")

    // Configuration Spark poussée pour la gestion de la mémoire
    val spark = SparkSession.builder()
      .appName("IntelImageAddFeatures")
      .master("local[*]") // Utilise tous les cœurs CPU disponibles
      .config("spark.driver.memory",   "12g") // Allocation de 12 Go de RAM au Driver
      .config("spark.executor.memory", "12g") // Allocation de 12 Go de RAM aux Worker spark
      .config("spark.memory.fraction",        "0.7") // Reserve 70% de la RAM pour le calcul
      .config("spark.memory.storageFraction", "0.2") // Reserve 20% de la RAM pour le cache
      .config("spark.sql.parquet.compression.codec", "zstd") // Algo de compression des fichiers Parquet
      .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer") // Sérialiseur performant
      .config("spark.kryoserializer.buffer.max", "512m") // Taille max du buffer
      .getOrCreate()

    logger.info("SparkSession démarrée.")

    // Traitement du jeu d'entraînement
    processAndWrite(spark, trainInput, trainOutput, "TRAIN", targetPartitions)

    // Traitement du jeu de test
    processAndWrite(spark, testInput, testOutput, "TEST", targetPartitions)

    logger.info("Exécution terminée avec succès.")
    spark.stop()
  }
}
