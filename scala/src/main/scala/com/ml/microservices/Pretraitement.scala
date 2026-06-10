package com.ml.microservices

import org.apache.spark.sql.{SparkSession, SaveMode} // Importation pour la session Spark et le mode d'écriture
import org.apache.spark.sql.functions._ // Fonctions SQL Spark
import org.apache.spark.ml.feature.StringIndexer // Outil pour transformer des labels texte en index numériques
import org.slf4j.LoggerFactory // Logging
import java.util.Properties // Pour gérer les fichiers de configuration
import java.io.FileInputStream // Pour lire des fichiers physiques
import org.apache.logging.log4j.Level // Pour définir les niveaux de log
import org.apache.logging.log4j.core.config.Configurator // Pour configurer le système de log

// Ce fichier est le point d'entrée de tout ton pipeline. Son rôle est de transformer une masse de fichiers images désordonnés en
//-> une structure de données mathématique propre et exploitable par une IA ( vecteurs )
object Pretraitement {
  private val logger = LoggerFactory.getLogger(this.getClass.getName)

  def main(args: Array[String]): Unit = {
    // Configuration stricte des logs pour masquer les messages internes verbeux de Spark/Hadoop
    // Force Spark et Hadoop à ne mémoriser que les erreurs critique - eviter d'avoir des logs de debug ou d'info qui polluent la console
    org.apache.logging.log4j.core.config.Configurator.setLevel("org.apache.spark", org.apache.logging.log4j.Level.ERROR)
    org.apache.logging.log4j.core.config.Configurator.setLevel("org.apache.hadoop", org.apache.logging.log4j.Level.ERROR)
    org.apache.logging.log4j.core.config.Configurator.setLevel("com.ml.microservices", org.apache.logging.log4j.Level.INFO)

    logger.info("Démarrage du Microservice de Prétraitement...")

    // Chargement du fichier config.properties contenant les chemins d'accès
    val props = new Properties()
    try {
      // ne jamais coder de chemins "en dur" (hardcoded)
      // En cas deplacement changement de path etc, on peut juste modifier le fichier de config sans toucher au code
      props.load(new FileInputStream("config.properties"))
    } catch {
      case e: Exception =>
        logger.error(s"Erreur config.properties : ${e.getMessage}")
        sys.exit(1) // Arrêt si la config est manquante
    }

    // Récupération des chemins configurés
    val trainInput = props.getProperty("path.train.in")
    val testInput = props.getProperty("path.test.in")
    val trainOutput = props.getProperty("path.train.out")
    val testOutput = props.getProperty("path.test.out")

    // Initialisation du point d'entrée Spark (Master local utilisant tous les coeurs)
    implicit val spark: SparkSession = SparkSession.builder()
      .appName("IntelImagePreprocess")
      .master("local[*]") // ordonne à Spark d'utiliser tous les cœurs logiques de ton processeur
      .getOrCreate()

    // Redondance de la configuration des logs (certaines versions de Spark l'exigent)
    Configurator.setLevel("org.apache.spark", Level.ERROR)
    Configurator.setLevel("org.apache.hadoop", Level.ERROR)
    Configurator.setLevel("com.ml.microservices", Level.INFO)

    import spark.implicits._

    logger.info(">>> Phase 1 : Stats AVANT Prétraitement")
    // Lecture des fichiers binaires - (images) - pas du texte
    // Récursivement dans les sous-dossiers
    val rawTrain = spark.read.format("binaryFile").option("recursiveFileLookup", "true").load(trainInput)
    val rawTest = spark.read.format("binaryFile").option("recursiveFileLookup", "true").load(testInput)

    // Préparation d'une vue temporaire pour analyser les classes présentes
    val trainForStats = rawTrain.withColumn("path_norm", regexp_replace($"path", "\\\\", "/")) // Harmonisation des chemins (Windows vs Unix)
      .withColumn("label_txt", element_at(split($"path_norm", "/"), -2)) // On découpe le chemin et on prend l'avant-dernier élément comme label (nom du dossier parent)

    // Affichage des statistiques de répartition initiales
    ImageUtils.showStats(trainForStats, "Entraînement Brut") // <- here

    logger.info(">>> Phase 2 : Prétraitement (UDF)")
    // Appel de la logique de redimensionnement et pixellisation définie dans ImageUtils
    val trainProcessed = ImageUtils.baseProcess(rawTrain) // <- here
    val testProcessed = ImageUtils.baseProcess(rawTest) // <- here

    // Vérification des stats après traitement
    ImageUtils.showStats(trainProcessed, "Entraînement après redimensionnement")

    logger.info(">>> Phase 3 : Encodage")
    // Crée un dictionnaire qui associe un nombre à chaque texte (ex: "buildings" -> 0, "forest" -> 1)
    val indexer = new StringIndexer() // Nouveau transformeur Spark (mais pas encore entraîné)
      .setInputCol("label_txt") // Colonne d'entrée (texte)
      .setOutputCol("label") // Colonne de sortie (index numérique)
      .fit(trainProcessed) // Apprentissage du mapping texte -> index
    // mapping : regroupe les element
    // -> compte le nombre d'element par classe
    // -> classe la plus fréquente reçoit l'index 0, la suivante 1 etc

    // Application de l'encodage et sélection des colonnes finales
    val trainFinal = indexer.transform(trainProcessed).select("features", "label")
    val testFinal = indexer.transform(testProcessed).select("features", "label")

    logger.info(">>> Phase 4 : Écriture Parquet")
    // Écriture au format Parquet (format binaire compressé et performant)
    // coalesce(1) permet d'avoir un seul fichier physique en sortie
    // - force spark à regrouper les données en une seule partition avant d'écrire
    trainFinal.coalesce(1).write.mode(SaveMode.Overwrite).parquet(trainOutput)
    testFinal.coalesce(1).write.mode(SaveMode.Overwrite).parquet(testOutput)

    // Journalisation du mapping final pour référence
    indexer.
      labelsArray. // on récupère les labels uniques texte du mapping final (tableau d'index -> nom de classe)
      flatten. // applatie le tableau
      zipWithIndex. // associe chaque valeur à son index
      foreach { case (name, idx) =>
      logger.info(s"Mapping : $idx -> $name")
    }

    logger.info("Exécution terminée.")
    spark.stop() // Fermeture propre de la session
  }
}
