package com.ml.microservices

import org.apache.spark.sql.{SparkSession, SaveMode}
import org.apache.spark.sql.functions._
import org.apache.spark.ml.feature.StringIndexer
import org.slf4j.LoggerFactory
import java.util.Properties
import java.io.FileInputStream
import org.apache.logging.log4j.Level
import org.apache.logging.log4j.core.config.Configurator

object Pretraitement {
  private val logger = LoggerFactory.getLogger(this.getClass.getName)

  def main(args: Array[String]): Unit = {
    org.apache.logging.log4j.core.config.Configurator.setLevel("org.apache.spark", org.apache.logging.log4j.Level.ERROR)
    org.apache.logging.log4j.core.config.Configurator.setLevel("org.apache.hadoop", org.apache.logging.log4j.Level.ERROR)

    org.apache.logging.log4j.core.config.Configurator.setLevel("com.ml.microservices", org.apache.logging.log4j.Level.INFO)

    logger.info("Démarrage du Microservice de Prétraitement...")

    val props = new Properties()
    try {
      props.load(new FileInputStream("config.properties"))
    } catch {
      case e: Exception =>
        logger.error(s"Erreur config.properties : ${e.getMessage}")
        sys.exit(1)
    }

    val trainInput = props.getProperty("path.train.in")
    val testInput = props.getProperty("path.test.in")
    val trainOutput = props.getProperty("path.train.out")
    val testOutput = props.getProperty("path.test.out")

    implicit val spark: SparkSession = SparkSession.builder()
      .appName("IntelImagePreprocess")
      .master("local[*]")
      .getOrCreate()

    Configurator.setLevel("org.apache.spark", Level.ERROR)
    Configurator.setLevel("org.apache.hadoop", Level.ERROR)

    Configurator.setLevel("com.ml.microservices", Level.INFO)

    import spark.implicits._

    logger.info(">>> Phase 1 : Stats AVANT Prétraitement")
    val rawTrain = spark.read.format("binaryFile").option("recursiveFileLookup", "true").load(trainInput)
    val rawTest = spark.read.format("binaryFile").option("recursiveFileLookup", "true").load(testInput)

    val trainForStats = rawTrain.withColumn("path_norm", regexp_replace($"path", "\\\\", "/"))
      .withColumn("label_txt", element_at(split($"path_norm", "/"), -2))

    ImageUtils.showStats(trainForStats, "Entraînement Brut")

    logger.info(">>> Phase 2 : Prétraitement (UDF)")
    val trainProcessed = ImageUtils.baseProcess(rawTrain)
    val testProcessed = ImageUtils.baseProcess(rawTest)

    ImageUtils.showStats(trainProcessed, "Entraînement après redimensionnement")

    logger.info(">>> Phase 3 : Encodage")
    val indexer = new StringIndexer()
      .setInputCol("label_txt")
      .setOutputCol("label")
      .fit(trainProcessed)

    val trainFinal = indexer.transform(trainProcessed).select("features", "label")
    val testFinal = indexer.transform(testProcessed).select("features", "label")

    logger.info(">>> Phase 4 : Écriture Parquet")
    trainFinal.coalesce(1).write.mode(SaveMode.Overwrite).parquet(trainOutput)
    testFinal.coalesce(1).write.mode(SaveMode.Overwrite).parquet(testOutput)

    indexer.labelsArray.flatten.zipWithIndex.foreach { case (name, idx) =>
      logger.info(s"Mapping : $idx -> $name")
    }

    logger.info("Exécution terminée.")
    spark.stop()
  }
}