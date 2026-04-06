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

  private val logger = LoggerFactory.getLogger(this.getClass.getName)

  // ─────────────────────────────────────────────────────────────────────────────
  // UDF
  // ─────────────────────────────────────────────────────────────────────────────
  val computeStats = udf((pixels: Seq[Double]) => {
    val arr = pixels.toArray
    val n   = arr.length / 3
    if (n == 0) {
      (0.0, 0.0, 0.0, 0.0)
    } else {
      var sumR = 0.0; var sumG = 0.0; var sumB = 0.0
      var sumGray = 0.0; var sumGraySq = 0.0
      var i = 0
      while (i < arr.length) {
        val r = arr(i); val g = arr(i + 1); val b = arr(i + 2)
        sumR += r; sumG += g; sumB += b
        val gray = 0.299 * r + 0.587 * g + 0.114 * b
        sumGray   += gray
        sumGraySq += gray * gray
        i += 3
      }
      val meanGray = sumGray / n
      val variance = (sumGraySq / n) - meanGray * meanGray
      val contrast = math.sqrt(if (variance < 0) 0.0 else variance)
      (sumR / n, sumG / n, sumB / n, contrast)
    }
  })

  // ─────────────────────────────────────────────────────────────────────────────
  // Enrichissement
  // ─────────────────────────────────────────────────────────────────────────────
  def enrich(df: DataFrame): DataFrame =
    df.withColumn("stats",    computeStats(col("features")))
      .withColumn("mean_r",   col("stats._1"))
      .withColumn("mean_g",   col("stats._2"))
      .withColumn("mean_b",   col("stats._3"))
      .withColumn("contrast", col("stats._4"))
      .drop("stats")

  // ─────────────────────────────────────────────────────────────────────────────
  // Traitement sécurisé mémoire
  // ─────────────────────────────────────────────────────────────────────────────
  def processAndWrite(
                       spark:            SparkSession,
                       inputPath:        String,
                       outputPath:       String,
                       splitName:        String,
                       targetPartitions: Int
                     ): Unit = {

    logger.info(s"[$splitName] Lecture  : $inputPath")
    val raw = spark.read.parquet(inputPath)

    val repartitioned =
      if (targetPartitions > 0) raw.repartition(targetPartitions)
      else raw

    logger.info(s"[$splitName] Enrichissement des features...")
    val enriched = enrich(repartitioned)

    logger.info(s"[$splitName] Aperçu :")
    enriched
      .select("label", "mean_r", "mean_g", "mean_b", "contrast")
      .limit(5)
      .show(truncate = false)

    logger.info(s"[$splitName] Écriture : $outputPath")
    enriched.write
      .mode(SaveMode.Overwrite)
      .option("compression", "zstd")
      .parquet(outputPath)

    logger.info(s"[$splitName] Terminé.")
  }

  // ─────────────────────────────────────────────────────────────────────────────
  // MAIN
  // ─────────────────────────────────────────────────────────────────────────────
  def main(args: Array[String]): Unit = {

    Configurator.setLevel("org.apache.spark",  Level.ERROR)
    Configurator.setLevel("org.apache.hadoop", Level.ERROR)
    Configurator.setLevel("com.ml.microservices", Level.INFO)

    logger.info("Démarrage du Microservice AddFeatures...")

    // ── CONFIG ────────────────────────────────────────────────────────────────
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

    val defaultPartitions = Runtime.getRuntime.availableProcessors() * 2
    val targetPartitions  = Option(props.getProperty("spark.target.partitions"))
      .map(_.toInt)
      .getOrElse(defaultPartitions)

    logger.info(s"Partitions cible : $targetPartitions")

    // ── SPARK SESSION ─────────────────────────────────────────────────────────
    val spark = SparkSession.builder()
      .appName("IntelImageAddFeatures")
      .master("local[*]")
      .config("spark.driver.memory",   "12g")
      .config("spark.executor.memory", "12g")
      .config("spark.memory.fraction",        "0.7")
      .config("spark.memory.storageFraction", "0.2")
      .config("spark.sql.parquet.compression.codec", "zstd")
      .config("spark.sql.parquet.enableVectorizedReader", "false")
      .config("spark.sql.parquet.mergeSchema", "false")
      .config("spark.sql.inMemoryColumnarStorage.compressed", "true")
      .config("spark.sql.inMemoryColumnarStorage.batchSize", "1000")
      .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
      .config("spark.kryoserializer.buffer.max", "512m")
      .config("spark.ui.showConsoleProgress", "false")
      .getOrCreate()

    logger.info("SparkSession démarrée.")

    // ── TRAIN ────────────────────────────────────────────────────────────────
    processAndWrite(spark, trainInput, trainOutput, "TRAIN", targetPartitions)

    // ── TEST ─────────────────────────────────────────────────────────────────
    processAndWrite(spark, testInput, testOutput, "TEST", targetPartitions)

    logger.info("Exécution terminée avec succès.")
    spark.stop()
  }
}