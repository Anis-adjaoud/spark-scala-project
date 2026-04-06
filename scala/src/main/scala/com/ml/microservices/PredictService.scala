package com.ml.microservices

import org.apache.spark.sql.{SparkSession, SaveMode, DataFrame}
import org.apache.spark.sql.functions._
import org.apache.spark.ml.feature.StringIndexer
import java.awt.image.BufferedImage
import javax.imageio.ImageIO
import java.io.{ByteArrayInputStream, FileInputStream, FileWriter}
import java.util.Properties

// ─────────────────────────────────────────────────────────────────────────────
// MicroService3 — Inférence Spark + ONNX Runtime
//
// Deux modes détectés automatiquement selon la structure des dossiers :
//
//  • Mode ÉVALUATION (seg_test) :
//      images organisées en sous-dossiers par classe
//      → label_txt connu → accuracy + matrice de confusion
//      → Parquet : filename, path_norm, label_txt, predicted_label,
//                  confidence, probabilities
//
//  • Mode PRÉDICTION (seg_pred) :
//      images à plat, sans sous-dossier de classe
//      → label_txt = "unknown"
//      → Parquet : filename, path_norm, predicted_label,
//                  confidence, probabilities
// ─────────────────────────────────────────────────────────────────────────────
object PredictService {

  def main(args: Array[String]): Unit = {

    val props = new Properties()
    props.load(new FileInputStream("config.properties"))

    val modelPath      = props.getProperty("path.model.onnx",
                           "../python/models/intel_model_cnn.onnx")
    val trainInput     = props.getProperty("path.train.in")
    val testInput      = props.getProperty("path.test.in")
    val predInput      = props.getProperty("path.val.in")
    val predictionsOut = props.getProperty("path.predictions.out",
                           "../data/model_input/predictions_parquet")

    val spark = SparkSession.builder()
      .appName("MicroService3-Inference")
      .master("local[*]")
      .config("spark.driver.memory", "4g")
      .getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")

    import spark.implicits._

    println("=" * 60)
    println("  MicroService3 — Inférence ONNX")
    println("=" * 60)

    // ── Reconstruction du mapping label ─────────────────────────────────────
    // Re-fit le même StringIndexer que Pretraitement.scala sur les données brutes
    // d'entraînement → garantit exactement le même ordre index→label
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

    val classesVal = indexer.labelsArray.flatten  // index 0 = classe la plus fréquente

    println(">>> Mapping index → label (ordre réel du modèle) :")
    classesVal.zipWithIndex.foreach { case (name, idx) =>
      println(s"    $idx -> $name")
    }

    // ── UDF prétraitement ────────────────────────────────────────────────────
    val preprocessUDF = udf { (content: Array[Byte]) =>
      try {
        val IMG_SIZE = 150
        val orig    = ImageIO.read(new ByteArrayInputStream(content))
        val resized = new BufferedImage(IMG_SIZE, IMG_SIZE, BufferedImage.TYPE_INT_RGB)
        val g = resized.createGraphics()
        g.drawImage(orig, 0, 0, IMG_SIZE, IMG_SIZE, null)
        g.dispose()
        val pixels = new Array[Double](IMG_SIZE * IMG_SIZE * 3)
        var idx = 0
        for (y <- 0 until IMG_SIZE; x <- 0 until IMG_SIZE) {
          val c = resized.getRGB(x, y)
          pixels(idx)     = ((c >> 16) & 0xFF) / 255.0
          pixels(idx + 1) = ((c >>  8) & 0xFF) / 255.0
          pixels(idx + 2) =  (c        & 0xFF) / 255.0
          idx += 3
        }
        pixels
      } catch { case _: Exception => Array.empty[Double] }
    }

    // ── UDF inférence ONNX ───────────────────────────────────────────────────
    val modelPathVal = modelPath

    val inferenceUDF = udf { (pixels: Seq[Double]) =>
      OnnxInferenceRunner.predict(modelPathVal, pixels)
    }
    val argmaxUDF = udf { (probs: Seq[Double]) =>
      if (probs == null || probs.isEmpty) -1
      else probs.zipWithIndex.maxBy(_._1)._2
    }
    val indexToLabelUDF = udf { (idx: Int) =>
      if (idx >= 0 && idx < classesVal.length) classesVal(idx) else "unknown"
    }

    // ── Chargement brut ──────────────────────────────────────────────────────
    def loadRaw(path: String): DataFrame =
      spark.read
        .format("binaryFile")
        .option("recursiveFileLookup", "true")
        .load(path)
        .withColumn("path_norm", regexp_replace($"path", "\\\\", "/"))
        .withColumn("filename",  element_at(split($"path_norm", "/"), -1))

    // ── Détection du mode ────────────────────────────────────────────────────
    // Le dossier parent (-2) est une classe connue → mode évaluation
    // Sinon (même nom que le dossier racine ou inconnu) → mode prédiction
    val knownClasses = classesVal.toSet

    def detectMode(raw: DataFrame): String = {
      val sample = raw
        .withColumn("parent", element_at(split($"path_norm", "/"), -2))
        .select("parent")
        .limit(10)
        .collect()
        .map(_.getString(0))

      if (sample.exists(p => knownClasses.contains(p))) "evaluation" else "prediction"
    }

    // ── Pipeline commun ──────────────────────────────────────────────────────
    def applyInference(raw: DataFrame, mode: String): DataFrame = {
      val withLabel = if (mode == "evaluation") {
        raw.withColumn("label_txt", element_at(split($"path_norm", "/"), -2))
      } else {
        raw.withColumn("label_txt", lit("unknown"))
      }

      withLabel
        .withColumn("features",        preprocessUDF($"content"))
        .filter(size($"features") > 0)
        .drop("content", "length", "modificationTime", "path")
        .withColumn("probabilities",   inferenceUDF($"features"))
        .withColumn("predicted_index", argmaxUDF($"probabilities"))
        .withColumn("confidence",      expr(
          "aggregate(probabilities, cast(0.0 as double), (acc, x) -> if(x > acc, x, acc))"))
        .withColumn("predicted_label", indexToLabelUDF($"predicted_index"))
        .drop("features", "predicted_index")
    }

    // ── Rapport évaluation ───────────────────────────────────────────────────
    def printEvalReport(df: DataFrame): Unit = {
      val total   = df.count()
      val correct = df.filter($"label_txt" === $"predicted_label").count()
      val acc     = if (total > 0) correct * 100.0 / total else 0.0
      println(f"\n>>> Accuracy : $correct%d / $total%d = $acc%.2f%%")

      println("\n>>> Accuracy par classe :")
      df.groupBy("label_txt")
        .agg(
          count("*").as("total"),
          sum(when($"label_txt" === $"predicted_label", 1).otherwise(0)).as("correct")
        )
        .withColumn("accuracy_%", round(col("correct") * 100.0 / col("total"), 2))
        .orderBy("label_txt")
        .show()
    }

    // ── Rapport prédiction ───────────────────────────────────────────────────
    def printPredReport(df: DataFrame): Unit = {
      println(s"\n>>> Images classifiées : ${df.count()}")
      println("\n>>> Distribution des prédictions :")
      df.groupBy("predicted_label").count().orderBy(desc("count")).show()
      println("\n>>> Exemples (20 premières) :")
      df.select("filename", "predicted_label", "confidence").show(20)
    }

    // ════════════════════════════════════════════════════════════════════════
    // Traitement du jeu de TEST (seg_test — évaluation)
    // ════════════════════════════════════════════════════════════════════════
    println("\n>>> [1/2] Traitement du jeu de TEST (évaluation)...")
    val rawTest  = loadRaw(testInput)
    val modeTest = detectMode(rawTest)
    println(s"    Mode détecté : $modeTest")

    val testResults = applyInference(rawTest, modeTest)
    testResults.cache()

    if (modeTest == "evaluation") printEvalReport(testResults)
    else printPredReport(testResults)

    // ════════════════════════════════════════════════════════════════════════
    // Traitement du jeu de PRÉDICTION (seg_pred — labels inconnus)
    // ════════════════════════════════════════════════════════════════════════
    println("\n>>> [2/2] Traitement du jeu de PRÉDICTION (labels inconnus)...")
    val rawPred  = loadRaw(predInput)
    val modePred = detectMode(rawPred)
    println(s"    Mode détecté : $modePred")

    val predResults = applyInference(rawPred, modePred)
    predResults.cache()

    printPredReport(predResults)

    // ── Sauvegarde ───────────────────────────────────────────────────────────
    // Colonnes communes aux deux DataFrames
    val cols = Seq("filename", "path_norm", "label_txt", "predicted_label", "confidence", "probabilities")

    val allResults = testResults.select(cols.map(col): _*)
      .withColumn("source", lit("test"))
      .union(
        predResults.select(cols.map(col): _*)
          .withColumn("source", lit("pred"))
      )

    allResults.write.mode(SaveMode.Overwrite).parquet(predictionsOut)
    println(s"\n>>> Prédictions sauvegardées : $predictionsOut")

    // ── Sauvegarde du mapping index→label en JSON pour Streamlit ────────────
    val mappingPath = predictionsOut.replaceAll("/predictions_parquet$", "/label_mapping.json")
    val jsonContent = classesVal.zipWithIndex
      .map { case (name, idx) => s"""  "$idx": "$name"""" }
      .mkString("{\n", ",\n", "\n}")
    val fw = new FileWriter(mappingPath)
    fw.write(jsonContent)
    fw.close()
    println(s">>> Mapping label sauvegardé : $mappingPath")

    println("\n>>> Mapping des classes :")
    classesVal.zipWithIndex.foreach { case (name, idx) =>
      println(s"    $idx -> $name")
    }
    println("=" * 60)

    spark.stop()
  }
}
