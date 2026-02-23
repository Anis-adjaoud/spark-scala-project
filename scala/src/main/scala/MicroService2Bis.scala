import org.apache.spark.sql._
import org.apache.spark.sql.expressions.UserDefinedFunction
import org.apache.spark.sql.functions._

import scala.collection.mutable.ArrayBuffer

object MicroService2Bis {
  val IMG_SIZE = 150

  // --- CORE SCALA LOGIC ---
  private def colorHistogramLogic(pixels: Seq[Double]): Seq[Double] = {
    try {
      if (pixels == null || pixels.isEmpty) {
        Seq.empty[Double]
      } else {
        val bins = 64
        val hist = Array.fill[Double](bins * 3)(0)

        def getBin(v: Double): Int = {
          val b = (v * bins).toInt
          if (b >= bins) bins - 1
          else if (b < 0) 0
          else b
        }

        val img = pixels.toArray
        val totalPixels = IMG_SIZE * IMG_SIZE // Assuming full image

        for (i <- 0 until totalPixels) {
          val base = i * 3
          // Ensure we don't go out of bounds for RGB components
          if (base + 2 < img.length) {
            val rBin = getBin(img(base))
            val gBin = getBin(img(base + 1))
            val bBin = getBin(img(base + 2))

            hist(rBin) += 1
            hist(bins + gBin) += 1
            hist(bins * 2 + bBin) += 1
          }
        }

        // normalisation
        if (totalPixels > 0) {
          for (i <- hist.indices) {
            hist(i) = hist(i) / totalPixels
          }
        }
        hist.toSeq
      }
    } catch {
      case e: Exception =>
        System.err.println(s"Error in colorHistogramLogic: ${e.getMessage}")
        Seq.empty[Double]
    }
  }

  private def regionStatsLogic(pixels: Seq[Double]): Seq[Double] = {
    try {
      if (pixels == null || pixels.isEmpty) {
        Seq.empty[Double]
      } else {
        val grid = 5
        val regionH, regionW = IMG_SIZE / grid
        val featuresPerRegion = 9 // 3 (mean, std, min) x 3 (RGB)

        val stats = new Array[Double](grid * grid * featuresPerRegion)
        val img = pixels.toArray
        var statIdx = 0

        for (row <- 0 until grid) {
          for(col <- 0 until grid) {
            val regionR = ArrayBuffer[Double]()
            val regionG = ArrayBuffer[Double]()
            val regionB = ArrayBuffer[Double]()

            for (x <- row * regionH until((row + 1) * regionH)) {
              for (y <- col * regionW until((col + 1) * regionW)) {
                val idx = (y * IMG_SIZE + x) * 3
                if (idx + 2 < img.length) { // Ensure within bounds
                  regionR += img(idx)
                  regionG += img(idx + 1)
                  regionB += img(idx + 2)
                }
              }
            }

            if (regionR.nonEmpty) {
              val rMean = regionR.sum / regionR.size
              stats(statIdx) = rMean
              stats(statIdx + 1) = math.sqrt(regionR.map(v => math.pow(v - rMean, 2)).sum / regionR.size)
              stats(statIdx + 2) = regionR.min

              val gMean = regionG.sum / regionG.size
              stats(statIdx + 3) = gMean
              stats(statIdx + 4) = math.sqrt(regionG.map(v => math.pow(v - gMean, 2)).sum / regionG.size)
              stats(statIdx + 5) = regionG.min

              val bMean = regionB.sum / regionB.size
              stats(statIdx + 6) = bMean
              stats(statIdx + 7) = math.sqrt(regionB.map(v => math.pow(v - bMean, 2)).sum / regionB.size)
              stats(statIdx + 8) = regionB.min
            }
            statIdx += featuresPerRegion
          }
        }
        stats.toSeq
      }
    } catch {
      case e: Exception =>
        System.err.println(s"Error in regionStatsLogic: ${e.getMessage}")
        Seq.empty[Double]
    }
  }

  // --- SPARK UDF WRAPPERS ---

  private val extractColorHistogram: UserDefinedFunction = udf(colorHistogramLogic _)
  private val extractRegionStats: UserDefinedFunction = udf(regionStatsLogic _)
  
  // Custom UDF to combine arrays
  private val array_union = udf((arr1: Seq[Double], arr2: Seq[Double], arr3: Seq[Double]) => {
    val nonNullArrs = Seq(arr1, arr2, arr3).filter(_ != null).flatten
    nonNullArrs
  })

  def main(args: Array[String]): Unit = {

    val spark = SparkSession
      .builder()
      .appName("Microservice2Bis - Histograms and Region Stats")
      .master("local[*]")
      .config("spark.sql.parquet.enableVectorizedReader", "false")
      .getOrCreate()

    import spark.implicits._

    // Input paths from Microservice1 output
    val trainInput = "../data/model_input/train_ready_parquet"
    val testInput  = "../data/model_input/test_ready_parquet"

    // Output paths for Microservice2Bis
    val trainOutput = "../data/model_input/train_hist_stats_features_parquet"
    val testOutput  = "../data/model_input/test_hist_stats_features_parquet"

    println(">>> DÉBUT : Microservice2Bis - Extraction d'Histogrammes et Statistiques Régionales")

    println("    Chargement des données d'entraînement venant du MS1...")
    val trainRaw = spark.read.parquet(trainInput)
    println(s"    ${trainRaw.count()} lignes d'entraînement lues.")

    println("    Chargement des données de test venant du MS1...")
    val testRaw = spark.read.parquet(testInput)
    println(s"    ${testRaw.count()} lignes de test lues.")

    println("    Extraction et ajout des nouvelles features (Histogrammes et Stats Régionales)...")

    def engineerFeatures(df: DataFrame): DataFrame = {
      df
        .withColumnRenamed("features", "original_pixels") // Rename original features for clarity
        .withColumn("hist_features", extractColorHistogram($"original_pixels"))
        .withColumn("stat_features", extractRegionStats($"original_pixels"))
        // Combine all into a new single feature vector for models that prefer it
        .withColumn("combined_features", array_union($"original_pixels", $"hist_features", $"stat_features"))
        .filter(size($"hist_features") > 0 && size($"stat_features") > 0) // Filter out rows where extraction failed
        .select(
          $"original_pixels".as("features"), // Keep original "features" name for compatibility
          $"label",
          $"hist_features",
          $"stat_features",
          $"combined_features"
        )
    }

    val trainFeatures = engineerFeatures(trainRaw)
    val testFeatures  = engineerFeatures(testRaw)

    println("    Sauvegarde des données d'entraînement augmentées...")
    trainFeatures.write.mode(SaveMode.Overwrite).parquet(trainOutput)
    println("    Données d'entraînement sauvegardées.")

    println("    Sauvegarde des données de test augmentées...")
    testFeatures.write.mode(SaveMode.Overwrite).parquet(testOutput)
    println("    Données de test sauvegardées.")

    println(">>> SUCCÈS : Microservice2Bis terminé.")

    spark.stop()
  }
}
