/*import org.apache.spark.sql._
import org.apache.spark.sql.expressions.UserDefinedFunction
import org.apache.spark.sql.functions._

import scala.collection.mutable.ArrayBuffer

object MicroService2 {
  val IMG_SIZE = 150

  // extracts how many occurrences of each color
  val extractColorHistogram: UserDefinedFunction = udf((pixels: Seq[Double]) => {
    try {
      val bins = 64
      // 64 bins for each color (RGB)
      val hist = Array.fill[Double](64 * 3)(0)

      def getBin(v: Double): Int = {
        val b = (v * bins).toInt
        // out of limit -> last bin
        if (b >= bins) bins - 1   // ✅ FIX
        else if (b < 0) 0
        else b
      }

      val img = pixels.toArray

      for (i <- 0 until(IMG_SIZE * IMG_SIZE)) {
        val base = i * 3

        // find bins
        val rBin = getBin(img(base))        // ✅ FIX
        val gBin = getBin(img(base + 1))    // ✅ FIX
        val bBin = getBin(img(base + 2))    // ✅ FIX

        // add each one to its respective bin
        hist(rBin) += 1
        hist(bins + gBin) += 1
        hist(bins * 2 + bBin) += 1
      }

      // normalisation
      val total = IMG_SIZE * IMG_SIZE
      for (i <- hist.indices) {
        hist(i) = hist(i) / total
      }

      hist.toSeq


    } catch {
      case _: Exception => Seq.empty[Double]   // ✅ FIX (même type)
    }
  })

  // extracts stats related to the position of each color
  val extractRegionStats: UserDefinedFunction= udf((pixels: Seq[Double]) => {
    // each image is a grid 5x5
    val grid= 5
    // meaning we have 25 regions

    // Since our image is 150 pixels -> 30x30
    // one grid is 30 pixels
    val regionH, regionW = IMG_SIZE / grid

    // 3 features -> mean, std, min
    // 3 colors -> RGB
    val featuresPerRegion = 9 // 3x3

    // 9x25 -> 255 feature
    val stats = new Array[Double](grid * grid * featuresPerRegion)

    val img = pixels.toArray
    var statIdx = 0

    for (row <- 0 until(grid)) {
      for(col <- 0 until(grid)) {
        val region = ArrayBuffer[(Double, Double, Double)]()
        // we manage each region
        for (x <- row * regionH until((row + 1) * regionH)) {
          for (y <- col * regionW until((col + 1) * regionW)) {
            // to find index we go to the right row by skipping all previous pixels ( y * IMG_SIZE )
            // then step by x ( + x )
            // * 3 for RGB
            val idx = (y * IMG_SIZE + x) * 3
            if (idx + 2 < img.length) {
              region += ((img(idx), img(idx + 1), img(idx + 2)))
            }
          }
        }

        // fill in stats for each region
        if (region.nonEmpty) {
          val r = region.map(_._1)
          val g = region.map(_._2)
          val b = region.map(_._3)

          val rMean = r.sum / r.size
          stats(statIdx) = rMean
          stats(statIdx + 1) = math.sqrt(r.map(v => math.pow(v - rMean, 2)).sum / r.size)
          stats(statIdx + 2) = r.min

          val gMean = g.sum / g.size
          stats(statIdx + 3) = gMean
          stats(statIdx + 4) = math.sqrt(g.map(v => math.pow(v - gMean, 2)).sum / g.size)
          stats(statIdx + 5) = g.min

          val bMean = b.sum / b.size
          stats(statIdx + 6) = bMean
          stats(statIdx + 7) = math.sqrt(b.map(v => math.pow(v - bMean, 2)).sum / b.size)
          stats(statIdx + 8) = b.min
        }

        // step by 9
        statIdx += featuresPerRegion
      }
    }

    stats.toSeq
  })

  val combineFeatures: UserDefinedFunction = udf((h: Seq[Double], s: Seq[Double]) => {
    (h ++ s).toArray
  })

  // extracts
  def main(args: Array[String]): Unit = {

    val spark = SparkSession
      .builder()
      .master("local[*]")
      .config("spark.sql.parquet.enableVectorizedReader", "false")
      .appName("FeatureEngineering")
      .getOrCreate()

    import spark.implicits._   // ✅ FIX IMPORTANT POUR $"pixels"

    // mêmes chemins que MS1
    val trainInput = "../data/model_input/train_ready_parquet"
    val testInput  = "../data/model_input/test_ready_parquet"

    val trainOutput = "../data/model_input/train_features_parquet"
    val testOutput  = "../data/model_input/test_features_parquet"

    println(">>> Chargement des données venant du MS1")

    val trainRaw = spark.read.parquet(trainInput)
    val testRaw  = spark.read.parquet(testInput)

    println(s"Train: ${trainRaw.count()}")
    println(s"Test : ${testRaw.count()}")

    println(">>> Extraction des nouvelles features")

    def engineerFeatures(df: DataFrame): DataFrame = {
      df
        .withColumn("hist_features", extractColorHistogram($"features"))
        .withColumn("stat_features", extractRegionStats($"features"))
        .withColumn("features", combineFeatures($"hist_features", $"stat_features"))
        .filter(size($"features") > 0)
        .select("features", "label")
    }

    val trainFeatures = engineerFeatures(trainRaw)
    val testFeatures  = engineerFeatures(testRaw)

    println(">>> Vérification")

    val sample = trainFeatures.first().getAs[Seq[Double]]("features")
    println(s"Nb features = ${sample.length}")   // doit être 417

    println(">>> Sauvegarde parquet")

    trainFeatures.coalesce(1).write.mode(SaveMode.Overwrite).parquet(trainOutput)
    testFeatures.coalesce(1).write.mode(SaveMode.Overwrite).parquet(testOutput)

    println(">>> MS2 terminé")

    spark.stop()
  }

}*/