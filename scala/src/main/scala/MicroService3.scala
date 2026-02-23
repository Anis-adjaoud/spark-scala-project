import org.apache.spark.sql.{SparkSession, SaveMode, DataFrame}
import org.apache.spark.sql.functions._
import java.awt.image.BufferedImage
import java.awt.geom.AffineTransform

object MicroService3 {

  val IMG_SIZE = 150

  // UDF pour appliquer des transformations aléatoires
  val augmentImage = udf((pixels: Seq[Double], transformType: Int) => {
    try {
      val img = new BufferedImage(IMG_SIZE, IMG_SIZE, BufferedImage.TYPE_INT_RGB)
      var idx = 0
      for (y <- 0 until IMG_SIZE; x <- 0 until IMG_SIZE) {
        val r = (pixels(idx) * 255).toInt
        val g = (pixels(idx + 1) * 255).toInt
        val b = (pixels(idx + 2) * 255).toInt
        val rgb = (r << 16) | (g << 8) | b
        img.setRGB(x, y, rgb)
        idx += 3
      }

      val transformed = transformType match {
        case 0 => flipHorizontal(img)
        case 1 => rotate(img, 15)
        case 2 => rotate(img, -15)
        case 3 => adjustBrightness(img, 1.2)
        case 4 => adjustBrightness(img, 0.8)
        case _ => img
      }

      val result = new Array[Double](IMG_SIZE * IMG_SIZE * 3)
      idx = 0
      for (y <- 0 until IMG_SIZE; x <- 0 until IMG_SIZE) {
        val color = transformed.getRGB(x, y)
        result(idx) = ((color >> 16) & 0xFF) / 255.0
        result(idx + 1) = ((color >> 8) & 0xFF) / 255.0
        result(idx + 2) = (color & 0xFF) / 255.0
        idx += 3
      }
      result
    } catch {
      case _: Exception => pixels.toArray
    }
  })

  def flipHorizontal(img: BufferedImage): BufferedImage = {
    val flipped = new BufferedImage(IMG_SIZE, IMG_SIZE, BufferedImage.TYPE_INT_RGB)
    val g = flipped.createGraphics()
    val tx = AffineTransform.getScaleInstance(-1, 1)
    tx.translate(-IMG_SIZE, 0)
    g.drawImage(img, tx, null)
    g.dispose()
    flipped
  }

  def rotate(img: BufferedImage, degrees: Double): BufferedImage = {
    val rotated = new BufferedImage(IMG_SIZE, IMG_SIZE, BufferedImage.TYPE_INT_RGB)
    val g = rotated.createGraphics()
    val tx = AffineTransform.getRotateInstance(
      Math.toRadians(degrees),
      IMG_SIZE / 2.0,
      IMG_SIZE / 2.0
    )
    g.drawImage(img, tx, null)
    g.dispose()
    rotated
  }

  def adjustBrightness(img: BufferedImage, factor: Double): BufferedImage = {
    val adjusted = new BufferedImage(IMG_SIZE, IMG_SIZE, BufferedImage.TYPE_INT_RGB)
    for (y <- 0 until IMG_SIZE; x <- 0 until IMG_SIZE) {
      val color = img.getRGB(x, y)
      val r = Math.min(255, (((color >> 16) & 0xFF) * factor).toInt)
      val g = Math.min(255, (((color >> 8) & 0xFF) * factor).toInt)
      val b = Math.min(255, ((color & 0xFF) * factor).toInt)
      adjusted.setRGB(x, y, (r << 16) | (g << 8) | b)
    }
    adjusted
  }

  def main(args: Array[String]): Unit = {
    val spark = SparkSession.builder()
      .appName("DataAugmentation")
      .master("local[*]")
      .config("spark.driver.memory", "8g")  // ← ENCORE + DE MÉMOIRE
      .config("spark.executor.memory", "8g")
      .config("spark.sql.parquet.enableVectorizedReader", "false")  // ← DÉSACTIVER VECTORISATION
      .config("spark.sql.files.maxPartitionBytes", "16777216")  // ← 16MB seulement
      .config("spark.default.parallelism", "40")  // ← + de parallélisme
      .getOrCreate()

    import spark.implicits._

    val trainInput = "../data/model_input/train_ready_parquet"
    val trainAugmentedOutput = "../data/model_input/train_augmented_parquet"

    println(">>> Chargement des données d'entraînement...")
    val trainData = spark.read.parquet(trainInput)
      .repartition(20)  // ← DÉCOUPER EN + DE PARTITIONS

    println(">>> Génération par transformation (pour économiser mémoire)...")

    // TRAITER 1 TRANSFORMATION À LA FOIS au lieu de tout en mémoire
    for (transformType <- 0 to 4) {
      println(s">>> Transformation $transformType...")
      val augmented = trainData
        .withColumn("features", augmentImage($"features", lit(transformType)))

      val outputMode = if (transformType == 0) SaveMode.Overwrite else SaveMode.Append
      augmented
        .repartition(10)  // ← ÉCRIRE EN PETITS FICHIERS
        .write
        .mode(outputMode)
        .parquet(trainAugmentedOutput)
    }

    // Ajouter les données originales
    println(">>> Ajout des données originales...")
    trainData
      .write
      .mode(SaveMode.Append)
      .parquet(trainAugmentedOutput)

    println(">>> ✅ Terminé !")
    spark.stop()
  }
}