import org.apache.spark.sql.{SparkSession, SaveMode, DataFrame}
import org.apache.spark.sql.functions._
import org.apache.spark.ml.feature.StringIndexer
import java.awt.image.BufferedImage
import javax.imageio.ImageIO
import java.io.ByteArrayInputStream

object MicroService1 {

  // UDF pour transformer l'image binaire en vecteur de Double (150x150x3) normalisé
  val preprocessImage = udf((content: Array[Byte]) => {
    try {
      val bais = new ByteArrayInputStream(content)
      val originalImage = ImageIO.read(bais)
      val IMG_SIZE = 150

      val resizedImage = new BufferedImage(IMG_SIZE, IMG_SIZE, BufferedImage.TYPE_INT_RGB)
      val g = resizedImage.createGraphics()
      g.drawImage(originalImage, 0, 0, IMG_SIZE, IMG_SIZE, null)
      g.dispose()

      val pixels = new Array[Double](IMG_SIZE * IMG_SIZE * 3)
      var index = 0
      for (y <- 0 until IMG_SIZE) {
        for (x <- 0 until IMG_SIZE) {
          val color = resizedImage.getRGB(x, y)
          pixels(index) = ((color >> 16) & 0xFF) / 255.0     // R
          pixels(index + 1) = ((color >> 8) & 0xFF) / 255.0  // G
          pixels(index + 2) = (color & 0xFF) / 255.0         // B
          index += 3
        }
      }
      pixels
    } catch {
      case _: Exception => Array.empty[Double]
    }
  })

  def main(args: Array[String]): Unit = {
    val spark = SparkSession.builder()
      .appName("IntelImagePreprocess")
      .master("local[*]")
      .getOrCreate()

    import spark.implicits._

    // Configuration des chemins (Windows)
    val trainInput = "file:///C:/datasets/intel_dataset/seg_train"
    val testInput = "file:///C:/datasets/intel_dataset/seg_test"
    val trainOutput = "../data/model_input/train_ready_parquet"
    val testOutput = "../data/model_input/test_ready_parquet"

    println(">>> Phase 1 : Extraction et Prétraitement...")

    val rawTrain = spark.read.format("binaryFile").option("recursiveFileLookup", "true").load(trainInput)
    val rawTest = spark.read.format("binaryFile").option("recursiveFileLookup", "true").load(testInput)

    // Normalisation des chemins et extraction label texte
    def baseProcess(df: DataFrame) = df
      .withColumn("path_norm", regexp_replace($"path", "\\\\", "/"))
      .withColumn("label_txt", element_at(split($"path_norm", "/"), -2))
      .withColumn("features", preprocessImage($"content"))
      .filter(size($"features") > 0)

    val trainProcessed = baseProcess(rawTrain)
    val testProcessed = baseProcess(rawTest)

    println(">>> Phase 2 : Encodage des labels...")

    // Entraînement de l'indexeur sur le train et application sur les deux
    val indexer = new StringIndexer()
      .setInputCol("label_txt")
      .setOutputCol("label")
      .fit(trainProcessed)

    val trainFinal = indexer.transform(trainProcessed).select("features", "label")
    val testFinal = indexer.transform(testProcessed).select("features", "label")

    println(">>> Phase 3 : Écriture des fichiers Parquet...")

    trainFinal.coalesce(1).write.mode(SaveMode.Overwrite).parquet(trainOutput)
    testFinal.coalesce(1).write.mode(SaveMode.Overwrite).parquet(testOutput)

    println(">>> Terminé ! Mapping des labels :")
    indexer.labels.zipWithIndex.foreach { case (name, idx) => println(s"Index $idx : $name") }

    spark.stop()
  }
}