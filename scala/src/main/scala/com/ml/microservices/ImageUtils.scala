package com.ml.microservices // Déclaration du package pour organiser le code

import org.apache.spark.sql.{DataFrame, SparkSession} // Importation des structures de données Spark SQL
import org.apache.spark.sql.functions._ // Importation des fonctions Spark (count, udf, etc.)
import org.slf4j.LoggerFactory // Pour la journalisation des événements (logs)
import java.awt.image.BufferedImage // Classe Java pour manipuler les images en mémoire
import javax.imageio.ImageIO // Pour lire et écrire des fichiers images
import java.io.ByteArrayInputStream // Pour transformer des tableaux d'octets en flux de données

object ImageUtils { // Objet singleton contenant des méthodes utilitaires
  private val logger = LoggerFactory.getLogger(this.getClass.getName) // Initialisation du logger

  // Définition d'une UDF (User Defined Function) pour transformer une image binaire en tableau de pixels
  private val preprocessImage = udf((content: Array[Byte]) => {
    try {
      val bais = new ByteArrayInputStream(content) // Création d'un flux à partir du contenu binaire
      val originalImage = ImageIO.read(bais) // Lecture de l'image
      val IMG_SIZE = 150 // Taille de redimensionnement cible (150x150 pixels)

      // Création d'une nouvelle image vide au format RGB
      val resizedImage = new BufferedImage(IMG_SIZE, IMG_SIZE, BufferedImage.TYPE_INT_RGB)
      val g = resizedImage.createGraphics() // Récupération de l'objet graphique pour dessiner
      g.drawImage(originalImage, 0, 0, IMG_SIZE, IMG_SIZE, null) // Redimensionnement de l'image
      g.dispose() // Libération des ressources graphiques

      val pixels = new Array[Double](IMG_SIZE * IMG_SIZE * 3) // Tableau pour stocker R, G, B de chaque pixel
      var index = 0 // Index pour remplir le tableau
      for (y <- 0 until IMG_SIZE) { // Boucle sur la hauteur
        for (x <- 0 until IMG_SIZE) { // Boucle sur la largeur
          val color = resizedImage.getRGB(x, y) // Récupération de la couleur du pixel (entier ARGB)
          pixels(index) = ((color >> 16) & 0xFF) / 255.0 // Extraction du canal Rouge et normalisation [0,1]
          pixels(index + 1) = ((color >> 8) & 0xFF) / 255.0 // Extraction du canal Vert et normalisation
          pixels(index + 2) = (color & 0xFF) / 255.0 // Extraction du canal Bleu et normalisation
          index += 3 // Passage au pixel suivant (chaque pixel occupe 3 cases)
        }
      }
      pixels // Retourne le vecteur de pixels normalisés
    } catch {
      case e: Exception => // En cas d'erreur de lecture ou de traitement
        logger.warn(s"=== Error image traitement : $e ===") // Log de l'avertissement
        Array.empty[Double] // Retourne un tableau vide pour éviter de bloquer Spark
    }
  })

  // Fonction pour afficher des statistiques sur la répartition des classes
  def showStats(df: DataFrame, message: String): Unit = {
    logger.info(s"=== Statistiques : $message ===")
    val stats = df.groupBy("label_txt") // Groupement par nom de classe
      .agg(count("*").as("nb_images")) // Comptage du nombre d'images par classe
      .orderBy(desc("nb_images")) // Tri par volume décroissant

    stats.show() // Affichage du tableau dans la console
    logger.info(s"Total : ${df.count()} images.") // Affichage du total global
  }

  // Pipeline de traitement de base pour transformer les fichiers bruts en Dataframe prêt pour le ML
  def baseProcess(df: DataFrame)(implicit spark: SparkSession): DataFrame = {
    import spark.implicits._ // Importation pour utiliser la notation $"nom_colonne"
    df.withColumn("path_norm", regexp_replace($"path", "\\\\", "/")) // Harmonisation des séparateurs de chemin
      .withColumn("label_txt", element_at(split($"path_norm", "/"), -2)) // Extraction du label (nom du dossier parent)
      .withColumn("features", preprocessImage($"content")) // Application de l'UDF de pixellisation
      .filter(size($"features") > 0) // Suppression des lignes dont le traitement a échoué
  }
}
