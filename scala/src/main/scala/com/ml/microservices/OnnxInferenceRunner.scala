package com.ml.microservices

import java.nio.FloatBuffer

// ─────────────────────────────────────────────────────────────────────────────
// Singleton pour la session ONNX Runtime.
// @transient + lazy : non-sérialisé, recréé une fois par JVM (executor).
// ─────────────────────────────────────────────────────────────────────────────

// ─────────────────────────────────────────────────────────────────────────────
// Singleton ONNX Runtime — non sérialisé, recréé une fois par JVM executor
// ─────────────────────────────────────────────────────────────────────────────
object OnnxInferenceRunner {

  import ai.onnxruntime.{OrtEnvironment, OrtSession, OnnxTensor}

  @transient private lazy val ortEnv: OrtEnvironment =
    OrtEnvironment.getEnvironment()

  @transient private var _session: OrtSession = _
  @transient private var _loadedPath: String  = _

  def predict(modelPath: String, pixels: Seq[Double]): Array[Double] =
    synchronized {
      if (_session == null || _loadedPath != modelPath) {
        _session    = ortEnv.createSession(modelPath, new OrtSession.SessionOptions())
        _loadedPath = modelPath
      }
      val inputName = _session.getInputNames.iterator().next()
      val floatPx   = pixels.map(_.toFloat).toArray
      val shape     = Array(1L, 150L, 150L, 3L)
      val tensor    = OnnxTensor.createTensor(ortEnv, FloatBuffer.wrap(floatPx), shape)
      try {
        val results = _session.run(java.util.Collections.singletonMap(inputName, tensor))
        try {
          val output = results.get(0).getValue.asInstanceOf[Array[Array[Float]]]
          output(0).map(_.toDouble)
        } finally results.close()
      } finally tensor.close()
    }
}
