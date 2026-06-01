package mcast.edu.mt.gait_analysis_mobile_app

import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import mcast.edu.mt.gait_analysis_mobile_app.model.GaitSample

class SensorLogger(
    context: Context,
    private val sampleRateHz: Int,
    private val flushEvery: Int,
    private val onFlushChunk: (samples: List<HashMap<String, Any>>, totalSamples: Int) -> Unit
) : SensorEventListener {

    private val sensorManager = context.getSystemService(Context.SENSOR_SERVICE) as SensorManager
    private val accel: Sensor? = sensorManager.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)
    private val gyro: Sensor? = sensorManager.getDefaultSensor(Sensor.TYPE_GYROSCOPE)
    private val magnet: Sensor? = sensorManager.getDefaultSensor(Sensor.TYPE_MAGNETIC_FIELD)

    private val samplingPeriodUs: Int get() = (1_000_000L / sampleRateHz).toInt()

    private var isLogging: Boolean = false
    private var totalSamples: Int = 0

    private val buffer = ArrayList<HashMap<String, Any>>(800)

    fun start() {
        if (isLogging) return
        isLogging = true
        totalSamples = 0
        buffer.clear()

        accel?.also { sensorManager.registerListener(this, it, samplingPeriodUs) }
        gyro?.also { sensorManager.registerListener(this, it, samplingPeriodUs) }
        magnet?.also { sensorManager.registerListener(this, it, samplingPeriodUs) }
    }

    fun stopAndFlush() {
        if (!isLogging) return
        sensorManager.unregisterListener(this)
        isLogging = false
        flush(force = true)
    }

    fun getTotalSamples(): Int = totalSamples

    private fun flush(force: Boolean) {
        if (!force && buffer.size < flushEvery) return
        if (buffer.isEmpty()) return

        val toUpload = ArrayList<HashMap<String, Any>>(buffer)
        buffer.clear()

        onFlushChunk(toUpload, totalSamples)
    }

    override fun onSensorChanged(event: SensorEvent) {
        if (!isLogging) return

        val monotonicNs = event.timestamp
        val wallMs = System.currentTimeMillis()

        val sensorName = when (event.sensor.type) {
            Sensor.TYPE_ACCELEROMETER -> "ACCEL"
            Sensor.TYPE_GYROSCOPE -> "GYRO"
            Sensor.TYPE_MAGNETIC_FIELD -> "MAGNET"
            else -> "OTHER"
        }

        val x = event.values.getOrNull(0) ?: 0f
        val y = event.values.getOrNull(1) ?: 0f
        val z = event.values.getOrNull(2) ?: 0f

        val sample = GaitSample(
            wall_time_ms = wallMs,
            monotonic_ns = monotonicNs,
            sensor = sensorName,
            x = x.toDouble(),
            y = y.toDouble(),
            z = z.toDouble(),
            accuracy = event.accuracy
        )

        buffer.add(sample.toMap())
        totalSamples += 1

        if (buffer.size >= flushEvery) {
            flush(force = false)
        }
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) = Unit
}
