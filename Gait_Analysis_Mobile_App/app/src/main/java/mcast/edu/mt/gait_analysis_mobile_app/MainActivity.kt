package mcast.edu.mt.gait_analysis_mobile_app

import android.app.Activity
import android.os.Bundle
import android.widget.Button
import com.google.firebase.firestore.FirebaseFirestore

class MainActivity : Activity() {

    private val sampleRateHz = 100
    private val flushEvery = 300

    private var isWaitingForPc = false
    private var isLogging = false

    private var sessionId: String? = null
    private var chunkIndex: Int = 0

    private lateinit var toggleBtn: Button
    private lateinit var repo: GaitSessionRepository
    private lateinit var pcMonitor: PcFlagMonitor
    private lateinit var sensorLogger: SensorLogger

    private var countDownTimer: android.os.CountDownTimer? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        toggleBtn = findViewById(R.id.toggleBtn)

        repo = GaitSessionRepository(FirebaseFirestore.getInstance(), sampleRateHz)

        sensorLogger = SensorLogger(
            context = this,
            sampleRateHz = sampleRateHz,
            flushEvery = flushEvery
        ) { samples, totalSamples ->
            val id = sessionId ?: return@SensorLogger
            repo.uploadChunk(
                sessionId = id,
                chunkIndex = chunkIndex,
                samples = samples,
                totalSamples = totalSamples
            )
            chunkIndex += 1
        }

        pcMonitor = PcFlagMonitor(
            pcFlagDoc = repo.pcFlagRef(),
            onPcStarted = {
                if (!isWaitingForPc) return@PcFlagMonitor
                isWaitingForPc = false

                startCountdown()
            },
            onPcStopped = {
                if (!isLogging && countDownTimer == null) return@PcFlagMonitor
                stopRun()
                setUiIdle()
            }
        )

        toggleBtn.setOnClickListener {
            if (isLogging || isWaitingForPc) {
                stopRun()
                setUiIdle()
            } else {
                startRun()
            }
        }

        setUiIdle()
    }

    private fun startCountdown() {
        countDownTimer?.cancel()

        countDownTimer = object : android.os.CountDownTimer(9999, 1000) {
            override fun onTick(millisUntilFinished: Long) {
                val secondsRemaining = (millisUntilFinished / 1000).toInt() + 1

                if (secondsRemaining <= 10) {
                    toggleBtn.text = "Starting in $secondsRemaining..."
                    toggleBtn.setBackgroundColor(resources.getColor(android.R.color.holo_orange_dark))
                }
            }

            override fun onFinish() {
                startLogging()
            }
        }.start()
    }

    private fun startRun() {
        sessionId = null
        chunkIndex = 0

        repo.setPhoneArmed()

        isWaitingForPc = true
        isLogging = false

        setUiWaiting()

        pcMonitor.setMode(PcFlagMonitor.Mode.WAITING)
        pcMonitor.start()
    }

    private fun startLogging() {
        val newSessionId = repo.startSession()
        sessionId = newSessionId
        chunkIndex = 0

        repo.setPhoneStart(newSessionId)

        repo.setStatus(newSessionId, "recording")

        sensorLogger.start()
        isLogging = true

        pcMonitor.setMode(PcFlagMonitor.Mode.LOGGING)
        setUiLogging()
    }

    private fun stopRun() {
        countDownTimer?.cancel()
        countDownTimer = null

        isWaitingForPc = false
        repo.setPhoneStop()

        if (isLogging) {
            sensorLogger.stopAndFlush()
            isLogging = false
        }

        val id = sessionId
        if (id != null) {
            repo.finalizeSession(id, sensorLogger.getTotalSamples())
        }
        repo.clearPhoneSessionId()
        repo.clearPhoneArmed()
        sessionId = null
        chunkIndex = 0
        pcMonitor.setMode(PcFlagMonitor.Mode.IDLE)
        pcMonitor.stop()
    }

    override fun onDestroy() {
        super.onDestroy()
        stopRun()
    }

    private fun setUiIdle() {
        toggleBtn.text = "Start Gait Analysis"
        toggleBtn.setBackgroundColor(resources.getColor(android.R.color.holo_green_light))
    }

    private fun setUiWaiting() {
        toggleBtn.text = "Waiting for PC camera to Start"
        toggleBtn.setBackgroundColor(resources.getColor(android.R.color.holo_orange_light))
    }

    private fun setUiLogging() {
        toggleBtn.text = "Logging"
        toggleBtn.setBackgroundColor(resources.getColor(android.R.color.holo_red_light))
    }
}
