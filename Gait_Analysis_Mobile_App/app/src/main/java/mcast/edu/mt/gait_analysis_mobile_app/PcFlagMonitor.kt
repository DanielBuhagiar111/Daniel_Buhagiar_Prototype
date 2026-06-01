package mcast.edu.mt.gait_analysis_mobile_app

import com.google.firebase.firestore.DocumentReference
import com.google.firebase.firestore.ListenerRegistration
import com.google.firebase.firestore.MetadataChanges

class PcFlagMonitor(
    private val pcFlagDoc: DocumentReference,
    private val onPcStarted: () -> Unit,
    private val onPcStopped: () -> Unit
) {
    enum class Mode { IDLE, WAITING, LOGGING }

    private var listener: ListenerRegistration? = null
    private var lastPcStart: Boolean? = null
    private var mode: Mode = Mode.IDLE

    fun setMode(newMode: Mode) {
        mode = newMode
    }

    fun start() {
        stop()
        lastPcStart = null

        listener = pcFlagDoc.addSnapshotListener(MetadataChanges.INCLUDE) { snap, err ->
            if (err != null) {
                android.util.Log.e("PcFlagMonitor", "pc flag listen failed", err)
                return@addSnapshotListener
            }
            if (snap == null) {
                android.util.Log.w("PcFlagMonitor", "pc flag snapshot null")
                return@addSnapshotListener
            }

            android.util.Log.d("PcFlagMonitor", "pc flag data=${snap.data} fromCache=${snap.metadata.isFromCache}")

            if (snap.metadata.isFromCache) return@addSnapshotListener

            val pcStart = snap.getBoolean("pc_start") ?: false

            if (lastPcStart == null) {
                lastPcStart = pcStart

                if (mode == Mode.WAITING && pcStart) {
                    onPcStarted()
                }

                return@addSnapshotListener
            }


            when (mode) {
                Mode.WAITING -> {
                    if (lastPcStart == false && pcStart) {
                        onPcStarted()
                    }
                }
                Mode.LOGGING -> {
                    if (!pcStart) {
                        onPcStopped()
                    }
                }
                else -> Unit
            }

            lastPcStart = pcStart
        }
    }

    fun stop() {
        listener?.remove()
        listener = null
        lastPcStart = null
    }
}
