package mcast.edu.mt.gait_analysis_mobile_app

import android.os.SystemClock
import com.google.firebase.firestore.DocumentReference
import com.google.firebase.firestore.FieldValue
import com.google.firebase.firestore.FirebaseFirestore
import com.google.firebase.firestore.SetOptions

class GaitSessionRepository(
    private val fs: FirebaseFirestore,
    private val sampleRateHz: Int
) {
    private val phoneFlagDoc = fs.collection("flags").document("phone")
    private val pcFlagDoc = fs.collection("flags").document("pc")
    private val sessionsCol = fs.collection("gait_sessions")

    fun pcFlagRef(): DocumentReference = pcFlagDoc

    fun startSession(): String {
        val docRef = sessionsCol.document()
        val id = docRef.id

        val meta = hashMapOf(
            "createdAt" to FieldValue.serverTimestamp(),
            "status" to "armed",
            "sampleRateHz" to sampleRateHz,
            "phone_start_ns" to SystemClock.elapsedRealtimeNanos(),
            "phone_start_wall_ms" to System.currentTimeMillis(),
            "totalSamples" to 0
        )

        docRef.set(meta, SetOptions.merge())
        return id
    }

    fun setPhoneStart(sessionId: String) {
        phoneFlagDoc.set(
            mapOf(
                "phone_start" to true,
                "session_id" to sessionId,
                "phone_start_ns" to SystemClock.elapsedRealtimeNanos(),
                "phone_start_wall_ms" to System.currentTimeMillis()
            ),
            SetOptions.merge()
        )
    }

    fun setPhoneStop() {
        phoneFlagDoc.set(mapOf("phone_start" to false), SetOptions.merge())
    }

    fun clearPhoneSessionId() {
        phoneFlagDoc.set(mapOf("session_id" to FieldValue.delete()), SetOptions.merge())
    }

    fun setStatus(sessionId: String, status: String) {
        sessionsCol.document(sessionId).set(
            mapOf("status" to status),
            SetOptions.merge()
        )
    }

    fun uploadChunk(
        sessionId: String,
        chunkIndex: Int,
        samples: List<HashMap<String, Any>>,
        totalSamples: Int
    ) {
        val chunkDoc = sessionsCol.document(sessionId)
            .collection("chunks")
            .document(chunkIndex.toString().padStart(6, '0'))

        val payload = hashMapOf(
            "index" to chunkIndex,
            "createdAt" to FieldValue.serverTimestamp(),
            "samples" to samples
        )

        chunkDoc.set(payload).addOnSuccessListener {
            sessionsCol.document(sessionId).set(
                mapOf("totalSamples" to totalSamples),
                SetOptions.merge()
            )
        }
    }

    fun finalizeSession(sessionId: String, totalSamples: Int) {
        sessionsCol.document(sessionId).set(
            mapOf(
                "endedAt" to FieldValue.serverTimestamp(),
                "status" to "finished",
                "totalSamples" to totalSamples
            ),
            SetOptions.merge()
        )
    }

    fun setPhoneArmed() {
        phoneFlagDoc.set(
            mapOf(
                "phone_armed" to true
            ),
            SetOptions.merge()
        )
    }

    fun clearPhoneArmed() {
        phoneFlagDoc.set(
            mapOf("phone_armed" to FieldValue.delete()),
            SetOptions.merge()
        )
    }

}
