package mcast.edu.mt.gait_analysis_mobile_app.model

data class GaitSample(
    val wall_time_ms: Long,
    val monotonic_ns: Long,
    val sensor: String,
    val x: Double,
    val y: Double,
    val z: Double,
    val accuracy: Int
) {
    fun toMap(): HashMap<String, Any> = hashMapOf(
        "wall_time_ms" to wall_time_ms,
        "monotonic_ns" to monotonic_ns,
        "sensor" to sensor,
        "x" to x,
        "y" to y,
        "z" to z,
        "accuracy" to accuracy
    )
}
