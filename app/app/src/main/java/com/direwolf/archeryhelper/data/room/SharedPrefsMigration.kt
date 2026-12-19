package com.direwolf.archeryhelper.data.room

import android.content.SharedPreferences
import com.direwolf.archeryhelper.domain.InputMode
import com.direwolf.archeryhelper.domain.Shot
import com.direwolf.archeryhelper.domain.ShotPoint

object SharedPrefsMigration {
    private const val MIGRATION_DONE = "room_migration_v1_done"

    suspend fun migrate(prefs: SharedPreferences, repository: RoomArcheryRepository) {
        if (prefs.getBoolean(MIGRATION_DONE, false)) return
        repository.importLegacyIfEmpty { readLegacy(prefs) }
        prefs.edit().putBoolean(MIGRATION_DONE, true).apply()
    }

    private fun readLegacy(prefs: SharedPreferences): List<DistanceWithSeries> {
        val distances = mutableListOf<DistanceWithSeries>()
        var distanceIndex = 1
        while (prefs.contains("distance_${distanceIndex}")) {
            val distance = DistanceEntity(
                id = distanceIndex.toLong(),
                date = prefs.getString("distance_${distanceIndex}", "") ?: "",
                createdAtMillis = 0L,
                distanceMeters = prefs.getInt("distance_${distanceIndex}_distance", 50),
                inputMode = (if (prefs.getBoolean("distance_${distanceIndex}_manual_input", true)) {
                    InputMode.MANUAL
                } else {
                    InputMode.SCAN
                }).name
            )

            val series = mutableListOf<SeriesWithShots>()
            var seriesIndex = 1
            while (prefs.contains("distance_${distanceIndex}_series_${seriesIndex}_shot_1_result")) {
                val shots = mutableListOf<ShotEntity>()
                var shotIndex = 1
                while (prefs.contains("distance_${distanceIndex}_series_${seriesIndex}_shot_${shotIndex}_result")) {
                    val base = "distance_${distanceIndex}_series_${seriesIndex}_shot_${shotIndex}"
                    val radius = if (prefs.contains("${base}_distance")) prefs.getFloat("${base}_distance", 0f) else null
                    val angle = if (prefs.contains("${base}_angle")) prefs.getFloat("${base}_angle", 0f) else null
                    val point = if (radius != null && angle != null) ShotPoint.fromPolar(radius, angle) else null
                    val shot = Shot(
                            number = shotIndex,
                            result = prefs.getInt("${base}_result", 0),
                            xNorm = point?.xNorm,
                            yNorm = point?.yNorm
                    )
                    shots.add(ShotEntity(
                        seriesId = 0,
                        number = shot.number,
                        result = shot.result,
                        radiusNorm = shot.radiusNorm,
                        angleDeg = shot.angleDeg
                    ))
                    shotIndex++
                }
                series.add(SeriesWithShots(
                    SeriesEntity(distanceId = distanceIndex.toLong(), number = seriesIndex),
                    shots
                ))
                seriesIndex++
            }

            distances.add(DistanceWithSeries(distance, series))
            distanceIndex++
        }

        return distances
    }
}
