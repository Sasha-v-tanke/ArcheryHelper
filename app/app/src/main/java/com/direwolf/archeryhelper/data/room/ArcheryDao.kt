package com.direwolf.archeryhelper.data.room

import androidx.room.Dao
import androidx.room.Embedded
import androidx.room.Entity
import androidx.room.ForeignKey
import androidx.room.Index
import androidx.room.Insert
import androidx.room.OnConflictStrategy
import androidx.room.PrimaryKey
import androidx.room.Query
import androidx.room.Relation
import androidx.room.Transaction

@Entity(tableName = "distances")
data class DistanceEntity(
    @PrimaryKey val id: Long,
    val date: String,
    val createdAtMillis: Long,
    val distanceMeters: Int,
    val inputMode: String
)

@Entity(
    tableName = "series",
    foreignKeys = [
        ForeignKey(
            entity = DistanceEntity::class,
            parentColumns = ["id"],
            childColumns = ["distanceId"],
            onDelete = ForeignKey.CASCADE
        )
    ],
    indices = [Index("distanceId")]
)
data class SeriesEntity(
    @PrimaryKey(autoGenerate = true) val id: Long = 0,
    val distanceId: Long,
    val number: Int
)

@Entity(
    tableName = "shots",
    foreignKeys = [
        ForeignKey(
            entity = SeriesEntity::class,
            parentColumns = ["id"],
            childColumns = ["seriesId"],
            onDelete = ForeignKey.CASCADE
        )
    ],
    indices = [Index("seriesId")]
)
data class ShotEntity(
    @PrimaryKey(autoGenerate = true) val id: Long = 0,
    val seriesId: Long,
    val number: Int,
    val result: Int,
    val radiusNorm: Float?,
    val angleDeg: Float?
)

data class SeriesWithShots(
    @Embedded val series: SeriesEntity,
    @Relation(
        parentColumn = "id",
        entityColumn = "seriesId"
    )
    val shots: List<ShotEntity>
)

data class DistanceWithSeries(
    @Embedded val distance: DistanceEntity,
    @Relation(
        entity = SeriesEntity::class,
        parentColumn = "id",
        entityColumn = "distanceId"
    )
    val series: List<SeriesWithShots>
)

@Dao
interface ArcheryDao {
    @Insert(onConflict = OnConflictStrategy.REPLACE)
    suspend fun insertDistance(entity: DistanceEntity): Long

    @Query("SELECT MAX(id) FROM distances")
    suspend fun maxDistanceId(): Long?

    @Insert(onConflict = OnConflictStrategy.ABORT)
    suspend fun insertNewDistance(entity: DistanceEntity): Long

    @Transaction
    suspend fun createDistance(date: String, createdAtMillis: Long, distanceMeters: Int, inputMode: String): Long {
        val maxId = maxDistanceId() ?: 0L
        check(maxId < Int.MAX_VALUE.toLong()) { "Distance ID exhausted" }
        val id = maxId.coerceAtLeast(0L) + 1L
        return insertNewDistance(DistanceEntity(id, date, createdAtMillis, distanceMeters, inputMode))
    }

    @Insert
    suspend fun insertSeries(entity: SeriesEntity): Long

    @Insert
    suspend fun insertShots(entities: List<ShotEntity>)

    @Transaction
    suspend fun insertSeriesWithShots(series: SeriesEntity, shots: List<ShotEntity>): Long {
        val seriesId = insertSeries(series)
        insertShots(shots.map { it.copy(seriesId = seriesId) })
        return seriesId
    }

    /**
     * Calls [readLegacy] only if Room is empty, with the check inside the transaction.
     * Imports the entire hierarchy atomically; exceptions propagate and roll back the transaction.
     */
    @Transaction
    suspend fun importLegacyIfEmpty(readLegacy: () -> List<DistanceWithSeries>) {
        if (maxDistanceId() != null) return
        for (distance in readLegacy()) {
            insertNewDistance(distance.distance)
            for (series in distance.series) {
                insertSeriesWithShots(series.series, series.shots)
            }
        }
    }

    @Query("UPDATE distances SET distanceMeters = :distanceMeters WHERE id = :distanceId")
    suspend fun updateDistanceMeters(distanceId: Long, distanceMeters: Int)

    @Transaction
    @Query("SELECT * FROM distances WHERE id = :distanceId")
    suspend fun getDistance(distanceId: Long): DistanceWithSeries?

    @Transaction
    @Query("SELECT * FROM distances ORDER BY id DESC LIMIT 1")
    suspend fun getLastDistance(): DistanceWithSeries?

    @Transaction
    @Query("SELECT * FROM distances ORDER BY id ASC")
    suspend fun getAllDistances(): List<DistanceWithSeries>

    @Query("DELETE FROM distances")
    suspend fun clearDistances()
}
