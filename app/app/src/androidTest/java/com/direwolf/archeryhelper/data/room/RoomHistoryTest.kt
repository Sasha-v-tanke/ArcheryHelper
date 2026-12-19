package com.direwolf.archeryhelper.data.room

import android.content.Context
import android.database.sqlite.SQLiteConstraintException
import android.database.sqlite.SQLiteDatabase
import androidx.room.Room
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.recyclerview.widget.LinearLayoutManager
import androidx.recyclerview.widget.RecyclerView
import androidx.test.platform.app.InstrumentationRegistry
import com.direwolf.archeryhelper.domain.InputMode
import com.direwolf.archeryhelper.domain.Shot
import com.direwolf.archeryhelper.widgets.DistancesListAdapter
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.runBlocking
import org.json.JSONObject
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class RoomHistoryTest {
    private val instrumentation = InstrumentationRegistry.getInstrumentation()
    private val context = instrumentation.targetContext
    private val prefs = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)

    @Before
    fun setUp() {
        context.deleteDatabase(DATABASE_NAME)
        assertTrue(prefs.edit().clear().commit())
    }

    @After
    fun tearDown() {
        context.deleteDatabase(DATABASE_NAME)
        assertTrue(prefs.edit().clear().commit())
    }

    @Test
    fun schemaV1HistorySurvivesReopen() = runBlocking {
        createV1Fixture()

        withDatabase { database ->
            assertFixture(database)
        }

        withDatabase { database ->
            assertFixture(database)
        }

        assertConcurrentDistanceCreation()
    }

    private suspend fun assertConcurrentDistanceCreation() {
        val created = mutableMapOf<Long, Int>()
        withDatabase { database ->
            val start = CompletableDeferred<Unit>()
            val results = coroutineScope {
                val tasks = (1..24).map { index ->
                    async(Dispatchers.Default) {
                        val repository = RoomArcheryRepository(database.archeryDao())
                        start.await()
                        repository.createDistance(InputMode.MANUAL, 20 + index) to (20 + index)
                    }
                }
                start.complete(Unit)
                tasks.awaitAll()
            }
            assertEquals((10L..33L).toList(), results.map { it.first }.sorted())
            created.putAll(results)
            assertEquals(24, created.size)
        }

        withDatabase { database ->
            val actual = snapshot(database)
            assertEquals(expectedFixture, actual.filter { it.distance.id in listOf(3L, 9L) })
            assertEquals(26, actual.size)
            val repository = RoomArcheryRepository(database.archeryDao())
            for ((id, meters) in created) {
                val row = actual.single { it.distance.id == id }
                assertEquals(meters, row.distance.distanceMeters)
                assertEquals("MANUAL", row.distance.inputMode)
                assertTrue(row.series.isEmpty())
                val distance = requireNotNull(repository.getDistance(id))
                assertEquals(id.toInt(), distance.number)
                assertEquals(meters, distance.distance)
                assertEquals(InputMode.MANUAL, distance.inputMode)
                assertTrue(distance.series.isEmpty())
            }
        }
    }

    @Test
    fun sparseDistanceListDisplaysAndNavigatesById() = runBlocking {
        withDatabase { database ->
            val repository = RoomArcheryRepository(database.archeryDao())
            val adapter = DistancesListAdapter(repository.getAllDistances()) { fail("Empty list must not navigate") }
            assertEquals(0, adapter.itemCount)
        }

        createV1Fixture()
        withDatabase { database ->
            val repository = RoomArcheryRepository(database.archeryDao())
            val distances = repository.getAllDistances()
            assertEquals(listOf(3, 9), distances.map { it.number })
            val clickedIds = mutableListOf<Int>()
            val adapter = DistancesListAdapter(distances) { clickedIds.add(it) }
            val parent = RecyclerView(context).apply {
                layoutManager = LinearLayoutManager(context)
            }
            assertEquals(2, adapter.itemCount)
            for (position in 0 until adapter.itemCount) {
                val holder = adapter.onCreateViewHolder(parent, 0)
                adapter.onBindViewHolder(holder, position)
                assertEquals("#${distances[position].number}", holder.tvIndex.text.toString())
                holder.itemView.performClick()
                val opened = repository.getDistance(clickedIds.last().toLong())
                assertNotNull(opened)
                assertEquals(distances[position], opened)
            }
            assertEquals(listOf(3, 9), clickedIds)
        }

        withDatabase { database ->
            val repository = RoomArcheryRepository(database.archeryDao())
            assertEquals(10L, repository.createDistance(InputMode.MANUAL, 25))
        }

        withDatabase { database ->
            val repository = RoomArcheryRepository(database.archeryDao())
            val distances = repository.getAllDistances()
            assertEquals(listOf(3, 9, 10), distances.map { it.number })
            assertEquals(18, repository.getDistance(3)?.distance)
            assertEquals(50, repository.getDistance(9)?.distance)
            assertEquals(25, repository.getDistance(10)?.distance)
            val clickedIds = mutableListOf<Int>()
            val adapter = DistancesListAdapter(distances) { clickedIds.add(it) }
            val parent = RecyclerView(context).apply {
                layoutManager = LinearLayoutManager(context)
            }
            assertEquals(3, adapter.itemCount)
            for (position in 0 until adapter.itemCount) {
                val holder = adapter.onCreateViewHolder(parent, 0)
                adapter.onBindViewHolder(holder, position)
                holder.itemView.performClick()
            }
            assertEquals(listOf(3, 9, 10), clickedIds)
        }
    }

    @Test
    fun sharedPrefsImportSurvivesReopenAndDoesNotDuplicate() = runBlocking {
        assertTrue(
            prefs.edit()
                .putString("distance_1", "01.01.24 - 12:00")
                .putInt("distance_1_distance", 18)
                .putBoolean("distance_1_manual_input", false)
                .putInt("distance_1_series_1_shot_1_result", 11)
                .putFloat("distance_1_series_1_shot_1_distance", 0.5f)
                .putFloat("distance_1_series_1_shot_1_angle", 0f)
                .putInt("distance_1_series_1_shot_2_result", 7)
                .putInt("distance_1_series_2_shot_1_result", 0)
                .putFloat("distance_1_series_2_shot_1_distance", 0.75f)
                .putString("distance_2", "02.01.24 - 13:00")
                .putInt("distance_2_series_1_shot_1_result", 10)
                .commit()
        )

        val expected = listOf(
            DistanceWithSeries(
                DistanceEntity(1, "01.01.24 - 12:00", 0, 18, "SCAN"),
                listOf(
                    SeriesWithShots(
                        SeriesEntity(1, 1, 1),
                        listOf(
                            ShotEntity(1, 1, 1, 11, 0.5f, 0f),
                            ShotEntity(2, 1, 2, 7, null, null)
                        )
                    ),
                    SeriesWithShots(
                        SeriesEntity(2, 1, 2),
                        listOf(ShotEntity(3, 2, 1, 0, null, null))
                    )
                )
            ),
            DistanceWithSeries(
                DistanceEntity(2, "02.01.24 - 13:00", 0, 50, "MANUAL"),
                listOf(
                    SeriesWithShots(
                        SeriesEntity(3, 2, 1),
                        listOf(ShotEntity(4, 3, 1, 10, null, null))
                    )
                )
            )
        )

        withDatabase { database ->
            val repository = RoomArcheryRepository(database.archeryDao())
            SharedPrefsMigration.migrate(prefs, repository)
            assertEquals(expected, snapshot(database))
            assertTrue(prefs.getBoolean(MIGRATION_DONE, false))
            assertEquals(11, prefs.getInt("distance_1_series_1_shot_1_result", -1))
        }

        withDatabase { database ->
            val repository = RoomArcheryRepository(database.archeryDao())
            assertEquals(expected, snapshot(database))
            SharedPrefsMigration.migrate(prefs, repository)
            assertEquals(expected, snapshot(database))

            // Existing Room history must also win when the migration marker is missing.
            assertTrue(prefs.edit().remove(MIGRATION_DONE).commit())
            SharedPrefsMigration.migrate(prefs, repository)
            assertEquals(expected, snapshot(database))
            assertTrue(prefs.getBoolean(MIGRATION_DONE, false))

            val distances = repository.getAllDistances()
            assertEquals(listOf(1, 2), distances.map { it.number })
            assertEquals(InputMode.SCAN, distances[0].inputMode)
            assertEquals(listOf(1, 2), distances[0].series.map { it.number })
            assertEquals(
                listOf(Shot(1, 11, 0.5f, 0f), Shot(2, 7)),
                distances[0].series[0].shots
            )
            assertEquals(listOf(Shot(1, 0)), distances[0].series[1].shots)
        }
    }

    @Test
    fun failedShotBatchLeavesNoPartialRowsAfterReopen() = runBlocking {
        createV1Fixture()

        withDatabase { database ->
            val dao = database.archeryDao()
            try {
                dao.insertShots(
                    listOf(
                        ShotEntity(999, 42, 3, 8, 0.25f, 0f),
                        ShotEntity(101, 42, 4, 6, null, null)
                    )
                )
                fail("Duplicate shot primary key must abort the batch")
            } catch (expected: SQLiteConstraintException) {
                // The first insert must be rolled back when the second violates the primary key.
                assertEquals(expectedFixture, snapshot(database))
            }
        }

        withDatabase { database ->
            assertFixture(database)
        }
    }

    @Test
    fun failedRepositorySeriesLeavesHistoryUnchanged() = runBlocking {
        createV1Fixture()
        val shots = listOf(Shot(1, 8, 0.25f, 0f), Shot(2, 7))

        withDatabase { database ->
            assertFixture(database)
            database.openHelper.writableDatabase.execSQL(
                """
                CREATE TRIGGER reject_second_shot BEFORE INSERT ON shots
                WHEN NEW.number = 2 AND EXISTS (
                    SELECT 1 FROM shots WHERE seriesId = NEW.seriesId AND number = 1
                )
                BEGIN SELECT RAISE(ABORT, 'synthetic second shot failure'); END
                """.trimIndent()
            )
            val repository = RoomArcheryRepository(database.archeryDao())
            try {
                repository.addSeries(3, 3, shots)
                fail("Second shot must fail")
            } catch (expected: SQLiteConstraintException) {
                assertTrue(expected.message.orEmpty().contains("synthetic second shot failure"))
            }
        }

        withDatabase { database ->
            assertEquals("Partial series persisted after failed addSeries", expectedFixture, snapshot(database))
            assertFixture(database)
            database.openHelper.writableDatabase.execSQL("DROP TRIGGER reject_second_shot")
            val repository = RoomArcheryRepository(database.archeryDao())
            val id = repository.addSeries(3, 3, shots)
            val actual = snapshot(database)
            val added = actual.first().series.single { it.series.id == id }
            assertEquals(SeriesEntity(id, 3, 3), added.series)
            assertEquals(listOf(1, 2), added.shots.map { it.number })
            assertEquals(listOf(8, 7), added.shots.map { it.result })
            assertEquals(listOf(0.25f, null), added.shots.map { it.radiusNorm })
            assertEquals(listOf(0f, null), added.shots.map { it.angleDeg })
            assertTrue(added.shots.all { it.seriesId == id })
            assertEquals(expectedFixture, actual.map { distance ->
                distance.copy(series = distance.series.filterNot { it.series.id == id })
            })
            assertEquals(shots, repository.getDistance(3)?.series?.single { it.number == 3 }?.shots)
        }
    }

    @Test
    fun failedLegacyImportRollsBackAndCanRetry() = runBlocking {
        assertTrue(
            prefs.edit()
                .putString("distance_1", "legacy one")
                .putInt("distance_1_series_1_shot_1_result", 11)
                .putString("distance_2", "legacy two")
                .putInt("distance_2_series_1_shot_1_result", 7)
                .commit()
        )
        val originalPrefs = prefs.all.toMap()
        val expected = listOf(
            DistanceWithSeries(
                DistanceEntity(1, "legacy one", 0, 50, "MANUAL"),
                listOf(
                    SeriesWithShots(
                        SeriesEntity(1, 1, 1),
                        listOf(ShotEntity(1, 1, 1, 11, null, null))
                    )
                )
            ),
            DistanceWithSeries(
                DistanceEntity(2, "legacy two", 0, 50, "MANUAL"),
                listOf(
                    SeriesWithShots(
                        SeriesEntity(2, 2, 1),
                        listOf(ShotEntity(2, 2, 1, 7, null, null))
                    )
                )
            )
        )

        withDatabase { database ->
            database.openHelper.writableDatabase.execSQL(
                """
                CREATE TRIGGER reject_second_distance BEFORE INSERT ON distances
                WHEN NEW.id = 2 AND EXISTS (SELECT 1 FROM shots)
                BEGIN SELECT RAISE(ABORT, 'synthetic legacy import failure'); END
                """.trimIndent()
            )
            try {
                SharedPrefsMigration.migrate(prefs, RoomArcheryRepository(database.archeryDao()))
                fail("Second legacy distance must fail")
            } catch (expected: SQLiteConstraintException) {
                assertTrue(expected.message.orEmpty().contains("synthetic legacy import failure"))
            }
            assertEquals(originalPrefs, prefs.all)
            assertTrue(!prefs.getBoolean(MIGRATION_DONE, false))
        }

        withDatabase { database ->
            assertEquals(
                "Partial legacy import persisted",
                emptyList<DistanceWithSeries>(),
                snapshot(database)
            )
            assertEquals(originalPrefs, prefs.all)
            assertTrue(!prefs.getBoolean(MIGRATION_DONE, false))
            database.openHelper.writableDatabase.execSQL("DROP TRIGGER reject_second_distance")
            SharedPrefsMigration.migrate(prefs, RoomArcheryRepository(database.archeryDao()))
            assertEquals(expected, snapshot(database))
            assertEquals(originalPrefs + (MIGRATION_DONE to true), prefs.all)
        }

        withDatabase { database ->
            assertEquals(expected, snapshot(database))
            val repository = RoomArcheryRepository(database.archeryDao())
            assertTrue(prefs.edit().remove(MIGRATION_DONE).commit())
            SharedPrefsMigration.migrate(prefs, repository)
            SharedPrefsMigration.migrate(prefs, repository)
            assertEquals(expected, snapshot(database))
            assertEquals(originalPrefs + (MIGRATION_DONE to true), prefs.all)
        }

        assertTrue(context.deleteDatabase(DATABASE_NAME))
        createV1Fixture()
        assertTrue(prefs.edit().remove(MIGRATION_DONE).commit())
        withDatabase { database ->
            SharedPrefsMigration.migrate(prefs, RoomArcheryRepository(database.archeryDao()))
            assertFixture(database)
            assertEquals(originalPrefs + (MIGRATION_DONE to true), prefs.all)
        }
        withDatabase { database ->
            assertFixture(database)
        }
    }

    private suspend fun withDatabase(block: suspend (ArcheryDatabase) -> Unit) {
        val database = Room.databaseBuilder(context, ArcheryDatabase::class.java, DATABASE_NAME).build()
        try {
            block(database)
        } finally {
            database.close()
        }
    }

    private fun createV1Fixture() {
        val schema = instrumentation.context.assets
            .open("com.direwolf.archeryhelper.data.room.ArcheryDatabase/1.json")
            .bufferedReader().use { JSONObject(it.readText()).getJSONObject("database") }
        val file = context.getDatabasePath(DATABASE_NAME)
        file.parentFile?.mkdirs()

        // Build a historical file from the committed v1 schema, not the current Room generator.
        SQLiteDatabase.openOrCreateDatabase(file, null).use { database ->
            database.setForeignKeyConstraintsEnabled(true)
            database.beginTransaction()
            try {
                val entities = schema.getJSONArray("entities")
                for (index in 0 until entities.length()) {
                    val entity = entities.getJSONObject(index)
                    val table = entity.getString("tableName")
                    database.execSQL(entity.getString("createSql").replace("\${TABLE_NAME}", table))
                    val indices = entity.optJSONArray("indices")
                    if (indices != null) {
                        for (indexPosition in 0 until indices.length()) {
                            database.execSQL(
                                indices.getJSONObject(indexPosition).getString("createSql")
                                    .replace("\${TABLE_NAME}", table)
                            )
                        }
                    }
                }
                val setup = schema.getJSONArray("setupQueries")
                for (index in 0 until setup.length()) {
                    database.execSQL(setup.getString(index))
                }
                val fixture = instrumentation.context.assets.open("room_history_v1.sql")
                    .bufferedReader().use { it.readText() }
                fixture.split(';').map { it.trim() }.filter { it.isNotEmpty() }
                    .forEach { database.execSQL(it) }
                assertEquals(1, schema.getInt("version"))
                database.version = 1
                database.setTransactionSuccessful()
            } finally {
                database.endTransaction()
            }
        }
    }

    private suspend fun snapshot(database: ArcheryDatabase): List<DistanceWithSeries> {
        // Room @Relation does not guarantee child order. Compare rows by ID; domain order separately.
        return database.archeryDao().getAllDistances().map { distance ->
            distance.copy(
                series = distance.series.sortedBy { it.series.id }.map { series ->
                    series.copy(shots = series.shots.sortedBy { it.id })
                }
            )
        }
    }

    private suspend fun assertFixture(database: ArcheryDatabase) {
        assertEquals(expectedFixture, snapshot(database))

        val repository = RoomArcheryRepository(database.archeryDao())
        val distances = repository.getAllDistances()
        assertEquals(listOf(3, 9), distances.map { it.number })
        assertEquals(distances.last(), repository.getLastDistance())
        assertEquals(distances.first(), repository.getDistance(3))
        assertNull(repository.getDistance(99))
        val first = distances.first()
        assertEquals("03.01.24 - 12:00", first.date)
        assertEquals(1704283200000L, first.createdAtMillis)
        assertEquals(18, first.distance)
        assertEquals(InputMode.SCAN, first.inputMode)
        assertEquals(listOf(1, 2), first.series.map { it.number })
        assertEquals(listOf(1, 2, 3), first.series[0].shots.map { it.number })
        assertEquals(listOf(11, 7, 0), first.series[0].shots.map { it.result })
        val located = first.series[0].shots.first()
        assertEquals(0.5f, requireNotNull(located.xNorm), 0.000001f)
        assertEquals(0f, requireNotNull(located.yNorm), 0.000001f)
        for (shot in first.series[0].shots.drop(1)) {
            assertNull(shot.xNorm)
            assertNull(shot.yNorm)
        }
        val other = first.series[1].shots.single()
        assertNotNull(other.xNorm)
        assertEquals(0f, requireNotNull(other.xNorm), 0.000001f)
        assertEquals(-0.25f, requireNotNull(other.yNorm), 0.000001f)
        assertEquals(listOf(Shot(1, 10)), distances[1].series.single().shots)
    }

    private val expectedFixture = listOf(
        DistanceWithSeries(
            DistanceEntity(3, "03.01.24 - 12:00", 1704283200000L, 18, "SCAN"),
            listOf(
                SeriesWithShots(
                    SeriesEntity(11, 3, 2),
                    listOf(ShotEntity(120, 11, 1, 9, 0.25f, -90f))
                ),
                SeriesWithShots(
                    SeriesEntity(42, 3, 1),
                    listOf(
                        ShotEntity(101, 42, 2, 7, null, null),
                        ShotEntity(102, 42, 1, 11, 0.5f, 0f),
                        ShotEntity(103, 42, 3, 0, 0.75f, null)
                    )
                )
            )
        ),
        DistanceWithSeries(
            DistanceEntity(9, "04.01.24 - 13:00", 1704373200000L, 50, "MANUAL"),
            listOf(
                SeriesWithShots(
                    SeriesEntity(57, 9, 1),
                    listOf(ShotEntity(200, 57, 1, 10, null, null))
                )
            )
        )
    )

    private companion object {
        const val DATABASE_NAME = "room_history_test.db"
        const val PREFS_NAME = "room_history_test_prefs"
        const val MIGRATION_DONE = "room_migration_v1_done"
    }
}
