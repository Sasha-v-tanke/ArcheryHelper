INSERT INTO distances (id, date, createdAtMillis, distanceMeters, inputMode)
VALUES (9, '04.01.24 - 13:00', 1704373200000, 50, 'MANUAL'),
       (3, '03.01.24 - 12:00', 1704283200000, 18, 'SCAN');

INSERT INTO series (id, distanceId, number)
VALUES (11, 3, 2), (42, 3, 1), (57, 9, 1);

INSERT INTO shots (id, seriesId, number, result, radiusNorm, angleDeg)
VALUES (101, 42, 2, 7, NULL, NULL),
       (102, 42, 1, 11, 0.5, 0),
       (103, 42, 3, 0, 0.75, NULL),
       (120, 11, 1, 9, 0.25, -90),
       (200, 57, 1, 10, NULL, NULL);
