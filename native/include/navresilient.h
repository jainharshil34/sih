#pragma once
#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#define NR_API __declspec(dllexport)
#else
#define NR_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Acceleration includes gravity. Angles are radians except WGS84 coordinates.
 * An instance is owned by one sensor thread. All timestamps use one monotonic clock. */
typedef struct nr_engine nr_engine;
typedef struct {
    double gnss_timeout_s, accel_noise, gyro_noise;
    double accel_bias_walk, gyro_bias_walk;
    /* Initial forward axis in the sensor frame, before aided mount alignment. */
    double forward_x, forward_y, forward_z;
} nr_config;

typedef struct {
    double time, latitude, longitude, altitude, speed, heading, uncertainty;
    double map_latitude, map_longitude;
    int mode, calibrated, model_used, road_matched, shock, stopped;
} nr_state;

enum { NR_WAITING, NR_AIDED, NR_DENIED, NR_RECOVERING };

NR_API nr_engine *nr_create(const nr_config *profile);
NR_API void nr_destroy(nr_engine *engine);
/* Loads an NVT1/NVT2 model and the uncompressed contents of an NVR1 snapshot. */
NR_API int nr_load_model(nr_engine *engine, const uint8_t *bytes, size_t length);
NR_API int nr_load_map(nr_engine *engine, const uint8_t *bytes, size_t length);
NR_API void nr_signal_lost(nr_engine *engine);
/* Unknown speed, course and altitude are represented by NaN. Returns whether accepted. */
NR_API int nr_fix(nr_engine *engine, double time, double latitude, double longitude, double altitude,
                  double speed, double course, double accuracy);
/* Gravity and magnetic hints may be null. Returns zero for rejected or unordered samples. */
NR_API int nr_step(nr_engine *engine, double time, const double acc[3], const double gyro[3],
                   const double *gravity, const double *magnetic, nr_state *state);

#ifdef __cplusplus
}
#endif
