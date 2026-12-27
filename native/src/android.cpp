#include "navresilient.h"
#include <jni.h>
#include <array>
#include <cstdint>
#include <memory>
#include <vector>

namespace {
nr_engine *engine(jlong address) { return reinterpret_cast<nr_engine *>(static_cast<intptr_t>(address)); }

bool asset(JNIEnv *env, nr_engine *core, jbyteArray packed, bool map) {
    if (!packed) return map;
    const jsize length = env->GetArrayLength(packed);
    if (length <= 0 || length > 2 * 1024 * 1024) return false;
    std::vector<uint8_t> bytes(length);
    env->GetByteArrayRegion(packed, 0, length, reinterpret_cast<jbyte *>(bytes.data()));
    if (env->ExceptionCheck()) return false;
    return map ? nr_load_map(core, bytes.data(), bytes.size()) : nr_load_model(core, bytes.data(), bytes.size());
}

const double *vector(JNIEnv *env, jfloatArray input, std::array<double,3> &out) {
    if (!input || env->GetArrayLength(input) != 3) return nullptr;
    jfloat values[3]{};
    env->GetFloatArrayRegion(input, 0, 3, values);
    if (env->ExceptionCheck()) return nullptr;
    for (size_t i = 0; i < out.size(); ++i) out[i] = values[i];
    return out.data();
}
}

extern "C" JNIEXPORT jlong JNICALL Java_org_navresilient_core_NativeNavigator_create(
    JNIEnv *env, jclass, jbyteArray model, jbyteArray roads) {
    nr_config phone{1.25,.65,.045,.018,.0015,0,1,0};
    try {
        std::unique_ptr<nr_engine, decltype(&nr_destroy)> core(nr_create(&phone), nr_destroy);
        if (!core || !asset(env,core.get(),model,false) || !asset(env,core.get(),roads,true)) return 0;
        return reinterpret_cast<intptr_t>(core.release());
    } catch (...) { return 0; }
}

extern "C" JNIEXPORT void JNICALL Java_org_navresilient_core_NativeNavigator_destroy(JNIEnv *, jclass, jlong address) {
    nr_destroy(engine(address));
}

extern "C" JNIEXPORT void JNICALL Java_org_navresilient_core_NativeNavigator_lost(JNIEnv *, jclass, jlong address) {
    nr_signal_lost(engine(address));
}

extern "C" JNIEXPORT jboolean JNICALL Java_org_navresilient_core_NativeNavigator_applyFix(
    JNIEnv *, jclass, jlong address, jdouble time, jdouble lat, jdouble lon, jdouble alt,
    jdouble speed, jdouble course, jdouble accuracy) {
    return nr_fix(engine(address),time,lat,lon,alt,speed,course,accuracy) != 0;
}

extern "C" JNIEXPORT jboolean JNICALL Java_org_navresilient_core_NativeNavigator_propagate(
    JNIEnv *env, jclass, jlong address, jdouble time, jfloatArray accel, jfloatArray gyro, jfloatArray gravity,
    jfloatArray magnetic, jdoubleArray result) {
    std::array<double,3> a{}, w{}, g{}, m{};
    nr_state state{};
    if (!result || env->GetArrayLength(result) != 11) return false;
    auto acc = vector(env,accel,a), angular = vector(env,gyro,w);
    auto gravity_hint = vector(env,gravity,g), mag = vector(env,magnetic,m);
    if (env->ExceptionCheck() || !nr_step(engine(address),time,acc,angular,gravity_hint,mag,&state)) return false;
    const jdouble values[] = {state.time,state.latitude,state.longitude,state.speed,state.heading,state.uncertainty,
                              double(state.mode),double(state.calibrated),double(state.model_used),
                              double(state.road_matched),double(state.shock)};
    env->SetDoubleArrayRegion(result,0,11,values);
    return !env->ExceptionCheck();
}
