#include "navresilient.h"
#include <cmath>
#include <cstdlib>
#include <iostream>

namespace {
void require(bool condition, const char *description) {
    if (condition) return;
    std::cerr << description << '\n';
    std::exit(1);
}
}

int main() {
    nr_config config{1.25,.50,.030,.01,.001,0,1,0};
    auto *core = nr_create(&config);
    require(core != nullptr, "Create failed");
    const uint8_t malformed[] = {0x4e,0x56,0x52,0x31,0x00,0x00,0x00,0x01};
    require(!nr_load_map(core,malformed,sizeof malformed), "Truncated map was accepted");
    const double upright[] = {-9.80665,0,0}, still[] = {0,0,0}, gravity[] = {-9.80665,0,0};
    const double braking[] = {-9.80665,-3.0,0}, yaw[] = {-.2,0,0};
    nr_state state{};
    require(nr_step(core,.01,upright,still,gravity,nullptr,&state) && state.mode == NR_WAITING,
            "Published a fix before GNSS");
    require(nr_fix(core,.01,52,-2,40,4,0,2), "Initial GNSS fix failed");
    for (int i = 2; i <= 20; ++i) require(nr_step(core,i*.01,upright,still,gravity,nullptr,&state), "IMU frame rejected");
    const double heading = state.heading;
    nr_signal_lost(core);
    require(nr_step(core,.21,upright,yaw,gravity,nullptr,&state) && state.mode == NR_DENIED,
            "Explicit loss event was ignored");
    require(std::abs(state.heading-heading) > .001, "Vertically mounted yaw did not rotate heading");
    const double cruise = state.speed;
    for (int i = 22; i <= 101; ++i) require(nr_step(core,i*.01,braking,still,gravity,nullptr,&state), "Brake frame rejected");
    require(state.speed < cruise-1.4 && state.speed > .4, "Blackout braking was not propagated");
    require(!nr_step(core,1.01,braking,still,gravity,nullptr,&state), "Duplicate frame accepted");
    require(nr_fix(core,1.02,state.latitude,state.longitude,40,2,0,2), "Recovery fix rejected");
    require(nr_step(core,1.02,upright,still,gravity,nullptr,&state) && state.mode == NR_RECOVERING,
            "Recovery state missing");
    require(nr_step(core,2,upright,still,gravity,nullptr,&state) && state.mode == NR_WAITING,
            "Long IMU gap should require a new fix");
    nr_destroy(core);
    std::cout << "Native core checked vertical mount, blackout braking, ordered IMU and reacquisition\n";
}
