#include "navresilient.h"
#include "assets.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>

namespace {
constexpr double pi = 3.141592653589793, g = 9.80665;
constexpr int states = 15;
constexpr double missing = std::numeric_limits<double>::quiet_NaN();
using Vec = std::array<double, 3>;
using Quat = std::array<double, 4>;
using Row = std::array<double, states>;
using Matrix = std::array<Row, states>;
enum class Update { All, Motion, Attitude, Road };

double clip(double x, double lo, double hi) { return std::max(lo, std::min(hi, x)); }
double dot(Vec a, Vec b) { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; }
double norm(Vec v) { return std::sqrt(dot(v, v)); }
Vec operator+(Vec a, Vec b) { return {a[0]+b[0], a[1]+b[1], a[2]+b[2]}; }
Vec operator-(Vec a, Vec b) { return {a[0]-b[0], a[1]-b[1], a[2]-b[2]}; }
Vec operator*(Vec a, double s) { return {a[0]*s, a[1]*s, a[2]*s}; }
Vec cross(Vec a, Vec b) { return {a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]}; }
Vec unit(Vec a) { double n = norm(a); return n > 1e-9 ? a * (1/n) : Vec{}; }
Vec horizontal(Vec value, Vec up) { return value - up * dot(up, value); }
Vec load(const double *a) { return {a[0], a[1], a[2]}; }
bool valid(Vec a, double limit) {
    for (auto value : a) if (!std::isfinite(value) || std::abs(value) > limit) return false;
    return true;
}
bool timestamp(double value) { return std::isfinite(value) && value >= 0 && value < 1e12; }
Quat multiply(Quat a, Quat b) {
    Vec x{a[1], a[2], a[3]}, y{b[1], b[2], b[3]};
    Vec v = y*a[0] + x*b[0] + cross(x,y);
    return {a[0]*b[0] - dot(x,y), v[0], v[1], v[2]};
}
Quat normalized(Quat q) {
    double n = std::sqrt(q[0]*q[0]+q[1]*q[1]+q[2]*q[2]+q[3]*q[3]);
    for (double &v : q) v /= n;
    return q;
}
Quat rotation(Vec angle) {
    double n = norm(angle), scale = n > 1e-8 ? std::sin(n/2) / n : .5;
    return {std::cos(n/2), angle[0]*scale, angle[1]*scale, angle[2]*scale};
}
Vec rotate(Quat q, Vec v) {
    Vec a{q[1], q[2], q[3]}, t = cross(a,v)*2;
    return v + t*q[0] + cross(a,t);
}
Vec inverse_rotate(Quat q, Vec v) { return rotate({q[0],-q[1],-q[2],-q[3]}, v); }
Quat level(Vec body_up) {
    Vec axis = cross(body_up, {0,0,1});
    double angle = std::atan2(norm(axis), body_up[2]);
    return rotation((norm(axis) > 1e-9 ? unit(axis) : Vec{1,0,0}) * angle);
}
double bearing(Vec v) { return std::atan2(v[0], v[1]); }
double wrap(double angle) { return std::remainder(angle, 2*pi); }
}

struct nr_engine {
    nr_config cfg;
    nr::Model model;
    nr::Roads roads;
    Matrix covariance{};
    Vec p{}, v{}, accel_bias{}, gyro_bias{};
    Vec body_up{0,0,1}, forward{}, mount_evidence{}, accel_integral{};
    Quat q{1,0,0,0};
    nr::Sequence features{};
    nr::Frame feature_sum{};
    size_t feature_count{}, feature_index{};
    double feature_duration{}, last_model{-1}, last_speed_update{-1}, last_match{-1}, last_constraints{-1};
    double time{-1}, last_fix{-1}, receiver_fix{-1}, recovery_until{-1}, low_motion{};
    double latitude{}, longitude{}, altitude{}, lon_scale{};
    double course{missing}, fix_speed{missing}, confidence_samples{};
    double future_model_bias{}, model_residual_variance{}, mag_bearing{missing}, mag_strength{}, recovery_candidate_time{-1};
    double model_accel{missing}, model_stop{missing};
    double filtered_forward{}, outage_speed{missing};
    int course_disagreements{};
    Vec recovery_candidate{};
    int reacquire_count{};
    double match_lat{missing}, match_lon{missing};
    bool initialized{}, has_attitude{}, aligned{}, heading_seeded{}, lost{}, shock{}, stopped{}, model_used{};

    explicit nr_engine(nr_config c) : cfg(c), forward(unit({c.forward_x,c.forward_y,c.forward_z})) {
        const double diagonal[states] = {25,25,400,9,9,4,.04,.04,.25,.09,.09,.09,.0025,.0025,.0025};
        for (int i = 0; i < states; ++i) covariance[i][i] = diagonal[i];
    }

    Vec vehicle_forward() const {
        Vec f = unit(horizontal(forward, body_up));
        if (norm(f) < .1) f = unit(horizontal(std::abs(body_up[0]) < .8 ? Vec{1,0,0} : Vec{0,1,0}, body_up));
        return f;
    }

    void set_course(double target) {
        q = normalized(multiply(rotation({0,0,wrap(bearing(rotate(q,vehicle_forward())) - target)}), q));
        heading_seeded = true;
    }

    void inject(const Row &error) {
        p = p + Vec{error[0],error[1],error[2]};
        v = v + Vec{error[3],error[4],error[5]};
        q = normalized(multiply(q, rotation({error[6],error[7],error[8]})));
        for (int i = 0; i < 3; ++i) {
            accel_bias[i] = clip(accel_bias[i] + error[9+i], -2, 2);
            gyro_bias[i] = clip(gyro_bias[i] + error[12+i], -.15, .15);
        }
    }

    bool observe(const Row &jacobian, double residual, double variance, double gate = 5,
                 Update update = Update::All) {
        Row ph{}, gain{}, error{};
        double innovation = variance;
        for (int i = 0; i < states; ++i) {
            for (int j = 0; j < states; ++j) ph[i] += covariance[i][j] * jacobian[j];
            innovation += jacobian[i] * ph[i];
        }
        if (!(innovation > 0) || !std::isfinite(residual) || residual*residual > gate*gate*innovation) return false;
        if (update == Update::Road) {
            // Constrain only the position component perpendicular to the road.
            double weight = clip((innovation-variance)/innovation,0,.28);
            for (int i = 0; i < 2; ++i) gain[i] = weight*jacobian[i];
        } else {
            int first = update == Update::Attitude ? 6 : update == Update::Motion ? 3 : 0;
            for (int i = first; i < states; ++i) gain[i] = ph[i]/innovation;
        }
        for (int i = 0; i < states; ++i) {
            error[i] = gain[i]*residual;
            for (int j = 0; j <= i; ++j) {
                // Joseph form with a restricted gain keeps the covariance consistent
                // when a correlated constraint cannot directly correct all states.
                double value = covariance[i][j] - gain[i]*ph[j] - ph[i]*gain[j] + gain[i]*gain[j]*innovation;
                covariance[i][j] = covariance[j][i] = i == j ? std::max(1e-10, value) : value;
            }
        }
        inject(error);
        // Reset the right-invariant attitude error around the injected nominal quaternion.
        Vec half{.5*error[6], .5*error[7], .5*error[8]};
        Matrix rows = covariance;
        for (int j = 0; j < states; ++j) {
            Vec column{rows[6][j],rows[7][j],rows[8][j]};
            Vec reset = column - cross(half, column);
            for (int i = 0; i < 3; ++i) covariance[i+6][j] = reset[i];
        }
        for (int i = 0; i < states; ++i) {
            Vec row{covariance[i][6],covariance[i][7],covariance[i][8]};
            Vec reset = row - cross(half,row);
            for (int j = 0; j < 3; ++j) covariance[i][j+6] = reset[j];
        }
        return true;
    }

    void axis(int i, double residual, double sigma) {
        Row h{};
        h[i] = 1;
        observe(h, residual, sigma * sigma, 5, lost && i >= 3 ? Update::Motion : Update::All);
    }

    bool body_speed(Vec axis_body, double speed, double sigma) {
        Vec linear = rotate(q,axis_body), local_v = inverse_rotate(q,v);
        Vec attitude = cross(axis_body,local_v);
        Row h{};
        for (int i = 0; i < 3; ++i) { h[i+3] = linear[i]; h[i+6] = attitude[i]; }
        return observe(h, speed - dot(axis_body,local_v), sigma*sigma, 5, lost ? Update::Motion : Update::All);
    }

    void correct_course(double target, double sigma) {
        Row h{};
        Vec up = inverse_rotate(q,{0,0,1});
        for (int i = 0; i < 3; ++i) h[i+6] = -up[i];
        observe(h, wrap(target - bearing(rotate(q,vehicle_forward()))), sigma*sigma, 5, lost ? Update::Attitude : Update::All);
    }

    void propagate(Vec acc, Vec gyro, double dt) {
        Vec force = acc - accel_bias, angular = gyro - gyro_bias;
        Quat mid = normalized(multiply(q, rotation(angular*(dt*.5))));
        Vec a = rotate(mid,force) - Vec{0,0,g};
        Vec direction = unit(horizontal(rotate(mid,vehicle_forward()),{0,0,1}));
        bool constrained_speed = lost && model.loaded() && heading_seeded;
        double forward_acceleration = 0;
        if (constrained_speed) {
            // Consumer IMU pitch error leaks gravity into forward acceleration. Keep
            // the transient signal and use the learned trend only as weak evidence.
            double raw = dot(a,direction);
            double regained = (raw-filtered_forward)*std::min(1.0,1.7*dt);
            filtered_forward += regained;
            double trend = std::isfinite(model_accel) && time-last_model < .30 ? clip(model_accel,-2.5,2.5) : 0;
            bool sustained_change = std::abs(trend) > .7 && std::abs(filtered_forward) > 1
                && filtered_forward * trend > 0;
            double corroboration = sustained_change ? .55*trend : 0;
            double transient = clip(.4*(raw-filtered_forward),-2,2);
            forward_acceleration = transient+corroboration;
            a = direction*forward_acceleration + Vec{0,0,clip(a[2],-1,1)*.3};
        } else if (!lost) {
            filtered_forward += std::min(1.0,1.7*dt)*(dot(a,direction)-filtered_forward);
        }
        for (auto &axis_acc : a) axis_acc = clip(axis_acc, -9, 9);
        Vec old_velocity = v;
        v = v + a*dt;
        q = normalized(multiply(q, rotation(angular*dt)));
        if (constrained_speed) {
            // The vehicle may change direction while coasting at the same speed.
            // Lateral pseudo-measurements and road corrections must not act as brakes.
            if (!std::isfinite(outage_speed)) outage_speed = std::isfinite(fix_speed) && time-last_fix < cfg.gnss_timeout_s + .3
                ? fix_speed : std::hypot(old_velocity[0],old_velocity[1]);
            outage_speed = clip(outage_speed + forward_acceleration*dt,0,80);
            Vec ground = unit(horizontal(rotate(q,vehicle_forward()),{0,0,1}));
            v = ground*outage_speed + Vec{0,0,v[2]};
        }
        p = p + (old_velocity+v)*(.5*dt);

        // F is sparse. Apply F*P and then (F*P)*F' without a dense cubic product.
        std::array<Vec,3> r{}, force_jac{}, rotation_jac{};
        for (int j = 0; j < 3; ++j) {
            Vec e{};
            e[j] = 1;
            r[j] = rotate(mid,e);
            force_jac[j] = rotate(mid,cross(e,force));
            rotation_jac[j] = cross(e,angular);
        }
        auto transform = [&](Row row) {
            Row result = row;
            for (int i = 0; i < 3; ++i) {
                result[i] += dt*row[i+3];
                result[i+6] -= dt*row[i+12];
                for (int j = 0; j < 3; ++j) {
                    result[i+3] += dt*(force_jac[j][i]*row[j+6] - r[j][i]*row[j+9]);
                    result[i+6] += dt*rotation_jac[j][i]*row[j+6];
                }
            }
            return result;
        };
        Matrix updated{};
        for (int i = 0; i < states; ++i) updated[i] = transform(covariance[i]);
        for (int j = 0; j < states; ++j) {
            Row col{};
            for (int i = 0; i < states; ++i) col[i] = updated[i][j];
            auto predicted = transform(col);
            for (int i = 0; i < states; ++i) covariance[i][j] = predicted[i];
        }
        double disagreement = lost && std::isfinite(model_accel) && time-last_model < .25
            ? clip(std::abs(dot(force - inverse_rotate(mid,{0,0,g}),vehicle_forward()) - model_accel),0,3) : 0;
        double noise = cfg.accel_noise * (shock ? 5 : 1 + .7*disagreement);
        double rates[] = {.0001,noise*noise,cfg.gyro_noise*cfg.gyro_noise,
                          cfg.accel_bias_walk*cfg.accel_bias_walk,cfg.gyro_bias_walk*cfg.gyro_bias_walk};
        for (int i = 0; i < states; ++i) covariance[i][i] += dt * rates[i/3];
    }

    bool fix(double t, double lat, double lon, double alt, double speed, double bearing_rad, double accuracy) {
        if (!timestamp(t) || t <= receiver_fix || (time >= 0 && t < time-cfg.gnss_timeout_s)
            || !std::isfinite(lat) || !std::isfinite(lon) || std::abs(lat) >= 89.99 || std::abs(lon) > 180
            || !(accuracy >= .1 && accuracy <= 50)) return false;
        receiver_fix = t;
        bool speed_known = speed >= 0 && speed <= 100;
        bool course_known = speed_known && speed >= 2.5 && std::isfinite(bearing_rad);
        bool altitude_known = std::isfinite(alt) && alt >= -1000 && alt <= 15000;
        if (!initialized) {
            latitude = lat; longitude = lon; altitude = altitude_known ? alt : 0;
            lon_scale = nr::metres_per_degree*std::cos(lat*pi/180);
            initialized = true;
        }
        Vec observation{std::remainder(lon-longitude,360.0)*lon_scale,
                        (lat-latitude)*nr::metres_per_degree, altitude_known ? alt-altitude : p[2]};
        double residual = std::hypot(observation[0]-p[0], observation[1]-p[1]);
        bool was_lost = last_fix >= 0 && (lost || t - last_fix > cfg.gnss_timeout_s);
        if (last_fix >= 0 && residual > std::max(35.0, 5*std::sqrt(accuracy*accuracy + covariance[0][0]+covariance[1][1]))) {
            if (!was_lost || accuracy > 15) return false;
            double since = t - recovery_candidate_time;
            double spacing = norm(horizontal(observation - recovery_candidate,{0,0,1}));
            bool consistent = since > 0 && since <= 3 && std::abs(spacing - (speed_known ? speed : norm(v))*since) < 3*accuracy;
            reacquire_count = consistent ? reacquire_count+1 : 1;
            recovery_candidate = observation;
            recovery_candidate_time = t;
            if (reacquire_count < 3) return false;
            // Admit a coherent returning position after sustained disagreement.
            covariance[0][0] += residual*residual;
            covariance[1][1] += residual*residual;
        }
        reacquire_count = 0;
        if (last_fix >= 0 && !was_lost && !shock && course_known && std::isfinite(fix_speed)
            && std::isfinite(course) && std::abs(wrap(bearing_rad-course)) < .22 && t-last_fix < 2.5
            && std::abs(speed-fix_speed) > .6) {
            Vec cue = horizontal(accel_integral,body_up);
            if (norm(cue) > .16) {
                mount_evidence = mount_evidence*.7 + unit(cue)*(speed > fix_speed ? 1 : -1);
                if (norm(mount_evidence) > 1.3) {
                    Vec estimated = unit(mount_evidence);
                    if (!aligned || dot(estimated,forward) < .7) {
                        feature_count = feature_index = 0;
                        heading_seeded = false;
                    }
                    forward = estimated;
                    aligned = true;
                }
            }
        }
        accel_integral = {};
        fix_speed = speed_known ? speed : missing;
        course = course_known ? bearing_rad : (std::isfinite(course) ? course : missing);
        if (has_attitude && course_known && !heading_seeded) set_course(course);
        if (last_fix < 0) {
            p = observation;
            if (speed_known) {
                if (course_known) v = {speed*std::sin(bearing_rad),speed*std::cos(bearing_rad),0};
                else if (has_attitude) v = rotate(q,vehicle_forward())*speed;
            }
        } else {
            double sigma = std::max(1.5, accuracy);
            axis(0, observation[0]-p[0], sigma);
            axis(1, observation[1]-p[1], sigma);
            if (altitude_known) axis(2, observation[2]-p[2], 2.5*sigma);
            if (course_known) {
                double difference = has_attitude ? wrap(bearing_rad - bearing(rotate(q,vehicle_forward()))) : 0;
                if (accuracy <= 8 && std::abs(difference) > .55) ++course_disagreements;
                else course_disagreements = 0;
                // During an aided turn the attitude gate may reject a sustained, valid course.
                // Require multiple independent fixes before reseeding heading and velocity.
                if (course_disagreements >= 2 && !was_lost) {
                    set_course(bearing_rad);
                    v[0] = speed*std::sin(bearing_rad);
                    v[1] = speed*std::cos(bearing_rad);
                    course_disagreements = 0;
                }
                axis(3, speed*std::sin(bearing_rad)-v[0], std::max(.6,accuracy*.12));
                axis(4, speed*std::cos(bearing_rad)-v[1], std::max(.6,accuracy*.12));
                if (has_attitude) correct_course(bearing_rad, clip(accuracy/(4*speed),.08,.6));
            } else if (speed_known && has_attitude && heading_seeded) body_speed(vehicle_forward(),speed,1.5);
        }
        if (was_lost) { recovery_until = t + 2; roads.reset(); }
        last_fix = t;
        lost = false;
        outage_speed = missing;
        return true;
    }

    void update_constraints(double dt, Vec measured_acc, Vec measured_gyro, const double *gravity_hint) {
        Vec up_now = unit(inverse_rotate(q,{0,0,1}));
        Vec forward_axis = vehicle_forward(), left = unit(cross(body_up,forward_axis));
        Vec vehicle_velocity = inverse_rotate(q,v);
        double speed = dot(vehicle_velocity,forward_axis), spin = norm(measured_gyro-gyro_bias);
        double free_acc = norm(measured_acc - up_now*g - accel_bias);
        bool recent_stop_fix = !lost && std::isfinite(fix_speed) && fix_speed < .25 && time-last_fix < .8;
        bool learned_stop = lost && time-last_model < .25 && model_stop > .95 && norm(v) < .8;
        bool credible_still = !shock && free_acc < .28 && spin < .055 && (recent_stop_fix || norm(v) < .48 || learned_stop);
        low_motion = credible_still ? low_motion + dt : 0;
        stopped = low_motion > (recent_stop_fix ? .35 : .75);
        if (time-last_constraints < .095) return;
        last_constraints = time;
        if (stopped) {
            if (std::isfinite(outage_speed)) outage_speed = 0;
            for (int i = 0; i < 3; ++i) {
                axis(3+i,-v[i],recent_stop_fix ? .10 : .23);
                axis(12+i,measured_gyro[i]-gyro_bias[i],.025);
            }
        }
        if (!shock && (aligned || heading_seeded) && std::abs(speed) > 1.2) {
            // Non-holonomic constraints are weak during turns, lean, or poor alignment.
            double loosen = 1 + 7*spin + (aligned ? 0 : 4) + 6*std::max(0.0, .97-dot(body_up,up_now));
            body_speed(left,0,.45*loosen);
            body_speed(body_up,0,.75*loosen);
        }
        if (gravity_hint && !shock && free_acc < 1.2 && spin < .35) {
            Vec hint = load(gravity_hint);
            if (valid(hint,25) && norm(hint) > 7 && norm(hint) < 12) {
                Vec error = cross(unit(hint), up_now);
                double change = norm(error);
                if (change < .35) q = normalized(multiply(q,rotation(error*.045)));
                // A sustained gravity-axis change while stationary invalidates mount alignment.
                if (stopped && low_motion > 1 && dot(unit(hint),body_up) < .83) {
                    aligned = false;
                    mount_evidence = {};
                    body_up = unit(hint);
                    feature_count = feature_index = 0;
                    heading_seeded = false;
                }
            }
        }
    }

    void update_model(double dt, Vec acc, Vec gyro) {
        if (!model.loaded()) return;
        Vec f = vehicle_forward(), left = unit(cross(body_up,f));
        Vec lin = acc - inverse_rotate(q,{0,0,g}) - accel_bias;
        Vec angular = gyro - gyro_bias;
        nr::Frame feature{float(dot(f,lin)),float(dot(left,lin)),float(dot(body_up,lin)),
                          float(dot(f,angular)),float(dot(left,angular)),float(dot(body_up,angular))};
        for (int i = 0; i < 6; ++i) feature_sum[i] += feature[i]*float(dt);
        feature_duration += dt;
        if (feature_duration < .099) return;
        for (int i = 0; i < 6; ++i) features[feature_index][i] = feature_sum[i]/float(feature_duration);
        feature_duration = 0;
        feature_sum = {};
        feature_index = (feature_index + 1) % nr::window;
        feature_count = std::min(feature_count + 1, size_t(nr::window));
        if (feature_count != nr::window || shock || stopped || !(aligned || heading_seeded)) return;
        if (!lost && (!std::isfinite(fix_speed) || fix_speed < 3 || time-last_fix > .16 || last_model >= last_fix)) return;
        auto estimate = model.predict(features,feature_index);
        if (!std::isfinite(estimate[0]) || !std::isfinite(estimate[1])) return;
        last_model = time;
        model_accel = estimate[2];
        model_stop = estimate[3];
        if (!lost) {
            double error = clip(fix_speed-estimate[0],-12,12);
            double innovation = error-future_model_bias;
            future_model_bias += (confidence_samples == 0 ? 1 : .2)*innovation;
            if (confidence_samples > 0) model_residual_variance = .8*(model_residual_variance + .2*innovation*innovation);
            confidence_samples += 1;
            return;
        }
        double speed = clip(estimate[0] + (confidence_samples >= 3 ? future_model_bias : 0),0,75);
        double velocity = dot(rotate(q,f),v);
        double sigma = std::sqrt(18 + 5*std::exp(estimate[1]) + 3*model_residual_variance);
        if (!aligned) sigma *= 2;
        // A two-second sliding window does not generate independent speed observations at 10 Hz.
        // Keep the aided velocity prior when the IMU shows no credible change of motion.
        bool dynamics = std::isfinite(model_accel) && std::abs(model_accel) > .7
            && std::abs(filtered_forward) > 1 && model_accel*filtered_forward > 0;
        double interval = dynamics ? .56 : 1.1;
        if (time-last_speed_update < interval || std::abs(speed-velocity) > 6 ||
            (std::abs(velocity) < .8 && norm(lin) <= .35)) return;
        Vec forward_nav = rotate(q,f);
        double projected_variance = 0;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) projected_variance += forward_nav[i]*covariance[i+3][j+3]*forward_nav[j];
        double gain_limit = dynamics ? .06 : .008;
        sigma = std::max(sigma,std::sqrt(std::max(0.0,projected_variance)*(1/gain_limit-1)));
        model_used = body_speed(f,speed,sigma);
        if (model_used && std::isfinite(outage_speed)) {
            double limit = dynamics ? .3 : .08;
            double change = clip(gain_limit*(speed-outage_speed),-limit,limit);
            outage_speed = clip(outage_speed+change,0,80);
        }
        last_speed_update = time;
    }

    bool step(double t, Vec acc, Vec gyro, const double *gravity_hint, const double *magnetic, nr_state &out) {
        if (!timestamp(t) || t <= time || !valid(acc,500) || !valid(gyro,100)) return false;
        double delta = time < 0 ? .02 : t-time;
        time = t;
        if (delta >= .30 && (last_fix < 0 || last_fix < t-.04 || last_fix <= t-delta)) {
            // The unobserved interval cannot be integrated using the newest IMU sample.
            initialized = has_attitude = heading_seeded = aligned = false;
            last_fix = -1;
            p = v = mount_evidence = accel_integral = {};
            low_motion = 0;
            mag_bearing = missing;
            confidence_samples = 0;
            filtered_forward = 0;
            outage_speed = missing;
            course_disagreements = 0;
            roads.reset();
            match_lat = match_lon = missing;
            feature_index = feature_count = 0;
            feature_sum = {};
            feature_duration = 0;
        }
        shock = norm(acc) > 23 || norm(acc) < 3;
        model_used = false;
        if (!has_attitude) {
            Vec hint = gravity_hint ? load(gravity_hint) : acc;
            if (valid(hint,25) && norm(hint) > 7 && norm(hint) < 12 && norm(gyro) < .35) {
                body_up = unit(hint);
                q = level(body_up);
                has_attitude = true;
                if (std::isfinite(course)) set_course(course);
            }
        }
        if (last_fix >= 0 && t-last_fix > cfg.gnss_timeout_s) lost = true;
        if (!initialized || !has_attitude) {
            out = {t,missing,missing,missing,0,0,0,missing,missing,NR_WAITING,0,0,0,int(shock),0};
            return true;
        }
        double dt = delta >= .30 ? .02 : clip(delta,.0001,.15);
        if (!lost && !shock && norm(gyro) < .25)
            accel_integral = accel_integral + (acc-inverse_rotate(q,{0,0,g})-accel_bias)*dt;
        Vec input = shock ? inverse_rotate(q,{0,0,g}) + accel_bias : acc;
        propagate(input,gyro,dt);
        update_constraints(dt,acc,gyro,gravity_hint);
        update_model(dt,acc,gyro);

        if (magnetic && valid(load(magnetic),100) && aligned && !shock) {
            Vec body_mag = load(magnetic), enu_m = rotate(q,body_mag);
            double strength = norm(body_mag), angle = bearing(enu_m);
            if (!lost && norm(v) > 4 && strength > 20 && strength < 75) {
                mag_bearing = std::isfinite(mag_bearing) ? wrap(mag_bearing+.02*wrap(angle-mag_bearing)) : angle;
                mag_strength = mag_strength ? .98*mag_strength + .02*strength : strength;
            } else if (lost && std::isfinite(mag_bearing) && std::abs(strength-mag_strength) < 8
                       && std::abs(wrap(angle-mag_bearing)) < .30 && time-last_match >= .20) {
                correct_course(bearing(rotate(q,vehicle_forward())) + wrap(angle-mag_bearing),.8);
            }
        }

        double speed = std::hypot(v[0],v[1]);
        double heading = bearing(rotate(q,vehicle_forward()));
        if (time-last_match >= .24) {
            last_match = time;
            match_lat = match_lon = missing;
            nr::Match snap{};
            if (lost && speed > 1.2 && (aligned || heading_seeded) && !shock
                && roads.match(latitude+p[1]/nr::metres_per_degree,longitude+p[0]/lon_scale,heading,speed,snap)) {
                match_lat = latitude + (p[1]+snap.north)/nr::metres_per_degree;
                match_lon = std::remainder(longitude+(p[0]+snap.east)/lon_scale,360.0);
                double cross_track = std::cos(snap.heading)*snap.east - std::sin(snap.heading)*snap.north;
                if (std::abs(cross_track) > .01) {
                    // Use one cross-track constraint. A road supplies no along-track position reference.
                    Row h{};
                    h[0] = std::cos(snap.heading); h[1] = -std::sin(snap.heading);
                    observe(h,cross_track,36/snap.confidence,5,Update::Road);
                }
                double difference = wrap(snap.heading-heading);
                if (snap.confidence > .6 && std::abs(difference) < .45)
                    correct_course(heading + .4*difference,.25/snap.confidence);
            }
        }
        if (std::isfinite(outage_speed)) {
            Vec ground = unit(horizontal(rotate(q,vehicle_forward()),{0,0,1}));
            v = ground*outage_speed + Vec{0,0,v[2]};
        }
        out = {t,latitude+p[1]/nr::metres_per_degree,std::remainder(longitude+p[0]/lon_scale,360.0),
               altitude+p[2],std::hypot(v[0],v[1]),bearing(rotate(q,vehicle_forward())),
               std::sqrt(covariance[0][0]+covariance[1][1]),match_lat,match_lon,
               lost ? NR_DENIED : t < recovery_until ? NR_RECOVERING : NR_AIDED,
               int(aligned),int(model_used),int(std::isfinite(match_lat)),int(shock),int(stopped)};
        return valid({out.latitude,out.longitude,out.speed},500);
    }
};

nr_engine *nr_create(const nr_config *profile) {
    nr_config c = profile ? *profile : nr_config{1.2,.55,.035,.018,.001,1,0,0};
    for (double value : {c.gnss_timeout_s,c.accel_noise,c.gyro_noise,c.accel_bias_walk,c.gyro_bias_walk})
        if (!(value > 0 && value <= 30)) return nullptr;
    Vec axis{c.forward_x,c.forward_y,c.forward_z};
    if (!valid(axis,1) || norm(axis) < .1) return nullptr;
    try { return new nr_engine(c); } catch (...) { return nullptr; }
}
void nr_destroy(nr_engine *engine) { delete engine; }
int nr_load_model(nr_engine *engine, const uint8_t *bytes, size_t length) {
    if (!engine) return 0;
    try { nr::Model model; model.load(bytes,length); engine->model = std::move(model); return 1; }
    catch (...) { return 0; }
}
int nr_load_map(nr_engine *engine, const uint8_t *bytes, size_t length) {
    if (!engine) return 0;
    try { nr::Roads roads; roads.load(bytes,length); engine->roads = std::move(roads); return 1; }
    catch (...) { return 0; }
}
void nr_signal_lost(nr_engine *engine) { if (engine) engine->lost = true; }
int nr_fix(nr_engine *engine, double t, double lat, double lon, double alt, double speed, double course, double accuracy) {
    return engine && engine->fix(t,lat,lon,alt,speed,course,accuracy);
}
int nr_step(nr_engine *engine, double t, const double acc[3], const double gyro[3], const double *gravity,
            const double *magnetic, nr_state *state) {
    return engine && acc && gyro && state && engine->step(t,load(acc),load(gyro),gravity,magnetic,*state);
}
