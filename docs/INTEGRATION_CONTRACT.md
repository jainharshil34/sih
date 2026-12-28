# Engine API

`NavResilientEngine.push_gnss(GNSSFix(...))` returns whether the fix was accepted.
`push_imu(IMUFrame(...))` emits a `DriftCorrectedState`. A receiver with explicit loss notifications can call `mark_gnss_unavailable(timestamp_s)`. For replay, send observations in arrival order and keep the reference trajectory outside the estimator.

The engine map matcher accepts an `OSMGraphLoader` configured with a trusted, independently sourced `.osm` or GraphML snapshot. Set the graph tangent plane at the intended operating area before loading it. Without the map the engine propagates INS without synthetic corridors.

Weights are `tcn_velocity.safetensors` and `ai_residual_net.safetensors`. Offline training records model checksums. Export and runtime parity must be tested for each deployment target. The Python runtime emits model availability, uncertainty and measured processing time. See [local transport details](INTEGRATION.md).
