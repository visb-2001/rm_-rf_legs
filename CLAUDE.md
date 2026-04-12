# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What This Project Is

Innate OS is a lightweight, agentic ROS2-based operating system for Innate humanoid robots. It runs on Jetson Orin Nano hardware, starts in under a minute, and enables spatial applications with mobility, manipulation, interaction, and planning capabilities via a cloud AI agent.

## Commands

All development happens inside Docker containers. Most operations go through the Makefile.

### Simulation (most common workflow)
```bash
make sim       # Build and launch full simulation with tmux
make up        # Start containers without launching sim
make shell     # Open a shell inside the container
make logs      # Show container logs
make down      # Stop containers
make clean     # Stop containers and remove volumes
```

### Build
```bash
# Inside the container (colcon workspace)
cd ~/innate-os/ros2_ws
source /opt/ros/humble/setup.zsh
colcon build

# Or rebuild single package
colcon build --packages-select brain_client
```

### Testing
```bash
# Run all integration tests (from host)
make test

# Run tests inside container
cd ~/innate-os/ros2_ws
source /opt/ros/humble/setup.zsh
ros2 run rmw_zenoh_cpp rmw_zenohd &   # Zenoh router required for tests
colcon test --packages-select brain_client
colcon test-result --verbose
kill %1   # Kill Zenoh router

# Run a single test by name
colcon test --packages-select brain_client --ctest-args -R "test_skill_integration"
```

### Linting
```bash
# Python (ruff) - from repo root
ruff format --check ros2_ws/src/
ruff check ros2_ws/src/

# C++ (clang-format) - check only
find ros2_ws/src -type f \( -name "*.cpp" -o -name "*.hpp" -o -name "*.h" \) \
  -exec clang-format --dry-run --Werror {} \;
```

Python line length is **120** (pyproject.toml). The `.flake8` file says 88 but ruff/pyproject.toml takes precedence.

## Architecture

### Two Operating Modes

The system runs identically in both modes; only the sensor/actuator layer changes:
- **Simulation**: `stage_ros2` and `maurice_sim` publish mock sensor data via ROS topics
- **Hardware**: UART/TCP drivers on the Jetson publish real sensor data

### Core Data Flow

```
Sensors (camera, odom, lidar)
    → ROS2 Topics (via Zenoh DDS)
        → brain_client (WebSocket bridge)
            → Cloud Agent (VLM/LLM decision maker)
        → brain_client (receives commands)
    → ROS2 Action Servers (cmd_vel, arm, lights, emotion)
        → Hardware / Simulator
```

### Key ROS2 Packages

| Package | Location | Role |
|---------|----------|------|
| `brain_client` | `ros2_ws/src/brain/brain_client/` | WebSocket bridge between robot and cloud agent; sends base64 JPEG images, receives motor commands |
| `brain_messages` | `ros2_ws/src/brain/brain_messages/` | Custom message definitions for brain communication |
| `manipulation` | `ros2_ws/src/brain/manipulation/` | Arm kinematics and motion planning |
| `maurice_control` | `ros2_ws/src/maurice_bot/maurice_control/` | Motor control, app interface |
| `maurice_nav` | `ros2_ws/src/maurice_bot/maurice_nav/` | Nav2 stack integration (AMCL, path planning, costmaps, SLAM) |
| `maurice_arm` | `ros2_ws/src/maurice_bot/maurice_arm/` | Arm IK and trajectory execution |
| `maurice_cam` | `ros2_ws/src/maurice_bot/maurice_cam/` | Camera driver, WebRTC/GStreamer streaming |
| `maurice_sim` | `ros2_ws/src/maurice_bot/maurice_sim/` | Main simulator node |
| `stage_ros2` | `ros2_ws/src/maurice_bot/stage_ros2/` | 2D physics simulator (C++) |
| `innate_training_node` | `ros2_ws/src/cloud/innate_training_node/` | Training data collection |
| `innate_logger` | `ros2_ws/src/cloud/innate_logger/` | Telemetry logging |
| `maurice_bt_provisioner` | `ros2_ws/src/maurice_bot/maurice_bt_provisioner/` | BLE provisioner for initial robot setup |

### Skills System

The `skills/` directory at the repo root contains auto-discovered Python primitives. Each `.py` file (or subdirectory with metadata) defines a skill that the cloud agent can invoke. Skills are the extension point for custom robot behaviors — adding a new file here makes it available to the agent automatically.

### Networking

ROS2 uses **Zenoh** (`rmw_zenoh_cpp`) instead of the default FastDDS. This is required for efficient networking on the robot. The Zenoh router must be running before any ROS2 nodes start (see `dds/` for discovery configuration). Tests also require a running Zenoh router.

### Environment Variables

Copy `.env.template` to `.env` and fill in:
- `INNATE_SERVICE_KEY` — API key for Innate cloud services
- `BRAIN_WEBSOCKET_URI` — Cloud agent WebSocket endpoint
- Voice IDs and telemetry URLs

### Simulation Viewer

When simulation is running, RViz2 visualization is accessible at `http://localhost:8080/vnc.html`.

## CI

GitHub Actions workflows run on push/PR:
- `integration-test.yml` — builds `Dockerfile.test` and runs colcon tests
- `format.yml` — ruff + clang-format checks
- `ci-health-check.yml` — basic health checks
- `test-build.yml` — verifies Docker build succeeds

The test Dockerfile (`Dockerfile.test`) skips Jetson-specific packages so CI can run on standard Ubuntu 22.04.

## Production Deployment

On physical robots, systemd services (in `systemd/`) manage the Zenoh router, ROS app, and BLE provisioner. See `SYSTEM_SETUP.md` for the full setup procedure and `SIMULATION_MODE.md` for switching between simulation and hardware.
